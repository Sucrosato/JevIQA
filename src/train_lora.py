#!/usr/bin/env python3
"""Multi-GPU DDP + LoRA training script for Vanilla Jev-IQA baselines (B2 / B3)."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import List

import numpy as np
import torch
import torch.distributed as dist
import yaml
from peft import LoraConfig, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import get_cosine_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import DeQADataset
from src.eval_iqa import evaluate_dataset
from src.metrics import compute_iqa_metrics
from src.model import (
    JevIQATrainWrapper,
    apply_singvl_prefix_bidir,
    get_inner_vlm,
    load_jev_vlm,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_distributed() -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size
    return 0, 0, 1


def find_language_linear_modules(vlm: torch.nn.Module, allowed_leaf_names: set[str]) -> List[str]:
    """Return exact full module names of target linear layers strictly inside language_model."""
    inner = get_inner_vlm(vlm)
    matched = []
    for name, mod in inner.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if "language_model.layers." not in name:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in allowed_leaf_names:
            matched.append(name)
    return sorted(matched)


def _collate_raw(batch: List[dict]) -> List[dict]:
    return batch


def main():
    parser = argparse.ArgumentParser(description="DDP + LoRA training for Vanilla Jev-IQA")
    parser.add_argument("--config", default="/data/langqingqian/scrst/jeviqa/configs/baseline_koniq.yaml")
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--per-device-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lambda-vocab", type=float, default=None)
    parser.add_argument("--unfreeze-projector", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    rank, local_rank, world_size = init_distributed()
    device = torch.device(f"cuda:{local_rank}")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = args.seed if args.seed is not None else int(cfg["training"]["seed"])
    seed_everything(seed + rank)

    deqa_root = cfg["paths"]["deqa_root"]
    output_dir = os.path.join(cfg["paths"]["output_root"], args.exp_name)
    best_lora_dir = os.path.join(output_dir, "best_lora")
    last_lora_dir = os.path.join(output_dir, "last_lora")
    if rank == 0:
        os.makedirs(output_dir, exist_ok=True)

    epochs = args.epochs if args.epochs is not None else int(cfg["training"]["epochs"])
    batch_size = (
        args.per_device_batch_size
        if args.per_device_batch_size is not None
        else int(cfg["training"]["per_device_batch_size"])
    )
    grad_accum = (
        args.grad_accum_steps
        if args.grad_accum_steps is not None
        else int(cfg["training"]["grad_accum_steps"])
    )
    lr = args.lr if args.lr is not None else float(cfg["training"]["lr"])
    weight_decay = float(cfg["training"]["weight_decay"])
    warmup_ratio = float(cfg["training"]["warmup_ratio"])
    max_grad_norm = float(cfg["training"]["max_grad_norm"])
    lambda_vocab = (
        args.lambda_vocab if args.lambda_vocab is not None else float(cfg["training"]["lambda_vocab"])
    )
    grad_ckpt = bool(cfg["training"]["gradient_checkpointing"])
    num_workers = int(cfg["training"]["num_workers"])
    min_pixels = int(cfg["vision"]["min_pixels"])
    max_pixels = int(cfg["vision"]["max_pixels"])

    if rank == 0:
        print(
            f"[{args.exp_name}] world_size={world_size} | bs/gpu={batch_size} | grad_accum={grad_accum} "
            f"| global_bs={batch_size * grad_accum * world_size} | epochs={epochs} | lr={lr} | lambda_vocab={lambda_vocab}"
        )

    # 1. Load model
    ctx = load_jev_vlm(
        model_path=args.model_path,
        device=None,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    vlm = ctx.model

    # Freeze all parameters first
    for p in vlm.parameters():
        p.requires_grad = False

    # Locate exact language-backbone linear layers (excluding ViT!)
    allowed_leaves = set(cfg["lora"]["target_modules"])
    target_module_names = find_language_linear_modules(vlm, allowed_leaves)
    if not target_module_names:
        raise RuntimeError(f"No matching language_model linear modules found for {allowed_leaves}")

    lora_cfg = LoraConfig(
        r=int(cfg["lora"]["r"]),
        lora_alpha=int(cfg["lora"]["lora_alpha"]),
        lora_dropout=float(cfg["lora"]["lora_dropout"]),
        bias="none",
        target_modules=target_module_names,
    )
    vlm = get_peft_model(vlm, lora_cfg)

    # Optionally unfreeze visual merger/projector
    unfreeze_proj = args.unfreeze_projector or bool(cfg["lora"].get("unfreeze_projector", False))
    if unfreeze_proj:
        for name, p in vlm.named_parameters():
            if "visual.merger" in name or "merger" in name:
                p.requires_grad = True

    if ctx.family == "singvl_s1":
        apply_singvl_prefix_bidir(vlm)

    if grad_ckpt:
        inner = get_inner_vlm(vlm)
        inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(inner, "enable_input_require_grads"):
            inner.enable_input_require_grads()

    ctx.model = vlm
    wrapper = JevIQATrainWrapper(vlm, ctx.option_ids, lambda_vocab=lambda_vocab).to(device)

    trainable_params = [p for p in wrapper.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in wrapper.parameters())
    visual_trainable = sum(
        p.numel() for n, p in wrapper.named_parameters() if p.requires_grad and "visual" in n
    )
    if rank == 0:
        print(
            f"[{args.exp_name}] Matched {len(target_module_names)} language linear layers | "
            f"Trainable: {n_trainable:,} / {n_total:,} ({100.0 * n_trainable / n_total:.3f}%) | "
            f"Visual trainable: {visual_trainable:,}"
        )

    if world_size > 1:
        ddp_model: torch.nn.Module = DDP(
            wrapper,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
    else:
        ddp_model = wrapper

    # 2. Datasets & Loaders
    train_ds = DeQADataset(
        deqa_root,
        cfg["datasets"]["train"]["meta"],
        max_samples=args.max_train_samples,
    )
    koniq_eval_spec = next(s for s in cfg["datasets"]["eval"] if s["name"] == "KONIQ")
    val_ds = DeQADataset(deqa_root, koniq_eval_spec["meta"])

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
        if world_size > 1
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        collate_fn=_collate_raw,
        drop_last=True,
    )

    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_opt_steps = args.max_steps if args.max_steps is not None else steps_per_epoch * epochs
    warmup_steps = max(1, int(total_opt_steps * warmup_ratio))

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
    )

    if rank == 0:
        print(
            f"[{args.exp_name}] Train samples={len(train_ds)} | microbatches/epoch={len(train_loader)} | "
            f"opt_steps/epoch={steps_per_epoch} | total_opt_steps={total_opt_steps} | warmup={warmup_steps}"
        )

    # 3. Training Loop
    torch.cuda.reset_peak_memory_stats(device)
    global_step = 0
    best_srcc = -1.0
    history = []
    t_train_start = time.perf_counter()

    stop_early = False
    for epoch in range(1, epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        ddp_model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        running_kl = 0.0
        running_vocab = 0.0
        micro_count = 0
        t_ep_start = time.perf_counter()

        for step_idx, items in enumerate(train_loader, start=1):
            images = [it["image"] for it in items]
            soft_targets = torch.tensor(
                np.stack([it["soft_target"] for it in items], axis=0),
                dtype=torch.float32,
                device=device,
            )
            batch_cpu, seq_lens, _ = ctx.encode_batch(images, reverse_order=False)
            batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}

            is_sync_step = (step_idx % grad_accum == 0) or (step_idx == len(train_loader))
            sync_ctx = (
                ddp_model.no_sync()
                if (world_size > 1 and not is_sync_step)
                else torch.enable_grad()
            )

            with sync_ctx:
                out = ddp_model(batch_dev, seq_lens, soft_targets)
                loss = out["loss"] / grad_accum
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Non-finite training loss at epoch={epoch} step={step_idx}: {out}")
                loss.backward()

            running_loss += out["loss"].item()
            running_kl += out["loss_kl"].item()
            running_vocab += out["loss_vocab"].item()
            micro_count += 1

            if is_sync_step:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if rank == 0 and (global_step <= 5 or global_step % 20 == 0 or global_step == total_opt_steps):
                    avg_l = running_loss / micro_count
                    avg_kl = running_kl / micro_count
                    avg_v = running_vocab / micro_count
                    cur_lr = scheduler.get_last_lr()[0]
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    print(
                        f"  [E{epoch}/{epochs} step {global_step}/{total_opt_steps}] "
                        f"loss={avg_l:.4f} (kl={avg_kl:.4f}, vocab={avg_v:.4f}) | "
                        f"gnorm={float(grad_norm):.3f} | lr={cur_lr:.2e} | peak_vram={peak_gb:.2f}GB",
                        flush=True,
                    )
                    running_loss = running_kl = running_vocab = 0.0
                    micro_count = 0

                if args.max_steps is not None and global_step >= args.max_steps:
                    stop_early = True
                    break

        ep_sec = time.perf_counter() - t_ep_start

        # End-of-epoch evaluation on KONIQ test split
        val_summary = None
        if not args.skip_eval and not stop_early:
            # Make sure ctx.model uses the live (unwrapped) PEFT model in eval mode
            ctx.model.eval()
            val_records, val_perf = evaluate_dataset(
                ctx=ctx,
                dataset=val_ds,
                device=device,
                batch_size=2,
                num_workers=2,
                reverse_order=False,
                rank=rank,
                world_size=world_size,
                desc=f"{args.exp_name} E{epoch} KONIQ val",
            )
            if rank == 0:
                val_summary = compute_iqa_metrics(val_records, temperature=None)
                srcc = val_summary["SRCC"]
                plcc4 = val_summary["PLCC_4p"]
                rmse = val_summary["RMSE_norm"]
                ev_srcc = val_summary["Error_Var_SRCC"]
                print(
                    f"==> [Epoch {epoch}/{epochs} done in {ep_sec/60:.1f}m] "
                    f"KONIQ SRCC={srcc:.4f} | PLCC_4p={plcc4:.4f} | RMSE_norm={rmse:.4f} | "
                    f"Err-Var SRCC={ev_srcc:.4f}",
                    flush=True,
                )
                history.append(
                    {
                        "epoch": epoch,
                        "global_step": global_step,
                        "epoch_sec": round(ep_sec, 1),
                        "koniq_val": val_summary,
                    }
                )
                if srcc > best_srcc:
                    best_srcc = srcc
                    ctx.model.save_pretrained(best_lora_dir)
                    print(f"    Saved new best LoRA (SRCC={best_srcc:.4f}) to {best_lora_dir}", flush=True)
                ctx.model.save_pretrained(last_lora_dir)
                with open(os.path.join(output_dir, "train_log.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "exp_name": args.exp_name,
                            "model_path": args.model_path,
                            "family": ctx.family,
                            "best_koniq_srcc": best_srcc,
                            "history": history,
                        },
                        f,
                        indent=2,
                    )
            if world_size > 1:
                dist.barrier()

        if stop_early:
            break

    total_min = (time.perf_counter() - t_train_start) / 60.0
    if rank == 0:
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(
            f"[{args.exp_name}] Finished in {total_min:.2f} min | global_step={global_step} | "
            f"best_koniq_srcc={best_srcc:.4f} | peak_vram={peak_gb:.2f} GB"
        )
        if args.skip_eval or stop_early:
            ctx.model.save_pretrained(last_lora_dir)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
