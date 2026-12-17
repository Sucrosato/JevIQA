#!/usr/bin/env python3
"""Faithful Q-Align (ICML 2024) & DeQA-Score (CVPR 2025) training on Qwen3.5-4B.

Follows the original papers' exact designs:
- Prompt: "What is your quality rating for this image?"
- Assistant response: "The quality of the image is <level>."
  where <level> is a verified single token with leading space:
  [' bad', ' poor', ' fair', ' good', ' excellent'].
- Trainable parameters: LLM LoRA (r=16, alpha=32) + unfrozen visual.merger (ViT frozen).
- Mode `qalign`: Standard autoregressive Cross-Entropy over the full assistant response
  with discrete hard level word binned from gt_score_norm.
- Mode `deqa`: Autoregressive CE on non-level assistant tokens + full-vocabulary Soft-Label KL
  at the <level> token position (using Data-DeQA-Score Gaussian soft targets, simultaneously
  enforcing KL_5 + in-level vocab mass) + pairwise Thurstone Fidelity Loss across DDP ranks.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from peft import LoraConfig, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import DeQADataset, resize_image_keep_aspect
from src.metrics import compute_iqa_metrics
from src.model import (
    get_inner_vlm,
    load_jev_vlm,
    save_extra_trainable,
)

LEVEL_WORDS_ASC = [" bad", " poor", " fair", " good", " excellent"]
LEVEL_WEIGHTS_ASC = [0.0, 1.0, 2.0, 3.0, 4.0]
ASSISTANT_PREFIX_TEXT = "The quality of the image is"
ASSISTANT_SUFFIX_TEXT = ".<|im_end|>"


def resolve_level_token_ids(tokenizer) -> List[int]:
    """Resolve and strictly verify single-token IDs for leading-space level words."""
    ids: List[int] = []
    for w in LEVEL_WORDS_ASC:
        enc = tokenizer.encode(w, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"Level word {w!r} did not encode to a single token: {enc}")
        ids.append(int(enc[0]))
    return ids


def build_qalign_prompt_prefix(family: str) -> str:
    """User turn + assistant header (no-thinking mode for Qwen3.5 / Qwen3-VL)."""
    if family in ("qwen3_5", "qwen3_vl", "singvl_s1"):
        return (
            "<|im_start|>user\n"
            "<|vision_start|><|image_pad|><|vision_end|>\n"
            "What is your quality rating for this image?<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n\n</think>\n\n"
        )
    return (
        "<|im_start|>user\n"
        "<|vision_start|><|image_pad|><|vision_end|>\n"
        "What is your quality rating for this image?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def score_norm_to_hard_bin(gt_score_norm: float) -> int:
    """Q-Align uniform 5-bin discretization for score in [1, 5] -> {0,1,2,3,4}."""
    # [1.0, 1.8) -> 0 (bad), [1.8, 2.6) -> 1 (poor), [2.6, 3.4) -> 2 (fair),
    # [3.4, 4.2) -> 3 (good), [4.2, 5.0] -> 4 (excellent)
    idx = int(math.floor((gt_score_norm - 1.0) / 0.8))
    return max(0, min(4, idx))


def encode_qalign_train_batch(
    ctx,
    items: Sequence[dict],
    level_ids: List[int],
    mode: str,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Build right-padded full-sequence training batch for Q-Align / DeQA-Score.

    Returns:
        (model_inputs, labels, level_logit_pos)
        - labels: -100 on prompt/padding (and also on <level> position when mode=='deqa')
        - level_logit_pos: index t where logits[b, t] predicts the <level> token
    """
    prompt_prefix = build_qalign_prompt_prefix(ctx.family)
    prompt_ids = ctx.tokenizer.encode(prompt_prefix, add_special_tokens=False)
    asst_prefix_ids = ctx.tokenizer.encode(ASSISTANT_PREFIX_TEXT, add_special_tokens=False)
    asst_suffix_ids = ctx.tokenizer.encode(ASSISTANT_SUFFIX_TEXT, add_special_tokens=False)
    if prompt_ids.count(ctx.image_token_id) != 1:
        raise ValueError(f"Expected 1 image_token_id in prompt_prefix, got {prompt_ids.count(ctx.image_token_id)}")

    resized = [
        resize_image_keep_aspect(it["image"], ctx.image_factor, ctx.min_pixels, ctx.max_pixels)
        for it in items
    ]
    img_feats = dict(
        ctx.processor.image_processor(images=resized, return_tensors="pt", do_resize=False)
    )
    grid_thw = img_feats["image_grid_thw"]

    seqs: List[List[int]] = []
    label_seqs: List[List[int]] = []
    level_logit_positions: List[int] = []

    for i, it in enumerate(items):
        n_img_tokens = int(grid_thw[i].prod().item()) // (ctx.merge_size ** 2)
        expanded_prompt: List[int] = []
        for tok in prompt_ids:
            if tok == ctx.image_token_id:
                expanded_prompt.extend([ctx.image_token_id] * n_img_tokens)
            else:
                expanded_prompt.append(tok)

        hard_bin = score_norm_to_hard_bin(float(it["gt_score_norm"]))
        level_tok = level_ids[hard_bin]

        seq = expanded_prompt + asst_prefix_ids + [level_tok] + asst_suffix_ids
        level_idx = len(expanded_prompt) + len(asst_prefix_ids)
        # Causal LM shift: logits at (level_idx - 1) predict seq[level_idx]
        level_logit_positions.append(level_idx - 1)

        lbl = (
            [-100] * len(expanded_prompt)
            + list(asst_prefix_ids)
            + ([-100] if mode == "deqa" else [level_tok])
            + list(asst_suffix_ids)
        )
        seqs.append(seq)
        label_seqs.append(lbl)

    max_len = max(len(s) for s in seqs)
    pad_id = (
        ctx.tokenizer.pad_token_id
        if ctx.tokenizer.pad_token_id is not None
        else ctx.tokenizer.eos_token_id
    )
    B = len(seqs)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long)
    labels = torch.full((B, max_len), -100, dtype=torch.long)

    for i, (s, l) in enumerate(zip(seqs, label_seqs)):
        L = len(s)
        input_ids[i, :L] = torch.tensor(s, dtype=torch.long)
        attention_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(l, dtype=torch.long)

    batch: Dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        **img_feats,
    }
    if ctx.family in ("qwen3_5", "singvl_s1"):
        batch["mm_token_type_ids"] = (input_ids == ctx.image_token_id).to(torch.int32)

    return batch, labels, torch.tensor(level_logit_positions, dtype=torch.long)


def _gather_with_grad(t: torch.Tensor) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        from torch.distributed.nn.functional import all_gather as diff_all_gather

        return torch.cat(diff_all_gather(t.contiguous()), dim=0)
    return t


class QAlignDeQATrainWrapper(nn.Module):
    """DDP-friendly training wrapper for Q-Align (CE) and DeQA-Score (CE + full-vocab Soft-KL + Fidelity)."""

    def __init__(
        self,
        vlm: nn.Module,
        level_ids: List[int],
        mode: str,
        lambda_kl: float = 1.0,
        lambda_fid: float = 1.0,
    ) -> None:
        super().__init__()
        self.vlm = vlm
        self.mode = mode
        self.lambda_kl = float(lambda_kl)
        self.lambda_fid = float(lambda_fid)
        self.register_buffer("level_ids", torch.tensor(level_ids, dtype=torch.long), persistent=False)
        self.register_buffer("level_weights", torch.tensor(LEVEL_WEIGHTS_ASC, dtype=torch.float32), persistent=False)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        level_logit_pos: torch.Tensor,
        soft_targets: torch.Tensor,
        gt_scores_0_4: torch.Tensor,
        gt_vars: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Memory-efficient forward: run base transformer and apply lm_head ONLY to supervised
        # assistant positions (+ level_logit_pos), avoiding materializing (B, L_img, V=248k) logits!
        inner = get_inner_vlm(self.vlm)
        base_out = inner.model(**batch, use_cache=False)
        hidden = base_out.last_hidden_state  # (B, L, D)

        B, L, _ = hidden.shape
        # Positions t whose next-token prediction logits[b, t] supervise shift_labels[b, t] = labels[b, t+1]
        shift_labels = labels[:, 1:]  # (B, L-1)
        valid_mask = shift_labels != -100  # (B, L-1)
        ce_hidden = hidden[:, :-1, :][valid_mask]  # (N_sup, D)
        ce_targets = shift_labels[valid_mask]  # (N_sup,)
        ce_logits = inner.lm_head(ce_hidden).float()  # (N_sup, V)
        loss_ce = F.cross_entropy(ce_logits, ce_targets)

        if self.mode == "qalign":
            zero = loss_ce.new_tensor(0.0)
            return loss_ce, {"loss": loss_ce.detach(), "ce": loss_ce.detach(), "kl": zero, "fid": zero}

        # DeQA-Score: full-vocabulary soft-label KL at <level> position + pairwise Thurstone Fidelity
        batch_idx = torch.arange(B, device=hidden.device)
        level_hidden = hidden[batch_idx, level_logit_pos, :]  # (B, D)
        level_full_logits = inner.lm_head(level_hidden).float()  # (B, V)

        log_p_full = F.log_softmax(level_full_logits, dim=-1)
        log_p_levels = log_p_full.index_select(dim=-1, index=self.level_ids)  # (B, 5)
        q = soft_targets.float().clamp_min(1e-12)
        q = q / q.sum(dim=-1, keepdim=True)
        # Exact full-vocab KL(q_full || p_full) = sum_k q_k * (log q_k - log p_full(level_k))
        # Simultaneously supervises 5-bin distribution AND suppresses non-level vocab mass!
        loss_kl = (q * (torch.log(q) - log_p_levels)).sum(dim=-1).mean()

        # Pairwise Thurstone Fidelity Loss over 5-level softmax distribution
        cand_logits = level_full_logits.index_select(dim=-1, index=self.level_ids)  # (B, 5)
        p5 = torch.softmax(cand_logits, dim=-1)
        w = self.level_weights
        pred_s = (p5 * w[None, :]).sum(dim=-1)
        pred_v = (p5 * (w[None, :] - pred_s[:, None]) ** 2).sum(dim=-1)

        if self.lambda_fid > 0.0:
            all_ps = _gather_with_grad(pred_s)
            all_pv = _gather_with_grad(pred_v)
            all_gs = _gather_with_grad(gt_scores_0_4.float())
            all_gv = _gather_with_grad(gt_vars.float())
            N = all_ps.size(0)
            if N >= 2:
                diff_p = all_ps[:, None] - all_ps[None, :]
                denom_p = torch.sqrt((all_pv[:, None] + all_pv[None, :]).clamp_min(1e-4))
                p_ij = 0.5 * (1.0 + torch.erf(diff_p / (denom_p * math.sqrt(2.0))))

                diff_g = all_gs[:, None] - all_gs[None, :]
                denom_g = torch.sqrt((all_gv[:, None] + all_gv[None, :]).clamp_min(1e-4))
                q_ij = 0.5 * (1.0 + torch.erf(diff_g / (denom_g * math.sqrt(2.0))))

                eps = 1e-6
                fid_mat = 1.0 - torch.sqrt((p_ij * q_ij).clamp_min(eps)) - torch.sqrt(
                    ((1.0 - p_ij) * (1.0 - q_ij)).clamp_min(eps)
                )
                mask = torch.triu(torch.ones((N, N), device=hidden.device, dtype=torch.bool), diagonal=1)
                loss_fid = fid_mat[mask].mean()
            else:
                loss_fid = loss_ce.new_tensor(0.0)
        else:
            loss_fid = loss_ce.new_tensor(0.0)

        loss = loss_ce + self.lambda_kl * loss_kl + self.lambda_fid * loss_fid
        return loss, {
            "loss": loss.detach(),
            "ce": loss_ce.detach(),
            "kl": loss_kl.detach(),
            "fid": loss_fid.detach(),
        }


def init_distributed() -> Tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size
    return 0, 0, 1


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _collate_raw(batch: List[dict]) -> List[dict]:
    return batch


@torch.inference_mode()
def quick_eval_koniq(ctx, dataset: DeQADataset, level_ids: List[int], device: torch.device, rank: int, world_size: int) -> dict:
    from src.eval_qalign_deqa import evaluate_qalign_dataset

    records, _ = evaluate_qalign_dataset(
        ctx=ctx,
        dataset=dataset,
        level_ids=level_ids,
        device=device,
        batch_size=2,
        num_workers=2,
        rank=rank,
        world_size=world_size,
        desc="KONIQ val",
    )
    if rank == 0:
        return compute_iqa_metrics(records)
    return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="/data/langqingqian/scrst/jeviqa/configs/baseline_koniq.yaml")
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--mode", choices=["qalign", "deqa"], required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--per-device-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--vision-lr", type=float, default=2e-5)
    parser.add_argument("--unfreeze-projector", action="store_true")
    parser.add_argument("--lambda-kl", type=float, default=1.0)
    parser.add_argument("--lambda-fid", type=float, default=1.0)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, local_rank, world_size = init_distributed()
    device = torch.device(f"cuda:{local_rank}")
    set_seed(args.seed + rank)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    deqa_root = cfg["paths"]["deqa_root"]
    out_dir = os.path.join(cfg["paths"]["output_root"], args.exp_name)
    best_lora_dir = os.path.join(out_dir, "best_lora")
    last_lora_dir = os.path.join(out_dir, "last_lora")
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        print(
            f"[{args.exp_name}] mode={args.mode} | world_size={world_size} | "
            f"bs/gpu={args.per_device_batch_size} | grad_accum={args.grad_accum_steps} | "
            f"global_bs={args.per_device_batch_size * args.grad_accum_steps * world_size} | "
            f"epochs={args.epochs} | lr={args.lr} | vision_lr={args.vision_lr} | "
            f"unfreeze_proj={args.unfreeze_projector} | kl={args.lambda_kl} | fid={args.lambda_fid}"
        )

    ctx = load_jev_vlm(
        model_path=args.model_path,
        device=str(device),
        min_pixels=int(cfg["vision"]["min_pixels"]),
        max_pixels=int(cfg["vision"]["max_pixels"]),
    )
    level_ids = resolve_level_token_ids(ctx.tokenizer)
    if rank == 0:
        print(f"[{args.exp_name}] Verified single-token level IDs: {dict(zip(LEVEL_WORDS_ASC, level_ids))}")

    vlm = ctx.model
    vlm.config.use_cache = False
    vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Attach LoRA to language linear layers only (matching Q-Align & DeQA-Score papers: ViT frozen)
    target_suffixes = set(cfg["lora"]["target_modules"])
    lang_targets: List[str] = []
    for name, mod in vlm.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if "visual" in name or "lm_head" in name:
            continue
        if name.split(".")[-1] in target_suffixes:
            lang_targets.append(name)

    lora_cfg = LoraConfig(
        r=int(cfg["lora"]["r"]),
        lora_alpha=int(cfg["lora"]["lora_alpha"]),
        lora_dropout=float(cfg["lora"]["lora_dropout"]),
        target_modules=lang_targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    vlm = get_peft_model(vlm, lora_cfg)
    ctx.model = vlm

    if args.unfreeze_projector:
        inner = get_inner_vlm(vlm)
        if hasattr(inner, "model") and hasattr(inner.model, "visual") and hasattr(inner.model.visual, "merger"):
            for p in inner.model.visual.merger.parameters():
                p.requires_grad = True
        elif hasattr(inner, "visual") and hasattr(inner.visual, "merger"):
            for p in inner.visual.merger.parameters():
                p.requires_grad = True
        else:
            raise AttributeError("Could not locate visual.merger to unfreeze")

    lang_params, proj_params = [], []
    for name, p in vlm.named_parameters():
        if not p.requires_grad:
            continue
        if "visual.merger" in name:
            proj_params.append(p)
        else:
            lang_params.append(p)

    n_lang = sum(p.numel() for p in lang_params)
    n_proj = sum(p.numel() for p in proj_params)
    n_tot = sum(p.numel() for p in vlm.parameters())
    if rank == 0:
        print(
            f"[{args.exp_name}] Matched {len(lang_targets)} lang linear layers | "
            f"Trainable: {n_lang + n_proj:,} / {n_tot:,} ({100.0*(n_lang+n_proj)/n_tot:.3f}%) | "
            f"LangLoRA: {n_lang:,} | VisMerger: {n_proj:,}"
        )

    wrapper = QAlignDeQATrainWrapper(
        vlm=vlm,
        level_ids=level_ids,
        mode=args.mode,
        lambda_kl=args.lambda_kl,
        lambda_fid=args.lambda_fid,
    ).to(device)
    ddp_model: nn.Module = (
        DDP(wrapper, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        if world_size > 1
        else wrapper
    )

    param_groups = [{"params": lang_params, "lr": args.lr}]
    if proj_params:
        param_groups.append({"params": proj_params, "lr": args.vision_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)

    train_ds = DeQADataset(deqa_root, cfg["datasets"]["train"]["meta"], max_samples=args.max_train_samples)
    val_ds = DeQADataset(deqa_root, cfg["datasets"]["eval"][0]["meta"])
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if world_size > 1 else None
    loader = DataLoader(
        train_ds,
        batch_size=args.per_device_batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=2,
        collate_fn=_collate_raw,
        drop_last=True,
    )

    opt_steps_per_epoch = math.ceil(len(loader) / args.grad_accum_steps)
    total_opt_steps = opt_steps_per_epoch * args.epochs
    if args.max_steps is not None:
        total_opt_steps = min(total_opt_steps, args.max_steps)
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if rank == 0:
        print(
            f"[{args.exp_name}] Train samples={len(train_ds)} | microbatches/epoch={len(loader)} | "
            f"opt_steps/epoch={opt_steps_per_epoch} | total_opt_steps={total_opt_steps} | warmup={warmup_steps}"
        )

    global_step = 0
    best_srcc = -1.0
    train_log: List[dict] = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        ddp_model.train()
        optimizer.zero_grad(set_to_none=True)
        t_ep = time.perf_counter()
        accum_stats = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "fid": 0.0}
        accum_cnt = 0

        for step_idx, items in enumerate(loader):
            is_sync_step = ((step_idx + 1) % args.grad_accum_steps == 0) or (step_idx + 1 == len(loader))
            batch_cpu, labels_cpu, level_pos_cpu = encode_qalign_train_batch(ctx, items, level_ids, args.mode)
            batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}
            labels_dev = labels_cpu.to(device, non_blocking=True)
            level_pos_dev = level_pos_cpu.to(device, non_blocking=True)

            soft_t = torch.tensor(np.stack([it["soft_target"] for it in items]), dtype=torch.float32, device=device)
            gt_s = torch.tensor([float(it["gt_score_norm"]) - 1.0 for it in items], dtype=torch.float32, device=device)
            gt_v = torch.tensor(
                [(float(it["std_norm"]) ** 2) if it["std_norm"] is not None else 0.25 for it in items],
                dtype=torch.float32,
                device=device,
            )

            ctx_mgr = ddp_model.no_sync() if (world_size > 1 and not is_sync_step) else torch.enable_grad()
            with ctx_mgr:
                loss, stats = ddp_model(batch_dev, labels_dev, level_pos_dev, soft_t, gt_s, gt_v)
                (loss / args.grad_accum_steps).backward()

            for k in accum_stats:
                accum_stats[k] += float(stats[k].item())
            accum_cnt += 1

            if is_sync_step:
                gnorm = float(torch.nn.utils.clip_grad_norm_(vlm.parameters(), 1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if rank == 0 and (global_step <= 5 or global_step % 20 == 0 or global_step == total_opt_steps):
                    avg = {k: v / max(accum_cnt, 1) for k, v in accum_stats.items()}
                    vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    cur_lr = optimizer.param_groups[0]["lr"]
                    print(
                        f"  [E{epoch}/{args.epochs} step {global_step}/{total_opt_steps}] "
                        f"loss={avg['loss']:.4f} (ce={avg['ce']:.4f}, kl={avg['kl']:.4f}, fid={avg['fid']:.4f}) | "
                        f"gnorm={gnorm:.3f} | lr={cur_lr:.2e} | peak_vram={vram:.2f}GB",
                        flush=True,
                    )
                    train_log.append({"epoch": epoch, "step": global_step, **avg, "gnorm": gnorm, "lr": cur_lr})
                accum_stats = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "fid": 0.0}
                accum_cnt = 0

                if args.max_steps is not None and global_step >= args.max_steps:
                    break

        if args.max_steps is not None and global_step >= args.max_steps:
            break

        if not args.skip_eval:
            if world_size > 1:
                dist.barrier()
            val_metrics = quick_eval_koniq(ctx, val_ds, level_ids, device, rank, world_size)
            if rank == 0:
                srcc = val_metrics["SRCC"]
                ep_min = (time.perf_counter() - t_ep) / 60.0
                print(
                    f"==> [Epoch {epoch}/{args.epochs} done in {ep_min:.1f}m] "
                    f"KONIQ SRCC={srcc:.4f} | PLCC_4p={val_metrics['PLCC_4p']:.4f} | "
                    f"RMSE_norm={val_metrics['RMSE_norm']:.4f} | Err-Var SRCC={val_metrics['Error_Var_SRCC']:.4f}",
                    flush=True,
                )
                if srcc > best_srcc:
                    best_srcc = srcc
                    vlm.save_pretrained(best_lora_dir)
                    save_extra_trainable(vlm, best_lora_dir)
                    print(f"    Saved new best checkpoint (SRCC={best_srcc:.4f}) to {best_lora_dir}", flush=True)
            if world_size > 1:
                dist.barrier()

    if rank == 0:
        vlm.save_pretrained(last_lora_dir)
        save_extra_trainable(vlm, last_lora_dir)
        if not os.path.exists(best_lora_dir):
            vlm.save_pretrained(best_lora_dir)
            save_extra_trainable(vlm, best_lora_dir)
        with open(os.path.join(out_dir, "train_log.json"), "w", encoding="utf-8") as f:
            json.dump(train_log, f, indent=2)
        tot_min = (time.perf_counter() - t_start) / 60.0
        vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(
            f"[{args.exp_name}] Finished in {tot_min:.2f} min | global_step={global_step} | "
            f"best_koniq_srcc={best_srcc:.4f} | peak_vram={vram:.2f} GB"
        )

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
