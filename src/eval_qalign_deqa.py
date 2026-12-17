#!/usr/bin/env python3
"""Multi-dataset evaluation for Q-Align & DeQA-Score on Qwen3.5-4B (single-GPU or torchrun DDP).

Uses the exact original Q-Align / DeQA-Score readout:
prefill up to "The quality of the image is" and extract logits of the 5 single-token
leading-space level words [' bad', ' poor', ' fair', ' good', ' excellent'].
Saves outputs in the exact same JSON/MD format as src/eval_iqa.py so summarize_results.py
can include them directly in baseline_comparison.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import DeQADataset, resize_image_keep_aspect
from src.metrics import compute_iqa_metrics
from src.model import forward_last_token_logits, load_jev_vlm
from src.train_qalign_deqa import (
    ASSISTANT_PREFIX_TEXT,
    LEVEL_WEIGHTS_ASC,
    LEVEL_WORDS_ASC,
    build_qalign_prompt_prefix,
    resolve_level_token_ids,
)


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


def _collate_raw(batch: List[dict]) -> List[dict]:
    return batch


def encode_qalign_eval_batch(ctx, images) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    prompt = build_qalign_prompt_prefix(ctx.family) + ASSISTANT_PREFIX_TEXT
    base_ids = ctx.tokenizer.encode(prompt, add_special_tokens=False)
    if base_ids.count(ctx.image_token_id) != 1:
        raise ValueError(f"Expected 1 image_token_id in eval prompt, got {base_ids.count(ctx.image_token_id)}")

    resized = [
        resize_image_keep_aspect(img, ctx.image_factor, ctx.min_pixels, ctx.max_pixels)
        for img in images
    ]
    img_feats = dict(
        ctx.processor.image_processor(images=resized, return_tensors="pt", do_resize=False)
    )
    grid_thw = img_feats["image_grid_thw"]

    expanded_seqs: List[List[int]] = []
    for i in range(len(images)):
        n_img_tokens = int(grid_thw[i].prod().item()) // (ctx.merge_size ** 2)
        seq: List[int] = []
        for tok in base_ids:
            if tok == ctx.image_token_id:
                seq.extend([ctx.image_token_id] * n_img_tokens)
            else:
                seq.append(tok)
        expanded_seqs.append(seq)

    seq_lens = [len(s) for s in expanded_seqs]
    max_len = max(seq_lens)
    pad_id = (
        ctx.tokenizer.pad_token_id
        if ctx.tokenizer.pad_token_id is not None
        else ctx.tokenizer.eos_token_id
    )
    input_ids = torch.full((len(images), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(images), max_len), dtype=torch.long)
    for i, seq in enumerate(expanded_seqs):
        L = len(seq)
        input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :L] = 1

    batch: Dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        **img_feats,
    }
    if ctx.family in ("qwen3_5", "singvl_s1"):
        batch["mm_token_type_ids"] = (input_ids == ctx.image_token_id).to(torch.int32)
    return batch, torch.tensor(seq_lens, dtype=torch.long)


@torch.inference_mode()
def evaluate_qalign_dataset(
    ctx,
    dataset: DeQADataset,
    level_ids: List[int],
    device: torch.device,
    batch_size: int = 1,
    num_workers: int = 2,
    rank: int = 0,
    world_size: int = 1,
    desc: str = "",
) -> Tuple[List[dict], dict]:
    indices = list(range(rank, len(dataset), world_size))
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=_collate_raw)

    ctx.model.eval()
    torch.cuda.reset_peak_memory_stats(device)
    level_ids_t = torch.tensor(level_ids, dtype=torch.long, device=device)
    w_t = torch.tensor(LEVEL_WEIGHTS_ASC, dtype=torch.float32, device=device)

    local_records: List[dict] = []
    forward_time_sec = 0.0
    n_processed = 0
    first_batch = True

    for items in tqdm(loader, desc=desc, disable=(rank != 0)):
        images = [it["image"] for it in items]
        batch_cpu, seq_lens = encode_qalign_eval_batch(ctx, images)
        batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        full_logits = forward_last_token_logits(ctx.model, batch_dev, seq_lens)
        cand_logits = full_logits.index_select(dim=-1, index=level_ids_t).float()
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0

        if first_batch:
            first_batch = False
        else:
            forward_time_sec += dt
            n_processed += len(items)

        probs = torch.softmax(cand_logits, dim=-1)
        pred_scores = (probs * w_t[None, :]).sum(dim=-1)
        variances = (probs * (w_t[None, :] - pred_scores[:, None]) ** 2).sum(dim=-1)
        entropies = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)

        for i, it in enumerate(items):
            local_records.append(
                {
                    "index": int(it["index"]),
                    "id": it["id"],
                    "image": it["image_path"],
                    "gt_score": float(it["gt_score"]),
                    "gt_score_norm": float(it["gt_score_norm"]),
                    "pred_score": float(pred_scores[i].item()),
                    "logits": cand_logits[i].cpu().tolist(),
                    "probs": probs[i].cpu().tolist(),
                    "variance": float(variances[i].item()),
                    "entropy": float(entropies[i].item()),
                    "soft_target": it["soft_target"].tolist(),
                }
            )

    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    local_perf = {
        "forward_time_sec": forward_time_sec,
        "n_processed": n_processed,
        "peak_vram_gb": peak_vram_gb,
    }

    if world_size > 1:
        gathered_records: List[List[dict]] = [None] * world_size  # type: ignore
        gathered_perf: List[dict] = [None] * world_size  # type: ignore
        dist.all_gather_object(gathered_records, local_records)
        dist.all_gather_object(gathered_perf, local_perf)
        all_records = [r for sub in gathered_records for r in sub]
        all_records.sort(key=lambda r: r["index"])
        tot_t = sum(p["forward_time_sec"] for p in gathered_perf)
        tot_n = sum(p["n_processed"] for p in gathered_perf)
        perf = {
            "ms_per_image": (tot_t / max(tot_n, 1)) * 1000.0,
            "peak_vram_gb": max(p["peak_vram_gb"] for p in gathered_perf),
        }
    else:
        all_records = sorted(local_records, key=lambda r: r["index"])
        perf = {
            "ms_per_image": (forward_time_sec / max(n_processed, 1)) * 1000.0,
            "peak_vram_gb": peak_vram_gb,
        }

    return all_records, perf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="/data/langqingqian/scrst/jeviqa/configs/baseline_koniq.yaml")
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--lora-adapter", default=None)
    parser.add_argument("--merge-lora", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    rank, local_rank, world_size = init_distributed()
    device = torch.device(f"cuda:{local_rank}")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    deqa_root = cfg["paths"]["deqa_root"]
    output_root = cfg["paths"]["output_root"]
    results_root = cfg["paths"]["results_root"]
    min_pixels = int(cfg["vision"]["min_pixels"])
    max_pixels = int(cfg["vision"]["max_pixels"])

    if rank == 0:
        os.makedirs(os.path.join(output_root, args.exp_name, "preds"), exist_ok=True)
        os.makedirs(results_root, exist_ok=True)

    ctx = load_jev_vlm(
        model_path=args.model_path,
        device=str(device),
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        lora_adapter_path=args.lora_adapter,
        merge_lora=args.merge_lora,
    )
    level_ids = resolve_level_token_ids(ctx.tokenizer)

    all_ds_records: Dict[str, List[dict]] = {}
    all_ds_perf: Dict[str, dict] = {}
    for spec in cfg["datasets"]["eval"]:
        ds_name = spec["name"]
        ds = DeQADataset(deqa_root, spec["meta"])
        records, perf = evaluate_qalign_dataset(
            ctx=ctx,
            dataset=ds,
            level_ids=level_ids,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            rank=rank,
            world_size=world_size,
            desc=f"{args.exp_name} | {ds_name}",
        )
        all_ds_records[ds_name] = records
        all_ds_perf[ds_name] = perf
        if rank == 0:
            pred_path = os.path.join(output_root, args.exp_name, "preds", f"{ds_name}.jsonl")
            with open(pred_path, "w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")

    if rank == 0:
        koniq_metrics = compute_iqa_metrics(all_ds_records["KONIQ"], temperature=None)
        cal_temp = koniq_metrics["Calib_Temp_T"]

        metrics_by_ds: Dict[str, dict] = {}
        for spec in cfg["datasets"]["eval"]:
            ds_name = spec["name"]
            m = koniq_metrics if ds_name == "KONIQ" else compute_iqa_metrics(all_ds_records[ds_name], temperature=cal_temp)
            m.update(all_ds_perf[ds_name])
            metrics_by_ds[ds_name] = m

        summary = {
            "exp_name": args.exp_name,
            "model_path": args.model_path,
            "family": ctx.family,
            "prompt_style": "qalign_deqa_level_words",
            "lora_adapter": args.lora_adapter,
            "option_labels": LEVEL_WORDS_ASC,
            "option_ids": level_ids,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "calibration_temp_from_koniq": cal_temp,
            "datasets": metrics_by_ds,
            "order_bias": None,
        }

        md_lines = [
            f"# Evaluation Summary: `{args.exp_name}`",
            "",
            f"- **Model**: `{args.model_path}` (family=`{ctx.family}`, prompt_style=`qalign_deqa_level_words`)",
            f"- **LoRA Adapter**: `{args.lora_adapter}` (extra_trainable=`{len(ctx.extra_trainable_keys)}`)",
            f"- **Level Words / IDs**: `{LEVEL_WORDS_ASC}` / `{level_ids}`",
            f"- **Resolution**: `min_pixels={min_pixels}`, `max_pixels={max_pixels}`",
            f"- **Calibration Temp T (fit on KONIQ)**: `{cal_temp:.4f}`",
            "",
            "## Multi-Dataset Performance",
            "",
            "| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for ds_name, m in metrics_by_ds.items():
            md_lines.append(
                f"| {ds_name} | {m['n_samples']} | {m['SRCC']:.4f} | {m['PLCC_raw']:.4f} | {m['PLCC_4p']:.4f} | "
                f"{m['RMSE_norm']:.4f} | {m['Error_Var_SRCC']:.4f} | {m['Error_Entropy_SRCC']:.4f} | "
                f"{m['Error_AUROC_Var']:.4f} | {m['Error_AUROC_Entropy']:.4f} | "
                f"{m['TS_Hard_NLL']:.4f} | {m['TS_ECE']:.4f} | {m['ms_per_image']:.1f} | {m['peak_vram_gb']:.2f} |"
            )

        out_json = os.path.join(results_root, f"{args.exp_name}_summary.json")
        out_md = os.path.join(results_root, f"{args.exp_name}_summary.md")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        with open(out_md, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")
        print("\n" + "\n".join(md_lines) + "\n")
        print(f"Saved summary to {out_json} and {out_md}")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
