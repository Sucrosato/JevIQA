#!/usr/bin/env python3
"""Unified multi-dataset IQA evaluation script (single-GPU or torchrun multi-GPU sharded)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import DeQADataset
from src.metrics import compute_iqa_metrics, compute_order_bias_metrics
from src.model import JevVLMContext, forward_last_token_logits, load_jev_vlm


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


def _collate_raw(batch: List[dict]) -> List[dict]:
    return batch


@torch.inference_mode()
def evaluate_dataset(
    ctx: JevVLMContext,
    dataset: DeQADataset,
    device: torch.device,
    batch_size: int = 1,
    num_workers: int = 2,
    reverse_order: bool = False,
    rank: int = 0,
    world_size: int = 1,
    desc: str = "",
) -> tuple[List[dict], dict]:
    """Run sharded inference on `dataset`, gather on rank 0, and return (records, perf_stats)."""
    indices = list(range(rank, len(dataset), world_size))
    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate_raw,
        pin_memory=False,
    )

    ctx.model.eval()
    torch.cuda.reset_peak_memory_stats(device)
    option_ids_t = torch.tensor(ctx.option_ids, dtype=torch.long, device=device)

    local_records: List[dict] = []
    forward_time_sec = 0.0
    n_processed = 0
    # Warmup exclusion for first batch latency
    first_batch = True

    iterator = tqdm(loader, desc=desc, disable=(rank != 0))
    for items in iterator:
        images = [it["image"] for it in items]
        batch_cpu, seq_lens, weights = ctx.encode_batch(images, reverse_order=reverse_order)
        batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}
        w_t = torch.tensor(weights, dtype=torch.float32, device=device)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        full_logits = forward_last_token_logits(ctx.model, batch_dev, seq_lens)
        cand_logits = full_logits.index_select(dim=-1, index=option_ids_t).float()
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0

        if first_batch:
            first_batch = False
        else:
            forward_time_sec += dt
            n_processed += len(items)

        if not torch.isfinite(cand_logits).all().item():
            raise RuntimeError(f"Non-finite candidate logits encountered during eval of {desc}")

        probs = torch.softmax(cand_logits, dim=-1)  # (B, 5)
        pred_scores = (probs * w_t[None, :]).sum(dim=-1)  # (B,) in [0, 4]
        variances = (probs * (w_t[None, :] - pred_scores[:, None]) ** 2).sum(dim=-1)
        entropies = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)

        # Canonicalize logits & probs to ascending order [Bad, Poor, Fair, Good, Excellent]
        if reverse_order:
            canon_logits = torch.flip(cand_logits, dims=[-1])
            canon_probs = torch.flip(probs, dims=[-1])
        else:
            canon_logits = cand_logits
            canon_probs = probs

        canon_logits_list = canon_logits.cpu().tolist()
        canon_probs_list = canon_probs.cpu().tolist()
        pred_list = pred_scores.cpu().tolist()
        var_list = variances.cpu().tolist()
        ent_list = entropies.cpu().tolist()

        for i, it in enumerate(items):
            local_records.append(
                {
                    "index": int(it["index"]),
                    "id": it["id"],
                    "image": it["image_path"],
                    "gt_score": float(it["gt_score"]),
                    "gt_score_norm": float(it["gt_score_norm"]),
                    "pred_score": float(pred_list[i]),
                    "logits": [float(x) for x in canon_logits_list[i]],
                    "probs": [float(x) for x in canon_probs_list[i]],
                    "variance": float(var_list[i]),
                    "entropy": float(ent_list[i]),
                    "soft_target": [float(x) for x in it["soft_target"].tolist()],
                }
            )

    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    local_perf = {
        "forward_time_sec": forward_time_sec,
        "n_timed": n_processed,
        "peak_vram_gb": peak_vram_gb,
    }

    if world_size > 1:
        gathered_records: List[Optional[List[dict]]] = [None] * world_size
        gathered_perf: List[Optional[dict]] = [None] * world_size
        dist.all_gather_object(gathered_records, local_records)
        dist.all_gather_object(gathered_perf, local_perf)
        all_records = [r for shard in gathered_records if shard for r in shard]
        all_records.sort(key=lambda r: r["index"])
        total_time = sum(p["forward_time_sec"] for p in gathered_perf if p)
        total_n = sum(p["n_timed"] for p in gathered_perf if p)
        max_vram = max(p["peak_vram_gb"] for p in gathered_perf if p)
        # Note: total_time / total_n is single-GPU average latency per image!
        avg_ms = (total_time / max(total_n, 1)) * 1000.0
        perf = {"avg_ms_per_img": avg_ms, "peak_vram_gb": max_vram}
    else:
        all_records = sorted(local_records, key=lambda r: r["index"])
        avg_ms = (forward_time_sec / max(n_processed, 1)) * 1000.0
        perf = {"avg_ms_per_img": avg_ms, "peak_vram_gb": peak_vram_gb}

    return all_records, perf


def format_summary_markdown(summary: dict) -> str:
    lines = [
        f"# Evaluation Summary: `{summary['exp_name']}`",
        "",
        f"- **Model**: `{summary['model_path']}` (family=`{summary['family']}`, prompt_style=`{summary.get('prompt_style', summary['family'])}`, prefix_bidir=`{summary.get('prefix_bidir', summary['family'] == 'singvl_s1')}`)",
        f"- **LoRA Adapter**: `{summary.get('lora_adapter') or 'None (Zero-shot)'}` (extra_trainable=`{summary.get('extra_trainable_count', 0)}`, weight_alpha=`{summary.get('weight_alpha', 1.0)}`)",
        f"- **Option Labels / IDs**: `{summary['option_labels']}` / `{summary['option_ids']}`",
        f"- **Resolution**: `min_pixels={summary['min_pixels']}`, `max_pixels={summary['max_pixels']}`",
        f"- **Calibration Temp T (fit on KONIQ)**: `{summary['koniq_temp_T']:.4f}`",
        "",
        "## Multi-Dataset Performance",
        "",
        "| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ds_name, m in summary["datasets"].items():
        lines.append(
            f"| {ds_name} | {m['n_samples']} | {m['SRCC']:.4f} | {m['PLCC_raw']:.4f} | {m['PLCC_4p']:.4f} | "
            f"{m['RMSE_norm']:.4f} | {m['Error_Var_SRCC']:.4f} | {m['Error_Entropy_SRCC']:.4f} | "
            f"{m['Error_AUROC_Var']:.4f} | {m['Error_AUROC_Entropy']:.4f} | {m['TS_NLL']:.4f} | {m['TS_ECE']:.4f} | "
            f"{m['avg_ms_per_img']:.1f} | {m['peak_vram_gb']:.2f} |"
        )
    if summary.get("order_bias_livew"):
        ob = summary["order_bias_livew"]
        lines.extend(
            [
                "",
                "## Order-Bias Probe (LIVE-WILD Forward vs Reverse)",
                "",
                "| Metric | Value |",
                "| :--- | ---: |",
                f"| SRCC_fwd | {ob['SRCC_fwd']:.4f} |",
                f"| SRCC_rev | {ob['SRCC_rev']:.4f} |",
                f"| Delta_SRCC (rev - fwd) | {ob['Delta_SRCC']:+.4f} |",
                f"| Mean \\|s_fwd - s_rev\\| | {ob['Mean_Abs_Diff']:.4f} |",
                f"| Mean (s_fwd - s_rev) | {ob['Mean_Signed_Diff']:+.4f} |",
                f"| Fwd-Rev SRCC | {ob['Fwd_Rev_SRCC']:.4f} |",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Unified Jev-IQA Multi-Dataset Evaluation")
    parser.add_argument("--config", default="/data/langqingqian/scrst/jeviqa/configs/baseline_koniq.yaml")
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--lora-adapter", default=None)
    parser.add_argument("--merge-lora", action="store_true")
    parser.add_argument("--weight-alpha", type=float, default=1.0, help="WiSE-FT interpolation weight in [0, 1]")
    parser.add_argument("--min-pixels", type=int, default=None)
    parser.add_argument("--max-pixels", type=int, default=None)
    parser.add_argument("--force-prefix-bidir", action="store_true")
    parser.add_argument("--prompt-style", default=None, choices=["qwen3_5", "singvl_s1", "qwen3_vl", "qwen2_5_vl"])
    parser.add_argument("--datasets", nargs="+", default=None, help="Subset of dataset names to evaluate")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--skip-order-bias", action="store_true")
    args = parser.parse_args()

    rank, local_rank, world_size = init_distributed()
    device = torch.device(f"cuda:{local_rank}")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    deqa_root = cfg["paths"]["deqa_root"]
    output_root = cfg["paths"]["output_root"]
    results_root = cfg["paths"]["results_root"]
    min_pixels = args.min_pixels if args.min_pixels is not None else int(cfg["vision"]["min_pixels"])
    max_pixels = args.max_pixels if args.max_pixels is not None else int(cfg["vision"]["max_pixels"])

    if rank == 0:
        os.makedirs(os.path.join(output_root, args.exp_name, "preds"), exist_ok=True)
        os.makedirs(results_root, exist_ok=True)
        print(
            f"[{args.exp_name}] Loading model from {args.model_path} "
            f"(world_size={world_size}, pixels=[{min_pixels},{max_pixels}], "
            f"force_bidir={args.force_prefix_bidir}, prompt_style={args.prompt_style or 'auto'})..."
        )

    ctx = load_jev_vlm(
        model_path=args.model_path,
        device=str(device),
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        lora_adapter_path=args.lora_adapter,
        merge_lora=args.merge_lora,
        force_prefix_bidir=args.force_prefix_bidir,
        prompt_style=args.prompt_style,
        weight_alpha=args.weight_alpha,
    )

    eval_specs = cfg["datasets"]["eval"]
    if args.datasets:
        wanted = set(args.datasets)
        eval_specs = [s for s in eval_specs if s["name"] in wanted]

    all_ds_records: Dict[str, List[dict]] = {}
    all_ds_perf: Dict[str, dict] = {}

    for spec in eval_specs:
        ds_name = spec["name"]
        ds = DeQADataset(deqa_root, spec["meta"], max_samples=args.max_samples)
        records, perf = evaluate_dataset(
            ctx=ctx,
            dataset=ds,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            reverse_order=False,
            rank=rank,
            world_size=world_size,
            desc=f"{args.exp_name} | {ds_name}",
        )
        if rank == 0:
            all_ds_records[ds_name] = records
            all_ds_perf[ds_name] = perf
            pred_path = os.path.join(output_root, args.exp_name, "preds", f"{ds_name}.jsonl")
            with open(pred_path, "w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Order-bias probe on LIVE-WILD
    order_bias_metrics = None
    livew_spec = next((s for s in eval_specs if s["name"] == "LIVE-WILD"), None)
    if livew_spec is not None and not args.skip_order_bias:
        ds_livew = DeQADataset(deqa_root, livew_spec["meta"], max_samples=args.max_samples)
        rev_records, _ = evaluate_dataset(
            ctx=ctx,
            dataset=ds_livew,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            reverse_order=True,
            rank=rank,
            world_size=world_size,
            desc=f"{args.exp_name} | LIVE-WILD (rev)",
        )
        if rank == 0:
            pred_rev_path = os.path.join(output_root, args.exp_name, "preds", "LIVE-WILD_rev.jsonl")
            with open(pred_rev_path, "w", encoding="utf-8") as f:
                for rec in rev_records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            order_bias_metrics = compute_order_bias_metrics(all_ds_records["LIVE-WILD"], rev_records)

    if rank == 0:
        # Fit calibration temperature T on KONIQ (if evaluated), else per-dataset
        koniq_temp_T = None
        ds_metrics: Dict[str, dict] = {}
        if "KONIQ" in all_ds_records:
            m_koniq = compute_iqa_metrics(all_ds_records["KONIQ"], temperature=None)
            koniq_temp_T = m_koniq["Temp_T"]
            m_koniq.update(all_ds_perf["KONIQ"])
            ds_metrics["KONIQ"] = m_koniq

        for spec in eval_specs:
            ds_name = spec["name"]
            if ds_name == "KONIQ":
                continue
            m = compute_iqa_metrics(all_ds_records[ds_name], temperature=koniq_temp_T)
            m.update(all_ds_perf[ds_name])
            ds_metrics[ds_name] = m

        summary = {
            "exp_name": args.exp_name,
            "model_path": args.model_path,
            "family": ctx.family,
            "prompt_style": ctx.prompt_style,
            "prefix_bidir": ctx.prefix_bidir,
            "lora_adapter": args.lora_adapter,
            "extra_trainable_count": len(ctx.extra_trainable_keys),
            "weight_alpha": args.weight_alpha,
            "option_labels": ctx.option_labels,
            "option_ids": ctx.option_ids,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "koniq_temp_T": koniq_temp_T if koniq_temp_T is not None else 1.0,
            "datasets": ds_metrics,
            "order_bias_livew": order_bias_metrics,
        }

        json_path = os.path.join(results_root, f"{args.exp_name}_summary.json")
        md_path = os.path.join(results_root, f"{args.exp_name}_summary.md")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        md_text = format_summary_markdown(summary)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_text)

        print("\n" + md_text)
        print(f"Saved summary to {json_path} and {md_path}")

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
