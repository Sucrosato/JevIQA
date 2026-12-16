#!/usr/bin/env python3
"""Direction 4 (Part B): Generate multi-view TTA predictions for Uncertainty-Gated Test-Time Scaling.

Views generated (reusing existing orig forward predictions in outputs/<exp>/preds/<DATASET>.jsonl):
  - hflip_rev: Horizontal flip + reversed option order (cancels spatial & order bias in 1 extra pass)
  - crop85_fwd: 85% center crop + forward option order (focal detail view, zero token overhead)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List

import torch
import yaml
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path("/data/langqingqian/scrst/jeviqa")
sys.path.insert(0, str(ROOT))
from src.data import DeQADataset
from src.model import forward_last_token_logits, load_jev_vlm


def _collate_raw(batch: List[dict]) -> List[dict]:
    return batch


def transform_image(img: Image.Image, view: str) -> Image.Image:
    if view == "hflip_rev":
        return ImageOps.mirror(img)
    if view == "crop85_fwd":
        w, h = img.size
        nw, nh = max(32, int(round(w * 0.85))), max(32, int(round(h * 0.85)))
        left = (w - nw) // 2
        top = (h - nh) // 2
        return img.crop((left, top, left + nw, top + nh))
    raise ValueError(f"Unknown view: {view}")


@torch.inference_mode()
def run_view(ctx, dataset: DeQADataset, ds_name: str, view: str, device: torch.device, batch_size: int = 2) -> List[dict]:
    reverse_order = view.endswith("_rev")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=_collate_raw)
    ctx.model.eval()
    option_ids_t = torch.tensor(ctx.option_ids, dtype=torch.long, device=device)

    records: List[dict] = []
    t_fwd = 0.0
    n_proc = 0
    first = True

    for items in tqdm(loader, desc=f"{ds_name} [{view}]"):
        images = [transform_image(it["image"], view) for it in items]
        batch_cpu, seq_lens, weights = ctx.encode_batch(images, reverse_order=reverse_order)
        batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}
        w_t = torch.tensor(weights, dtype=torch.float32, device=device)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        full_logits = forward_last_token_logits(ctx.model, batch_dev, seq_lens)
        cand_logits = full_logits.index_select(dim=-1, index=option_ids_t).float()
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        if first:
            first = False
        else:
            t_fwd += dt
            n_proc += len(items)

        probs = torch.softmax(cand_logits, dim=-1)
        pred_scores = (probs * w_t[None, :]).sum(dim=-1)
        variances = (probs * (w_t[None, :] - pred_scores[:, None]) ** 2).sum(dim=-1)
        entropies = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)

        if reverse_order:
            canon_logits = torch.flip(cand_logits, dims=[-1])
            canon_probs = torch.flip(probs, dims=[-1])
        else:
            canon_logits = cand_logits
            canon_probs = probs

        for i, it in enumerate(items):
            records.append(
                {
                    "index": int(it["index"]),
                    "id": it["id"],
                    "gt_score": float(it["gt_score"]),
                    "gt_score_norm": float(it["gt_score_norm"]),
                    "pred_score": float(pred_scores[i].item()),
                    "logits": canon_logits[i].cpu().tolist(),
                    "probs": canon_probs[i].cpu().tolist(),
                    "variance": float(variances[i].item()),
                    "entropy": float(entropies[i].item()),
                }
            )

    ms_per_img = (t_fwd / max(n_proc, 1)) * 1000.0
    print(f"[{ds_name} | {view}] N={len(records)} | {ms_per_img:.1f} ms/img")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--lora-path", default=None)
    parser.add_argument("--weight-alpha", type=float, default=1.0)
    parser.add_argument("--views", nargs="+", default=["hflip_rev", "crop85_fwd"])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--config", default=str(ROOT / "configs" / "baseline_koniq.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda:0")
    ctx = load_jev_vlm(
        model_path=args.model_path,
        device=str(device),
        min_pixels=int(cfg["vision"]["min_pixels"]),
        max_pixels=int(cfg["vision"]["max_pixels"]),
        lora_adapter_path=args.lora_path,
        merge_lora=(args.lora_path is not None),
        weight_alpha=args.weight_alpha,
    )

    out_dir = ROOT / "outputs" / args.exp_name / "preds_tta"
    out_dir.mkdir(parents=True, exist_ok=True)

    deqa_root = cfg["paths"]["deqa_root"]
    for spec in cfg["datasets"]["eval"]:
        ds_name = spec["name"]
        ds = DeQADataset(deqa_root, spec["meta"])
        for view in args.views:
            out_path = out_dir / f"{ds_name}_{view}.jsonl"
            if out_path.exists():
                print(f"Skipping existing {out_path}")
                continue
            recs = run_view(ctx, ds, ds_name, view, device, batch_size=args.batch_size)
            with out_path.open("w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
