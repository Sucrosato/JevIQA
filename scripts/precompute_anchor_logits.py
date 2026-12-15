#!/usr/bin/env python3
"""Precompute frozen base model 5-class option logits (forward & reverse) on KonIQ-7k for Anchor-KL."""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import DeQADataset
from src.eval_iqa import init_distributed
from src.model import forward_last_token_logits, load_jev_vlm


def _collate(batch):
    return batch


@torch.inference_mode()
def extract_logits(ctx, ds, device, reverse_order: bool, rank: int, world_size: int, batch_size: int = 2):
    indices = list(range(rank, len(ds), world_size))
    loader = DataLoader(Subset(ds, indices), batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=_collate)
    opt_ids = torch.tensor(ctx.option_ids, dtype=torch.long, device=device)
    local_pairs = []
    for items in tqdm(loader, desc=f"anchor {'rev' if reverse_order else 'fwd'}", disable=(rank != 0)):
        b_cpu, seq_lens, _ = ctx.encode_batch([it["image"] for it in items], reverse_order=reverse_order)
        b_dev = {k: v.to(device, non_blocking=True) for k, v in b_cpu.items()}
        cand = forward_last_token_logits(ctx.model, b_dev, seq_lens).index_select(-1, opt_ids).float().cpu()
        for i, it in enumerate(items):
            local_pairs.append((int(it["index"]), cand[i]))

    if world_size > 1:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local_pairs)
        pairs = [p for shard in gathered for p in shard]
    else:
        pairs = local_pairs
    pairs.sort(key=lambda x: x[0])
    return torch.stack([p[1] for p in pairs], dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="/data/langqingqian/scrst/jeviqa/configs/baseline_koniq.yaml")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    rank, local_rank, world_size = init_distributed()
    device = torch.device(f"cuda:{local_rank}")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ds = DeQADataset(cfg["paths"]["deqa_root"], cfg["datasets"]["train"]["meta"])
    ctx = load_jev_vlm(
        model_path=args.model_path,
        device=str(device),
        min_pixels=int(cfg["vision"]["min_pixels"]),
        max_pixels=int(cfg["vision"]["max_pixels"]),
    )
    ctx.model.eval()

    fwd = extract_logits(ctx, ds, device, reverse_order=False, rank=rank, world_size=world_size, batch_size=args.batch_size)
    rev = extract_logits(ctx, ds, device, reverse_order=True, rank=rank, world_size=world_size, batch_size=args.batch_size)

    if rank == 0:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        torch.save({"fwd": fwd, "rev": rev, "model_path": args.model_path}, args.out)
        print(f"Saved precomputed anchor logits to {args.out}: fwd={tuple(fwd.shape)}, rev={tuple(rev.shape)}")

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
