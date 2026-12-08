#!/usr/bin/env python3
"""Step 3 Smoke Test: verify Qwen3.5-4B & SingVL_S1_4B BF16 readout, latency, VRAM, and batch=2 invariance."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import forward_last_token_logits, load_jev_vlm


def smoke_test_model(name: str, model_path: str, img_paths: list[str], device: str = "cuda:0") -> dict:
    print(f"\n==================== SMOKE TEST: {name} ====================")
    dev = torch.device(device)
    torch.cuda.set_device(dev)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    ctx = load_jev_vlm(model_path, device=device)
    load_sec = time.perf_counter() - t0
    ctx.model.eval()

    print(f"family={ctx.family} | load_sec={load_sec:.2f}s | image_factor={ctx.image_factor}")
    print(f"option_labels={ctx.option_labels} | option_ids={ctx.option_ids}")
    if name == "Qwen3.5-4B":
        layer_linears = sorted({
            n.split("layers.")[1]
            for n, m in ctx.model.named_modules()
            if isinstance(m, torch.nn.Linear) and ("language_model.layers.0." in n or "language_model.layers.3." in n)
        })
        print("Sample language layer Linear modules (L0 & L3):", layer_linears)

    imgs = [Image.open(p).convert("RGB") for p in img_paths]

    # 1. Single-image warmup + timed forward pass (5 runs)
    batch1, lens1, weights = ctx.encode_batch([imgs[0]], reverse_order=False)
    batch1_dev = {k: v.to(device) for k, v in batch1.items()}
    with torch.inference_mode():
        out1 = forward_last_token_logits(ctx.model, batch1_dev, lens1)
        cand1 = out1[0, ctx.option_ids].float()
    assert torch.isfinite(cand1).all().item(), f"Non-finite logits for {name}: {cand1}"

    torch.cuda.synchronize(device)
    times = []
    with torch.inference_mode():
        for _ in range(5):
            t_s = time.perf_counter()
            out_t = forward_last_token_logits(ctx.model, batch1_dev, lens1)
            torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t_s) * 1000.0)
    avg_ms = sum(times) / len(times)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    probs1 = torch.softmax(cand1, dim=-1)
    w_t = torch.tensor(weights, dtype=torch.float32, device=probs1.device)
    score1 = (probs1 * w_t).sum().item()
    print(f"Single-image [img0]: seq_len={int(lens1[0])} | logits={[round(x, 3) for x in cand1.tolist()]} | probs={[round(x, 4) for x in probs1.tolist()]} | score={score1:.4f}")
    print(f"Latency (5-run avg): {avg_ms:.1f} ms/img | Peak VRAM: {peak_gb:.2f} GB")

    # 2. Verify batch=2 with two DIFFERENT aspect ratios (forces right-padding!) matches batch=1
    batch_a, lens_a, _ = ctx.encode_batch([imgs[1]], reverse_order=False)
    batch_a_dev = {k: v.to(device) for k, v in batch_a.items()}
    with torch.inference_mode():
        cand_a = forward_last_token_logits(ctx.model, batch_a_dev, lens_a)[0, ctx.option_ids].float()

    batch2, lens2, _ = ctx.encode_batch([imgs[0], imgs[1]], reverse_order=False)
    batch2_dev = {k: v.to(device) for k, v in batch2.items()}
    with torch.inference_mode():
        out2 = forward_last_token_logits(ctx.model, batch2_dev, lens2)
        cand2_0 = out2[0, ctx.option_ids].float()
        cand2_1 = out2[1, ctx.option_ids].float()

    diff0 = (cand1 - cand2_0).abs().max().item()
    diff1 = (cand_a - cand2_1).abs().max().item()
    print(f"Batch=2 invariance (lens={lens2.tolist()}): max_abs_diff[0]={diff0:.5f}, max_abs_diff[1]={diff1:.5f}")
    assert torch.isfinite(out2).all().item(), "Non-finite logits in batch=2"

    # 3. Also verify SingVL_S1 official inference/model.py matches our wrapper on img0!
    official_diff = None
    if ctx.family == "singvl_s1":
        inf_dir = os.path.join(model_path, "inference")
        sys.path.insert(0, inf_dir)
        from model import SingVLS1  # type: ignore

        del ctx.model
        torch.cuda.empty_cache()
        official = SingVLS1(model_path, device=device, image_max_pixels=602112)
        # Note: adjust min_pixels if needed to compare exact same image preprocessing
        official.min_pixels = 200704
        resp, details = official.predict(
            state={},
            questions={
                "quality": {
                    "type": "score",
                    "instructions": "Rate the overall perceptual quality of this image.",
                    "criteria": ["Bad", "Poor", "Fair", "Good", "Excellent"],
                }
            },
            images=[imgs[0]],
        )
        off_logits = torch.tensor(details["quality"]["candidate_logits"], dtype=torch.float32)
        official_diff = (cand1.cpu() - off_logits).abs().max().item()
        print(f"Official SingVLS1 match: official_score={resp['answers']['quality']['score']:.4f} vs ours={score1:.4f} | max_logit_diff={official_diff:.6f}")
        del official
        torch.cuda.empty_cache()
    else:
        del ctx.model
        torch.cuda.empty_cache()

    return {
        "name": name,
        "family": ctx.family,
        "load_sec": round(load_sec, 2),
        "option_labels": ctx.option_labels,
        "option_ids": ctx.option_ids,
        "img0_score": round(score1, 4),
        "latency_ms": round(avg_ms, 2),
        "peak_vram_gb": round(peak_gb, 2),
        "batch2_max_diff": round(max(diff0, diff1), 5),
        "official_max_diff": round(official_diff, 6) if official_diff is not None else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    deqa = "/data/langqingqian/scrst/data/Data-DeQA-Score"
    with open(f"{deqa}/KONIQ/metas/test_koniq_2k.json") as f:
        koniq0 = os.path.join(deqa, json.load(f)[0]["image"])
    with open(f"{deqa}/AGIQA3K/metas/test_agiqa_3k.json") as f:
        agiqa0 = os.path.join(deqa, json.load(f)[0]["image"])

    results = []
    for name, path in [
        ("Qwen3.5-4B", "/data/langqingqian/scrst/data/models/Qwen3.5-4B"),
        ("SingVL_S1_4B", "/data/langqingqian/scrst/data/models/SingVL_S1_4B"),
    ]:
        results.append(smoke_test_model(name, path, [koniq0, agiqa0], device=args.device))

    print("\n=== SMOKE TEST SUMMARY ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
