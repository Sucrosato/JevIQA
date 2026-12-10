#!/usr/bin/env python3
"""Automated verification tests for Direction 2 code changes:
1. Native zero-interpolation pixel check on KONIQ / KADID10K / AGIQA3K.
2. Save & reload bit-level consistency test with force_prefix_bidir + unfreeze_projector + vision_lora_r=8.
3. Verify both language and visual param groups receive finite non-zero gradients and check VRAM.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

import numpy as np
import torch
from peft import LoraConfig, get_peft_model

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import DeQADataset, resize_image_keep_aspect
from src.model import (
    JevIQATrainWrapper,
    apply_singvl_prefix_bidir,
    forward_last_token_logits,
    get_inner_vlm,
    load_jev_vlm,
)
from src.train_lora import (
    find_language_linear_modules,
    find_visual_linear_modules,
    save_checkpoint_bundle,
)

DEQA_ROOT = "/data/langqingqian/scrst/data/Data-DeQA-Score"
MODEL_PATH = "/data/langqingqian/scrst/data/models/Qwen3.5-4B"


def test_zero_interp():
    print("=== [Test 1] Native Zero-Interpolation Resolution Check ===")
    for name, rel, expected in [
        ("KONIQ", "KONIQ/metas/test_koniq_2k.json", (1024, 768)),
        ("KADID10K", "KADID10K/metas/test_kadid_2k.json", (512, 384)),
        ("AGIQA3K", "AGIQA3K/metas/test_agiqa_3k.json", (512, 512)),
    ]:
        ds = DeQADataset(DEQA_ROOT, rel, max_samples=50)
        for i in range(len(ds)):
            img = ds[i]["image"]
            out = resize_image_keep_aspect(img, factor=32, min_pixels=65536, max_pixels=1048576)
            assert out.size == expected, f"{name}[{i}] got {out.size}, expected {expected}"
        print(f"  PASS {name}: 50/50 exact native size {expected}")


def test_save_reload_and_grads():
    print("=== [Test 2] prefix_bidir + Merger + ViT-LoRA Grad & Save/Reload Consistency ===")
    device = torch.device("cuda:0")
    ds = DeQADataset(DEQA_ROOT, "KONIQ/metas/train_koniq_7k.json", max_samples=4)

    ctx = load_jev_vlm(
        model_path=MODEL_PATH,
        device=None,
        min_pixels=65536,
        max_pixels=1048576,
        force_prefix_bidir=True,
    )
    assert ctx.prefix_bidir is True
    vlm = ctx.model
    for p in vlm.parameters():
        p.requires_grad = False

    lang_mods = find_language_linear_modules(
        vlm,
        {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"},
    )
    vis_mods = find_visual_linear_modules(vlm, {"qkv", "proj", "linear_fc1", "linear_fc2"})
    assert len(lang_mods) == 200, f"Expected 200 lang mods, got {len(lang_mods)}"
    assert len(vis_mods) == 96, f"Expected 96 vis mods, got {len(vis_mods)}"

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,  # 0.0 for deterministic train-eval check
        bias="none",
        target_modules=lang_mods + vis_mods,
        rank_pattern={m: 8 for m in vis_mods},
        alpha_pattern={m: 16 for m in vis_mods},
    )
    vlm = get_peft_model(vlm, lora_cfg)
    for name, p in vlm.named_parameters():
        if "visual.merger" in name and "lora_" not in name:
            p.requires_grad = True
    apply_singvl_prefix_bidir(vlm)

    inner = get_inner_vlm(vlm)
    inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(inner, "enable_input_require_grads"):
        inner.enable_input_require_grads()

    ctx.model = vlm
    wrapper = JevIQATrainWrapper(vlm, ctx.option_ids, lambda_vocab=0.05).to(device)

    lang_params = [p for n, p in wrapper.named_parameters() if p.requires_grad and "visual" not in n]
    vis_lora_params = [p for n, p in wrapper.named_parameters() if p.requires_grad and "visual" in n and "lora_" in n]
    vis_merger_params = [p for n, p in wrapper.named_parameters() if p.requires_grad and "visual" in n and "lora_" not in n]
    print(
        f"  Param counts: lang={sum(p.numel() for p in lang_params):,}, "
        f"vis_lora={sum(p.numel() for p in vis_lora_params):,}, "
        f"vis_merger={sum(p.numel() for p in vis_merger_params):,}"
    )

    opt = torch.optim.AdamW(
        [
            {"params": lang_params, "lr": 1e-4},
            {"params": vis_lora_params + vis_merger_params, "lr": 2e-5},
        ]
    )
    torch.cuda.reset_peak_memory_stats(device)
    wrapper.train()
    for step in range(2):
        items = [ds[2 * step], ds[2 * step + 1]]
        batch_cpu, seq_lens, _ = ctx.encode_batch([it["image"] for it in items])
        batch_dev = {k: v.to(device) for k, v in batch_cpu.items()}
        tgt = torch.tensor(np.stack([it["soft_target"] for it in items]), dtype=torch.float32, device=device)
        opt.zero_grad(set_to_none=True)
        out = wrapper(batch_dev, seq_lens, tgt)
        out["loss"].backward()
        lang_gn = sum(p.grad.float().norm().item() ** 2 for p in lang_params if p.grad is not None) ** 0.5
        vl_gn = sum(p.grad.float().norm().item() ** 2 for p in vis_lora_params if p.grad is not None) ** 0.5
        vm_gn = sum(p.grad.float().norm().item() ** 2 for p in vis_merger_params if p.grad is not None) ** 0.5
        print(f"  Step {step+1}: loss={out['loss'].item():.4f} | gnorm(lang={lang_gn:.3f}, vis_lora={vl_gn:.3f}, merger={vm_gn:.3f})")
        assert lang_gn > 0 and vl_gn > 0 and vm_gn > 0, "Zero gradient detected in one of the trainable groups!"
        opt.step()

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"  Full-load (1024x768 bs=2 + ViT-LoRA + Merger) Peak VRAM = {peak_gb:.2f} GB")

    # Evaluate single image before saving
    wrapper.eval()
    test_item = ds[0]
    b_cpu, s_lens, _ = ctx.encode_batch([test_item["image"]])
    b_dev = {k: v.to(device) for k, v in b_cpu.items()}
    opt_ids_t = torch.tensor(ctx.option_ids, dtype=torch.long, device=device)
    with torch.inference_mode():
        logits_before = forward_last_token_logits(ctx.model, b_dev, s_lens).index_select(-1, opt_ids_t).float().cpu()

    tmp_dir = tempfile.mkdtemp(prefix="d2_verify_", dir="/data/langqingqian/scrst/.cache/tmp")
    try:
        extra_keys = save_checkpoint_bundle(ctx.model, tmp_dir, {"test": True})
        print(f"  Saved bundle with {len(extra_keys)} extra_trainable keys: {extra_keys}")
        assert len(extra_keys) == 6, f"Expected 6 visual.merger keys, got {len(extra_keys)}"

        # Free memory before reload
        del wrapper, vlm, ctx, opt
        torch.cuda.empty_cache()

        # 1) Unmerged reload must be bit-exact (0.0 diff)
        ctx_unmerged = load_jev_vlm(
            model_path=MODEL_PATH,
            device=str(device),
            min_pixels=65536,
            max_pixels=1048576,
            lora_adapter_path=tmp_dir,
            merge_lora=False,
            force_prefix_bidir=True,
        )
        assert len(ctx_unmerged.extra_trainable_keys) == 6
        ctx_unmerged.model.eval()
        with torch.inference_mode():
            logits_unmerged = forward_last_token_logits(ctx_unmerged.model, b_dev, s_lens).index_select(-1, opt_ids_t).float().cpu()
        unmerged_diff = (logits_before - logits_unmerged).abs().max().item()
        print(f"  Logits before  : {logits_before.tolist()}")
        print(f"  Logits unmerged: {logits_unmerged.tolist()} (max_diff={unmerged_diff:.6f})")
        assert unmerged_diff == 0.0, f"Unmerged reload not bit-exact: {unmerged_diff}"
        del ctx_unmerged
        torch.cuda.empty_cache()

        # 2) Merged reload (BF16 weight merge across 296 layers: ~1-3 ULPs at logit ~20)
        ctx2 = load_jev_vlm(
            model_path=MODEL_PATH,
            device=str(device),
            min_pixels=65536,
            max_pixels=1048576,
            lora_adapter_path=tmp_dir,
            merge_lora=True,
            force_prefix_bidir=True,
        )
        assert len(ctx2.extra_trainable_keys) == 6
        ctx2.model.eval()
        with torch.inference_mode():
            logits_after = forward_last_token_logits(ctx2.model, b_dev, s_lens).index_select(-1, opt_ids_t).float().cpu()

        max_diff = (logits_before - logits_after).abs().max().item()
        prob_diff = (torch.softmax(logits_before, -1) - torch.softmax(logits_after, -1)).abs().max().item()
        print(f"  Logits merged  : {logits_after.tolist()} (max_diff={max_diff:.6f}, prob_diff={prob_diff:.6f})")
        assert max_diff <= 0.5 and prob_diff < 0.05, f"Merged reload mismatch too large: {max_diff}, {prob_diff}"
        print("  PASS Save/Reload consistency verified!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    test_zero_interp()
    test_save_reload_and_grads()
    print("\n=== ALL D2 VERIFICATION TESTS PASSED ===")
