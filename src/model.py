"""Unified single-step readout wrapper for Qwen3.5, SingVL_S1, Qwen3-VL, and Qwen2.5-VL."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from .data import QWEN_LETTERS, build_prompt, resize_image_keep_aspect


def detect_model_family(model_path: str) -> str:
    """Detect model family from local config.json."""
    cfg_path = os.path.join(model_path, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("jev_prefix_attention_mode") == "prefix_bidir":
        return "singvl_s1"
    mtype = cfg.get("model_type", "")
    if mtype == "qwen3_5":
        return "qwen3_5"
    if mtype == "qwen2_5_vl":
        return "qwen2_5_vl"
    if mtype == "qwen3_vl":
        return "qwen3_vl"
    raise ValueError(f"Unrecognized model_type={mtype!r} in {cfg_path}")


def _singvl_bidirectional_pre_hook(_module, args, kwargs):
    """Apply SingVL_S1's prefix-bidirectional full attention + causal GDN mask contract.

    Works for both unpadded B=1 and right-padded B>=2 batches (vision or text).
    """
    if kwargs.get("use_cache") or kwargs.get("past_key_values") is not None:
        kwargs["use_cache"] = False
        kwargs["past_key_values"] = None
    attention = kwargs.get("attention_mask", None)
    if isinstance(attention, dict):
        return args, kwargs
    if attention is None:
        kwargs["attention_mask"] = {"full_attention": None, "linear_attention": None}
        return args, kwargs
    if attention.ndim == 2:
        valid = attention.bool()
        if valid.all().item():
            key_mask = None
        else:
            # Right padding: pad keys are invisible to all queries in the same row;
            # causal GDN ignores right padding for all positions <= seq_len - 1.
            key_mask = valid[:, None, None, :]
        kwargs["attention_mask"] = {"full_attention": key_mask, "linear_attention": None}
        return args, kwargs
    raise ValueError(f"Unexpected attention_mask shape for SingVL_S1: {tuple(attention.shape)}")


def get_inner_vlm(model: nn.Module) -> nn.Module:
    """Unwrap DDP / PeftModel to obtain the underlying HF VLM with `.model` and `.lm_head`."""
    cur = model
    while hasattr(cur, "module"):
        cur = cur.module
    if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        cur = cur.base_model.model
    return cur


def get_language_model(vlm: nn.Module) -> nn.Module:
    """Return the language backbone module across Qwen3.5 / Qwen2.5-VL / Qwen3-VL."""
    inner = get_inner_vlm(vlm)
    if hasattr(inner, "model") and hasattr(inner.model, "language_model"):
        return inner.model.language_model
    if hasattr(inner, "model"):
        return inner.model
    raise AttributeError(f"Cannot locate language model on {type(inner)}")


def apply_singvl_prefix_bidir(vlm: nn.Module) -> None:
    """Configure SingVL_S1's noncausal full-attention layers and forward pre-hook."""
    inner = get_inner_vlm(vlm)
    lang = get_language_model(inner)
    for layer in lang.layers:
        if hasattr(layer, "self_attn"):
            layer.self_attn.is_causal = False
    if not getattr(lang, "_jev_bidir_hook_registered", False):
        lang.register_forward_pre_hook(_singvl_bidirectional_pre_hook, with_kwargs=True)
        lang._jev_bidir_hook_registered = True
    inner.config.use_cache = False
    if hasattr(lang, "config"):
        lang.config.use_cache = False


def resolve_option_tokens(
    family: str,
    config,
    tokenizer,
    prompt_style: Optional[str] = None,
) -> Tuple[List[str], List[int]]:
    """Resolve the 5 single-token option labels and their vocabulary token IDs."""
    style = prompt_style or family
    if style == "singvl_s1":
        readout = getattr(config, "jev_soft_choice", None)
        if readout and "token_ids" in readout:
            choice_ids = [int(x) for x in readout["token_ids"][:5]]
            labels = [tokenizer.decode([idx], clean_up_tokenization_spaces=False) for idx in choice_ids]
        else:
            # Allow Qwen3.5 (same tokenizer) to test SingVL_S1 AA-AE prompt style cleanly
            labels = ["AA", "AB", "AC", "AD", "AE"]
            choice_ids = []
            for lab in labels:
                enc = tokenizer.encode(lab, add_special_tokens=False)
                if len(enc) != 1:
                    raise ValueError(f"SingVL_S1 label {lab!r} did not encode to a single token: {enc}")
                choice_ids.append(int(enc[0]))
        for lab, idx in zip(labels, choice_ids):
            enc = tokenizer.encode(lab, add_special_tokens=False)
            if enc != [idx] or not re.fullmatch(r"[A-Z]{2}", lab):
                raise ValueError(f"SingVL_S1 choice token mismatch: label={lab!r}, id={idx}, enc={enc}")
        return labels, choice_ids

    labels = list(QWEN_LETTERS)
    ids: List[int] = []
    for lab in labels:
        enc = tokenizer.encode(lab, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"Option label {lab!r} did not encode to a single token: {enc}")
        ids.append(int(enc[0]))
    return labels, ids


def _canonical_inner_param_name(name: str) -> str:
    """Strip DDP / PEFT wrapper prefixes so keys match get_inner_vlm(vlm).state_dict()."""
    cur = name
    for prefix in ("vlm.", "module.", "base_model.model."):
        while cur.startswith(prefix):
            cur = cur[len(prefix) :]
    return cur


def save_extra_trainable(vlm: nn.Module, save_dir: str) -> List[str]:
    """Save non-LoRA trainable weights (e.g., unfrozen visual.merger) to extra_trainable.pt."""
    extra_sd: Dict[str, torch.Tensor] = {}
    for name, param in vlm.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_" in name:
            continue
        canon = _canonical_inner_param_name(name)
        extra_sd[canon] = param.detach().cpu()

    extra_path = os.path.join(save_dir, "extra_trainable.pt")
    if extra_sd:
        os.makedirs(save_dir, exist_ok=True)
        torch.save(extra_sd, extra_path)
    elif os.path.exists(extra_path):
        os.remove(extra_path)
    return sorted(extra_sd.keys())


def load_extra_trainable(vlm: nn.Module, adapter_dir: str, alpha: float = 1.0) -> List[str]:
    """Load extra_trainable.pt (if present) into the underlying VLM with optional WiSE-FT alpha blending."""
    extra_path = os.path.join(adapter_dir, "extra_trainable.pt")
    if not os.path.exists(extra_path):
        return []
    inner = get_inner_vlm(vlm)
    extra_sd = torch.load(extra_path, map_location="cpu", weights_only=True)
    if not isinstance(extra_sd, dict) or not extra_sd:
        return []

    target_sd = inner.state_dict()
    missing = [k for k in extra_sd if k not in target_sd]
    if missing:
        raise KeyError(f"extra_trainable.pt contains keys absent in model: {missing[:5]}")
    blended_sd: Dict[str, torch.Tensor] = {}
    for k, v in extra_sd.items():
        if tuple(v.shape) != tuple(target_sd[k].shape):
            raise ValueError(f"Shape mismatch for {k}: {tuple(v.shape)} vs {tuple(target_sd[k].shape)}")
        if alpha != 1.0:
            base_t = target_sd[k].detach().cpu().float()
            blended_sd[k] = ((1.0 - alpha) * base_t + alpha * v.float()).to(target_sd[k].dtype)
        else:
            blended_sd[k] = v

    incompat = inner.load_state_dict(blended_sd, strict=False)
    if incompat.unexpected_keys:
        raise RuntimeError(f"Unexpected keys loading extra_trainable.pt: {incompat.unexpected_keys[:5]}")
    return sorted(extra_sd.keys())


@dataclass
class JevVLMContext:
    family: str
    model_path: str
    model: nn.Module
    processor: object
    tokenizer: object
    option_labels: List[str]
    option_ids: List[int]
    image_token_id: int
    merge_size: int
    image_factor: int
    min_pixels: int
    max_pixels: int
    prompt_style: str = ""
    prefix_bidir: bool = False
    extra_trainable_keys: Tuple[str, ...] = ()

    def encode_batch(
        self,
        images: Sequence[Image.Image],
        reverse_order: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, List[float]]:
        """Prepare right-padded multimodal batch for single-step readout.

        Returns:
            (model_inputs_dict, seq_lens_tensor, option_weights)
        """
        prompt, weights = build_prompt(
            family=self.prompt_style or self.family,
            option_labels=self.option_labels,
            reverse_order=reverse_order,
        )
        base_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if base_ids.count(self.image_token_id) != 1:
            raise ValueError(
                f"Expected exactly 1 image_token_id ({self.image_token_id}) in prompt, got {base_ids.count(self.image_token_id)}"
            )

        resized = [
            resize_image_keep_aspect(img, self.image_factor, self.min_pixels, self.max_pixels)
            for img in images
        ]
        img_feats = dict(
            self.processor.image_processor(images=resized, return_tensors="pt", do_resize=False)
        )
        grid_thw = img_feats["image_grid_thw"]  # shape (B, 3)

        expanded_seqs: List[List[int]] = []
        for i in range(len(images)):
            n_img_tokens = int(grid_thw[i].prod().item()) // (self.merge_size ** 2)
            seq: List[int] = []
            for tok in base_ids:
                if tok == self.image_token_id:
                    seq.extend([self.image_token_id] * n_img_tokens)
                else:
                    seq.append(tok)
            expanded_seqs.append(seq)

        seq_lens = [len(s) for s in expanded_seqs]
        max_len = max(seq_lens)
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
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
        if self.family in ("qwen3_5", "singvl_s1"):
            batch["mm_token_type_ids"] = (input_ids == self.image_token_id).to(torch.int32)

        return batch, torch.tensor(seq_lens, dtype=torch.long), weights


def load_jev_vlm(
    model_path: str,
    device: Optional[str] = None,
    min_pixels: int = 200704,
    max_pixels: int = 602112,
    lora_adapter_path: Optional[str] = None,
    merge_lora: bool = False,
    force_prefix_bidir: bool = False,
    prompt_style: Optional[str] = None,
    weight_alpha: float = 1.0,
) -> JevVLMContext:
    """Load VLM + processor in BF16 with SDPA and family-specific contracts."""
    family = detect_model_family(model_path)
    effective_prompt_style = prompt_style or family
    use_bidir = (family == "singvl_s1") or bool(force_prefix_bidir)

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    tokenizer = processor.tokenizer

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    model.config.use_cache = False

    if use_bidir:
        apply_singvl_prefix_bidir(model)

    loaded_extra: List[str] = []
    if lora_adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, lora_adapter_path, is_trainable=False)
        if weight_alpha != 1.0:
            with torch.no_grad():
                for pname, param in model.named_parameters():
                    if "lora_B" in pname:
                        param.mul_(weight_alpha)
        if merge_lora:
            model = model.merge_and_unload()
        loaded_extra = load_extra_trainable(model, lora_adapter_path, alpha=weight_alpha)
        if use_bidir:
            apply_singvl_prefix_bidir(model)

    if device is not None:
        model = model.to(torch.device(device))

    inner = get_inner_vlm(model)
    option_labels, option_ids = resolve_option_tokens(
        family, inner.config, tokenizer, prompt_style=effective_prompt_style
    )

    image_processor = processor.image_processor
    merge_size = int(getattr(image_processor, "merge_size", 2))
    patch_size = int(getattr(image_processor, "patch_size", 16 if family in ("qwen3_5", "singvl_s1", "qwen3_vl") else 14))
    image_factor = patch_size * merge_size
    image_token_id = int(inner.config.image_token_id)

    return JevVLMContext(
        family=family,
        model_path=model_path,
        model=model,
        processor=processor,
        tokenizer=tokenizer,
        option_labels=option_labels,
        option_ids=option_ids,
        image_token_id=image_token_id,
        merge_size=merge_size,
        image_factor=image_factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        prompt_style=effective_prompt_style,
        prefix_bidir=use_bidir,
        extra_trainable_keys=tuple(loaded_extra),
    )


def forward_last_token_logits(
    vlm: nn.Module,
    model_inputs: Dict[str, torch.Tensor],
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    """Compute full-vocabulary logits strictly at each sample's last valid input position.

    Avoids materializing (B, L, V) logits across the entire sequence length.
    """
    inner = get_inner_vlm(vlm)
    if hasattr(inner.model, "rope_deltas"):
        inner.model.rope_deltas = None

    outputs = inner.model(
        **model_inputs,
        use_cache=False,
        return_dict=True,
    )
    hidden = outputs.last_hidden_state  # (B, L, H)
    batch_idx = torch.arange(hidden.size(0), device=hidden.device)
    last_pos = seq_lens.to(hidden.device) - 1
    last_hidden = hidden[batch_idx, last_pos, :]  # (B, H)
    full_logits = inner.lm_head(last_hidden)  # (B, V)
    return full_logits


class JevIQATrainWrapper(nn.Module):
    """DDP-safe nn.Module wrapper for single-step KL + vocab CE + Anchor-KL + EMD + Thurstone Fidelity + PLCC."""

    def __init__(
        self,
        vlm: nn.Module,
        option_ids: Sequence[int],
        lambda_vocab: float = 0.05,
        lambda_anchor_kl: float = 0.0,
        lambda_emd: float = 0.0,
        lambda_fid: float = 0.0,
        lambda_plcc: float = 0.0,
    ) -> None:
        super().__init__()
        self.vlm = vlm
        self.register_buffer("option_ids", torch.tensor(list(option_ids), dtype=torch.long), persistent=False)
        self.lambda_vocab = float(lambda_vocab)
        self.lambda_anchor_kl = float(lambda_anchor_kl)
        self.lambda_emd = float(lambda_emd)
        self.lambda_fid = float(lambda_fid)
        self.lambda_plcc = float(lambda_plcc)

    def forward(
        self,
        model_inputs: Dict[str, torch.Tensor],
        seq_lens: torch.Tensor,
        soft_targets: torch.Tensor,
        anchor_probs: Optional[torch.Tensor] = None,
        option_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        full_logits = forward_last_token_logits(self.vlm, model_inputs, seq_lens).float()
        cand_logits = full_logits.index_select(dim=-1, index=self.option_ids)  # (B, 5)
        log_probs_5 = F.log_softmax(cand_logits, dim=-1)
        probs_5 = torch.softmax(cand_logits, dim=-1)
        targets = soft_targets.to(device=cand_logits.device, dtype=torch.float32)
        # 1. Soft-label KL(q || p)
        loss_kl = F.kl_div(log_probs_5, targets, reduction="batchmean")

        # 2. Optional full-vocab CE anchor
        if self.lambda_vocab > 0.0:
            y_idx = targets.argmax(dim=-1)  # (B,) in 0..4
            y_vocab = self.option_ids[y_idx]  # (B,)
            loss_vocab = F.cross_entropy(full_logits, y_vocab)
        else:
            loss_vocab = torch.zeros_like(loss_kl)

        # 3. Optional Anchor-KL against frozen pretrained base
        if self.lambda_anchor_kl > 0.0 and anchor_probs is not None:
            anc = anchor_probs.to(device=cand_logits.device, dtype=torch.float32)
            loss_anchor = F.kl_div(log_probs_5, anc, reduction="batchmean")
        else:
            loss_anchor = torch.zeros_like(loss_kl)

        # 4. Optional Squared EMD (Wasserstein-2 over CDFs; invariant to option order flip)
        if self.lambda_emd > 0.0:
            cdf_p = torch.cumsum(probs_5, dim=-1)[..., :-1]
            cdf_q = torch.cumsum(targets, dim=-1)[..., :-1]
            loss_emd = (cdf_p - cdf_q).pow(2).sum(dim=-1).mean()
        else:
            loss_emd = torch.zeros_like(loss_kl)

        # 5. Optional Variance-Aware Thurstone Fidelity Loss + Batch PLCC Loss
        loss_fid = torch.zeros_like(loss_kl)
        loss_plcc = torch.zeros_like(loss_kl)
        if self.lambda_fid > 0.0 or self.lambda_plcc > 0.0:
            if option_weights is None:
                w = torch.arange(5, device=cand_logits.device, dtype=torch.float32)
            else:
                w = option_weights.to(device=cand_logits.device, dtype=torch.float32)
            pred_s = (probs_5 * w[None, :]).sum(dim=-1)
            pred_v = (probs_5 * (w[None, :] - pred_s[:, None]).pow(2)).sum(dim=-1)
            gt_s = (targets * w[None, :]).sum(dim=-1)
            gt_v = (targets * (w[None, :] - gt_s[:, None]).pow(2)).sum(dim=-1)

            # Differentiable cross-rank gather for richer pairwise & PLCC statistics
            if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
                import torch.distributed.nn.functional as dist_fn
                all_ps = torch.cat(dist_fn.all_gather(pred_s), dim=0)
                all_pv = torch.cat(dist_fn.all_gather(pred_v), dim=0)
                all_gs = torch.cat(dist_fn.all_gather(gt_s), dim=0)
                all_gv = torch.cat(dist_fn.all_gather(gt_v), dim=0)
            else:
                all_ps, all_pv, all_gs, all_gv = pred_s, pred_v, gt_s, gt_v

            g = all_ps.size(0)
            if self.lambda_fid > 0.0 and g >= 2:
                inv_sqrt2 = 0.7071067811865475
                dp = all_ps[:, None] - all_ps[None, :]
                vp = torch.sqrt((all_pv[:, None] + all_pv[None, :]).clamp_min(1e-4))
                p_ij = (0.5 * (1.0 + torch.erf((dp / vp) * inv_sqrt2))).clamp(1e-6, 1.0 - 1e-6)

                dg = all_gs[:, None] - all_gs[None, :]
                vg = torch.sqrt((all_gv[:, None] + all_gv[None, :]).clamp_min(1e-4))
                q_ij = (0.5 * (1.0 + torch.erf((dg / vg) * inv_sqrt2))).clamp(1e-6, 1.0 - 1e-6)

                fid_mat = 1.0 - (torch.sqrt(p_ij * q_ij + 1e-8) + torch.sqrt((1.0 - p_ij) * (1.0 - q_ij) + 1e-8))
                eye_mask = ~torch.eye(g, dtype=torch.bool, device=cand_logits.device)
                loss_fid = fid_mat[eye_mask].mean()

            if self.lambda_plcc > 0.0 and g >= 4:
                ps_c = all_ps - all_ps.mean()
                gs_c = all_gs - all_gs.mean()
                denom = torch.sqrt((ps_c.pow(2).sum() + 1e-6) * (gs_c.pow(2).sum() + 1e-6))
                plcc = (ps_c * gs_c).sum() / denom
                loss_plcc = 0.5 * (1.0 - plcc.clamp(-1.0, 1.0))

        loss = (
            loss_kl
            + self.lambda_vocab * loss_vocab
            + self.lambda_anchor_kl * loss_anchor
            + self.lambda_emd * loss_emd
            + self.lambda_fid * loss_fid
            + self.lambda_plcc * loss_plcc
        )
        return {
            "loss": loss,
            "loss_kl": loss_kl.detach(),
            "loss_vocab": loss_vocab.detach(),
            "loss_anchor": loss_anchor.detach(),
            "loss_emd": loss_emd.detach(),
            "loss_fid": loss_fid.detach(),
            "loss_plcc": loss_plcc.detach(),
            "cand_logits": cand_logits.detach(),
        }
