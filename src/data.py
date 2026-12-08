"""Data loading, soft-label construction, and prompt templates for Jev-IQA."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

LEVEL_NAMES_FWD = ["Bad", "Poor", "Fair", "Good", "Excellent"]
LEVEL_NAMES_REV = ["Excellent", "Good", "Fair", "Poor", "Bad"]
LEVEL_WEIGHTS_FWD = [0.0, 1.0, 2.0, 3.0, 4.0]
LEVEL_WEIGHTS_REV = [4.0, 3.0, 2.0, 1.0, 0.0]

QWEN_LETTERS = ["A", "B", "C", "D", "E"]


def gaussian_soft_label(score_0_to_4: float, std: Optional[float] = None) -> np.ndarray:
    """Discretize a scalar score in [0, 4] onto 5 bins [0, 1, 2, 3, 4] via Gaussian CDF."""
    sigma = float(std) if (std is not None and std > 1e-3) else 0.5
    centers = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    # Integrate Gaussian over intervals (-inf, 0.5], [0.5, 1.5], [1.5, 2.5], [2.5, 3.5], [3.5, +inf)
    edges = [-math.inf, 0.5, 1.5, 2.5, 3.5, math.inf]
    probs = np.zeros(5, dtype=np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for k in range(5):
        lo = edges[k]
        hi = edges[k + 1]
        cdf_lo = 0.0 if math.isinf(lo) else 0.5 * (1.0 + math.erf((lo - score_0_to_4) / (sigma * math.sqrt(2.0))))
        cdf_hi = 1.0 if math.isinf(hi) else 0.5 * (1.0 + math.erf((hi - score_0_to_4) / (sigma * math.sqrt(2.0))))
        probs[k] = max(cdf_hi - cdf_lo, 0.0)
    total = probs.sum()
    if total <= 0:
        # Fallback: linear interpolation between adjacent bins
        s = min(max(score_0_to_4, 0.0), 4.0)
        lo_i = int(math.floor(s))
        hi_i = min(lo_i + 1, 4)
        w = s - lo_i
        probs = np.zeros(5, dtype=np.float64)
        probs[lo_i] += 1.0 - w
        probs[hi_i] += w
    else:
        probs /= total
    return probs.astype(np.float32)


def extract_soft_target(item: dict) -> np.ndarray:
    """Return 5-class soft distribution q in ascending order [Bad, Poor, Fair, Good, Excellent].

    IMPORTANT: Verified on Data-DeQA-Score metas that `level_probs` is stored in DESCENDING
    order [Excellent, Good, Fair, Poor, Bad] (corr=+0.99975 with [5,4,3,2,1]) and can sum
    to slightly above 1.0 (up to ~1.07). We reverse it to ascending order and normalize to sum=1.
    """
    if "level_probs" in item and item["level_probs"] is not None and len(item["level_probs"]) == 5:
        lp = np.asarray(item["level_probs"], dtype=np.float64)[::-1].copy()
        lp = np.clip(lp, 0.0, None)
        s = lp.sum()
        if s > 0:
            return (lp / s).astype(np.float32)
    # Fallback from gt_score_norm in [1, 5] -> [0, 4]
    if "gt_score_norm" in item:
        s04 = float(item["gt_score_norm"]) - 1.0
        std_norm = float(item["std_norm"]) if "std_norm" in item and item["std_norm"] is not None else 0.5
        return gaussian_soft_label(s04, std=std_norm)
    raise ValueError(f"Sample missing both level_probs and gt_score_norm: {item.keys()}")


def build_prompt(
    family: str,
    option_labels: Sequence[str],
    reverse_order: bool = False,
) -> Tuple[str, List[float]]:
    """Build the single-step zero-thinking prompt and corresponding option weights.

    Args:
        family: "qwen3_5" | "singvl_s1" | "qwen2_5_vl" | "qwen3_vl"
        option_labels: 5 single-token labels (e.g. ["A","B","C","D","E"] or SingVL native 2-letter labels)
        reverse_order: if True, order options Excellent -> Bad with weights [4, 3, 2, 1, 0].
    """
    assert len(option_labels) == 5, f"Expected 5 option labels, got {len(option_labels)}"
    level_names = LEVEL_NAMES_REV if reverse_order else LEVEL_NAMES_FWD
    weights = list(LEVEL_WEIGHTS_REV if reverse_order else LEVEL_WEIGHTS_FWD)
    options_block = "\n".join(f"{lab}: {desc}" for lab, desc in zip(option_labels, level_names))

    if family == "singvl_s1":
        # Exact official SingVL_S1 native `score` primitive format (see SingVL_S1_4B/inference/model.py)
        user_body = (
            "Solve the multiple-choice question and output ONLY the index token of the correct option.\n\n"
            "### Question:\n"
            "<|vision_start|><|image_pad|><|vision_end|>\n"
            "Rate the overall perceptual quality of this image.\n\n"
            "### Options:\n"
            f"{options_block}"
        )
        prompt = (
            "<|im_start|>user\n"
            f"{user_body}<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n\n</think>\n\n"
        )
    elif family in ("qwen3_5", "qwen3_vl"):
        # Plan Section 5.2 unified prompt (no-thinking mode)
        prompt = (
            "<|im_start|>user\n"
            "<|vision_start|><|image_pad|><|vision_end|>\n"
            "Rate the overall perceptual quality of this image. Output ONLY the option letter.\n\n"
            "Options:\n"
            f"{options_block}<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n\n</think>\n\n"
        )
    elif family == "qwen2_5_vl":
        # Qwen2.5-VL does not use <think> blocks
        prompt = (
            "<|im_start|>user\n"
            "<|vision_start|><|image_pad|><|vision_end|>\n"
            "Rate the overall perceptual quality of this image. Output ONLY the option letter.\n\n"
            "Options:\n"
            f"{options_block}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    else:
        raise ValueError(f"Unsupported model family: {family}")

    return prompt, weights


def resize_image_keep_aspect(
    image: Image.Image,
    factor: int,
    min_pixels: int,
    max_pixels: int,
) -> Image.Image:
    """Resize RGB image preserving aspect ratio, aligned to patch*merge factor."""
    if image.mode == "RGBA":
        rgb = Image.new("RGB", image.size, "white")
        rgb.paste(image, mask=image.getchannel("A"))
    else:
        rgb = image.convert("RGB")
    width, height = rgb.size
    w = max(factor, round(width / factor) * factor)
    h = max(factor, round(height / factor) * factor)
    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / (width * height))
        w = max(factor, math.floor(width * scale / factor) * factor)
        h = max(factor, math.floor(height * scale / factor) * factor)
    elif w * h < min_pixels:
        scale = math.sqrt(min_pixels / (width * height))
        w = max(factor, math.ceil(width * scale / factor) * factor)
        h = max(factor, math.ceil(height * scale / factor) * factor)
    if (w, h) == (width, height):
        return rgb
    return rgb.resize((w, h), Image.Resampling.BICUBIC)


@dataclass
class IQASample:
    index: int
    sample_id: str
    rel_image: str
    abs_image: str
    gt_score: float
    gt_score_norm: float
    std: Optional[float]
    std_norm: Optional[float]
    soft_target: np.ndarray  # ascending [Bad..Excellent], sum=1


class DeQADataset(Dataset):
    """Dataset wrapper for Data-DeQA-Score JSON metas."""

    def __init__(
        self,
        deqa_root: str,
        meta_rel_path: str,
        max_samples: Optional[int] = None,
    ) -> None:
        self.deqa_root = deqa_root
        self.meta_path = (
            meta_rel_path
            if os.path.isabs(meta_rel_path)
            else os.path.join(deqa_root, meta_rel_path)
        )
        with open(self.meta_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, list):
            raise ValueError(f"Expected list JSON at {self.meta_path}")
        if max_samples is not None:
            raw = raw[:max_samples]

        self.samples: List[IQASample] = []
        for idx, item in enumerate(raw):
            rel_img = item["image"]
            abs_img = os.path.join(deqa_root, rel_img)
            gt_score = float(item["gt_score"])
            gt_score_norm = float(item.get("gt_score_norm", gt_score))
            std = float(item["std"]) if item.get("std") is not None else None
            std_norm = float(item["std_norm"]) if item.get("std_norm") is not None else None
            soft_target = extract_soft_target(item)
            self.samples.append(
                IQASample(
                    index=idx,
                    sample_id=str(item.get("id", rel_img)),
                    rel_image=rel_img,
                    abs_image=abs_img,
                    gt_score=gt_score,
                    gt_score_norm=gt_score_norm,
                    std=std,
                    std_norm=std_norm,
                    soft_target=soft_target,
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        with Image.open(s.abs_image) as img:
            img_copy = img.convert("RGB")
        return {
            "index": s.index,
            "id": s.sample_id,
            "image_path": s.rel_image,
            "image": img_copy,
            "gt_score": s.gt_score,
            "gt_score_norm": s.gt_score_norm,
            "std": s.std,
            "std_norm": s.std_norm,
            "soft_target": s.soft_target,
        }
