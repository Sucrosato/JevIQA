"""Unified IQA, calibration, uncertainty, and order-bias metrics."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import curve_fit, minimize_scalar
from scipy.special import log_softmax, softmax
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score


def _logistic_4p(x: np.ndarray, b1: float, b2: float, b3: float, b4: float) -> np.ndarray:
    """Standard 4-parameter logistic mapping used in VQEG / IQA benchmarks."""
    z = np.clip(b2 * (x - b3), -50.0, 50.0)
    return (b1 - b4) / (1.0 + np.exp(z)) + b4


def fit_4p_logistic(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Fit 4-parameter logistic mapping from pred -> gt with robust fallback."""
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if np.std(pred) < 1e-12 or np.std(gt) < 1e-12:
        return np.full_like(gt, np.mean(gt))

    # Standardize pred for numerical stability during curve_fit
    p_mean, p_std = np.mean(pred), np.std(pred)
    x = (pred - p_mean) / (p_std + 1e-12)
    y_min, y_max = float(np.min(gt)), float(np.max(gt))

    # Try multiple initializations (positive and negative slope)
    best_pred = None
    best_mse = math.inf
    for slope in (-1.0, 1.0, -2.0, 2.0):
        p0 = [y_max, slope, 0.0, y_min]
        try:
            popt, _ = curve_fit(_logistic_4p, x, gt, p0=p0, maxfev=10000)
            mapped = _logistic_4p(x, *popt)
            mse = float(np.mean((mapped - gt) ** 2))
            if np.all(np.isfinite(mapped)) and mse < best_mse:
                best_mse = mse
                best_pred = mapped
        except Exception:
            continue

    if best_pred is None:
        # Linear fallback
        coef = np.polyfit(pred, gt, 1)
        best_pred = np.polyval(coef, pred)
    return best_pred


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Standard Expected Calibration Error on max predicted probability."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confidences = np.max(probs, axis=-1)
    predictions = np.argmax(probs, axis=-1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(accuracies[mask]))
            conf = float(np.mean(confidences[mask]))
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def fit_temperature_scaling(
    logits: np.ndarray,
    hard_labels: np.ndarray,
    soft_targets: Optional[np.ndarray] = None,
) -> Tuple[float, float, float, float]:
    """Fit single scalar temperature T > 0 minimizing NLL (on soft_targets if given, else hard_labels).

    Returns:
        (best_T, temp_scaled_hard_nll, temp_scaled_soft_nll, temp_scaled_ece)
    """
    logits = np.asarray(logits, dtype=np.float64)
    hard_labels = np.asarray(hard_labels, dtype=np.int64)
    idx = np.arange(len(hard_labels))

    def obj(log_t: float) -> float:
        t = math.exp(log_t)
        lsm = log_softmax(logits / t, axis=-1)
        if soft_targets is not None:
            return float(-np.mean(np.sum(soft_targets * lsm, axis=-1)))
        return float(-np.mean(lsm[idx, hard_labels]))

    res = minimize_scalar(obj, bounds=(math.log(0.05), math.log(20.0)), method="bounded")
    best_t = float(math.exp(res.x))

    scaled_logits = logits / best_t
    lsm = log_softmax(scaled_logits, axis=-1)
    probs = softmax(scaled_logits, axis=-1)

    hard_nll = float(-np.mean(lsm[idx, hard_labels]))
    soft_nll = (
        float(-np.mean(np.sum(soft_targets * lsm, axis=-1)))
        if soft_targets is not None
        else hard_nll
    )
    ece = compute_ece(probs, hard_labels, n_bins=10)
    return best_t, hard_nll, soft_nll, ece


def compute_iqa_metrics(
    records: List[dict],
    temperature: Optional[float] = None,
) -> Dict[str, float]:
    """Compute all Plan Section 6 metrics from per-image prediction records.

    Each record must contain:
        gt_score, gt_score_norm, pred_score, logits (len 5, aligned ascending Bad..Excellent),
        probs (len 5, aligned ascending Bad..Excellent), variance, entropy,
        and optionally soft_target (len 5).
    """
    gt_raw = np.array([r["gt_score"] for r in records], dtype=np.float64)
    gt_norm = np.array([r["gt_score_norm"] for r in records], dtype=np.float64)
    pred = np.array([r["pred_score"] for r in records], dtype=np.float64)
    var = np.array([r["variance"] for r in records], dtype=np.float64)
    ent = np.array([r["entropy"] for r in records], dtype=np.float64)
    logits = np.array([r["logits"] for r in records], dtype=np.float64)
    probs = np.array([r["probs"] for r in records], dtype=np.float64)
    soft_targets = (
        np.array([r["soft_target"] for r in records], dtype=np.float64)
        if "soft_target" in records[0] and records[0]["soft_target"] is not None
        else None
    )

    # 1. Core IQA metrics (computed against gt_norm in [1, 5]; SRCC & PLCC are scale-invariant)
    srcc = float(spearmanr(pred, gt_raw).statistic)
    plcc_raw = float(pearsonr(pred, gt_raw).statistic) if np.std(pred) > 1e-12 else 0.0

    mapped_norm = fit_4p_logistic(pred, gt_norm)
    plcc_4p = float(pearsonr(mapped_norm, gt_norm).statistic) if np.std(mapped_norm) > 1e-12 else 0.0
    rmse_norm = float(np.sqrt(np.mean((mapped_norm - gt_norm) ** 2)))

    mapped_raw = fit_4p_logistic(pred, gt_raw)
    rmse_raw = float(np.sqrt(np.mean((mapped_raw - gt_raw) ** 2)))

    # 2. Uncertainty & error discrimination (Jev-specific)
    abs_err = np.abs(mapped_norm - gt_norm)
    err_var_srcc = float(spearmanr(var, abs_err).statistic) if np.std(var) > 1e-12 else 0.0
    err_ent_srcc = float(spearmanr(ent, abs_err).statistic) if np.std(ent) > 1e-12 else 0.0

    # Top 20% largest absolute errors as "error cases"
    thresh = float(np.quantile(abs_err, 0.80))
    is_err = (abs_err >= thresh).astype(np.int64)
    if 0 < is_err.sum() < len(is_err):
        auroc_var = float(roc_auc_score(is_err, var))
        auroc_ent = float(roc_auc_score(is_err, ent))
    else:
        auroc_var = 0.5
        auroc_ent = 0.5

    # 3. Calibration: discrete 5-class label from gt_score_norm in [1, 5] -> {0,1,2,3,4}
    hard_labels = np.clip(np.rint(gt_norm - 1.0), 0, 4).astype(np.int64)
    raw_ece = compute_ece(probs, hard_labels, n_bins=10)
    raw_lsm = log_softmax(logits, axis=-1)
    raw_nll = float(-np.mean(raw_lsm[np.arange(len(hard_labels)), hard_labels]))

    if temperature is None:
        best_t, ts_hard_nll, ts_soft_nll, ts_ece = fit_temperature_scaling(
            logits, hard_labels, soft_targets=soft_targets
        )
    else:
        best_t = float(temperature)
        scaled = logits / best_t
        lsm = log_softmax(scaled, axis=-1)
        p_t = softmax(scaled, axis=-1)
        ts_hard_nll = float(-np.mean(lsm[np.arange(len(hard_labels)), hard_labels]))
        ts_soft_nll = (
            float(-np.mean(np.sum(soft_targets * lsm, axis=-1)))
            if soft_targets is not None
            else ts_hard_nll
        )
        ts_ece = compute_ece(p_t, hard_labels, n_bins=10)

    return {
        "n_samples": len(records),
        "SRCC": srcc,
        "PLCC_raw": plcc_raw,
        "PLCC_4p": plcc_4p,
        "RMSE_norm": rmse_norm,
        "RMSE_raw": rmse_raw,
        "Error_Var_SRCC": err_var_srcc,
        "Error_Entropy_SRCC": err_ent_srcc,
        "Error_AUROC_Var": auroc_var,
        "Error_AUROC_Entropy": auroc_ent,
        "Raw_NLL": raw_nll,
        "Raw_ECE": raw_ece,
        "Temp_T": best_t,
        "TS_NLL": ts_hard_nll,
        "TS_Soft_NLL": ts_soft_nll,
        "TS_ECE": ts_ece,
        "Mean_Pred": float(np.mean(pred)),
        "Mean_Var": float(np.mean(var)),
        "Mean_Entropy": float(np.mean(ent)),
    }


def compute_order_bias_metrics(
    fwd_records: List[dict],
    rev_records: List[dict],
) -> Dict[str, float]:
    """Compute forward vs reverse option-order bias metrics (Plan Section 6.4)."""
    fwd_by_img = {r["image"]: r for r in fwd_records}
    rev_by_img = {r["image"]: r for r in rev_records}
    common = sorted(set(fwd_by_img) & set(rev_by_img))
    if not common:
        raise ValueError("No overlapping images between forward and reverse predictions")

    s_fwd = np.array([fwd_by_img[k]["pred_score"] for k in common], dtype=np.float64)
    s_rev = np.array([rev_by_img[k]["pred_score"] for k in common], dtype=np.float64)
    gt = np.array([fwd_by_img[k]["gt_score"] for k in common], dtype=np.float64)

    srcc_fwd = float(spearmanr(s_fwd, gt).statistic)
    srcc_rev = float(spearmanr(s_rev, gt).statistic)
    mean_abs_diff = float(np.mean(np.abs(s_fwd - s_rev)))
    mean_signed_diff = float(np.mean(s_fwd - s_rev))
    fwd_rev_srcc = float(spearmanr(s_fwd, s_rev).statistic)

    return {
        "n_samples": len(common),
        "SRCC_fwd": srcc_fwd,
        "SRCC_rev": srcc_rev,
        "Delta_SRCC": srcc_rev - srcc_fwd,
        "Mean_Abs_Diff": mean_abs_diff,
        "Mean_Signed_Diff": mean_signed_diff,
        "Fwd_Rev_SRCC": fwd_rev_srcc,
    }
