#!/usr/bin/env python3
"""Direction 4 (Part A): Offline Selective IQA Risk-Coverage (AURC) & Uncertainty-Gated Cascade Analysis.

Reads per-sample JSONL predictions in outputs/<exp>/preds/<DATASET>.jsonl and computes:
1. Selective IQA Risk-Coverage (AURC, E-AURC, Selective RMSE@80%, Selective SRCC@80%)
   gated by `variance` and `entropy` across all 4 datasets.
2. Zero-extra-training Uncertainty-Gated Cascade:
   Fast System-1 model -> escalate top-k% highest-uncertainty samples to a generalist
   (B1 zero-shot / WiSE-FT 0.50 / cross-backbone D3-V1) and average probabilities/scores.
"""
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/data/langqingqian/scrst/jeviqa")
sys.path.insert(0, str(ROOT))
from src.metrics import fit_4p_logistic

DATASETS = ["KONIQ", "LIVE-WILD", "AGIQA3K", "KADID10K"]

MODELS = [
    "B0_qwen35_4b_zs",
    "B1_singvl_s1_4b_zs",
    "D2_V2_qwen35_merger_vitlora_e3",
    "D2_S1_singvl_best_e3",
    "D1_V1_qwen35_orderaug_anc_e3",
    "D1_S1_singvl_orderaug_anc_e3",
    "D1_S1_singvl_orderaug_anc_e3_wise0p50",
    "D3_V1_qwen35_emd_fid_plcc_e3",
    "D3_S1_singvl_emd_fid_plcc_e3",
    "D3_S1_singvl_emd_fid_plcc_e3_wise0p50",
]


def load_preds(exp: str, dataset: str) -> List[dict]:
    p = ROOT / "outputs" / exp / "preds" / f"{dataset}.jsonl"
    if not p.exists():
        return []
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    rows.sort(key=lambda r: r["index"])
    return rows


def risk_coverage_metrics(rows: List[dict], score_key: str = "variance") -> dict:
    gt = np.array([r["gt_score_norm"] for r in rows], dtype=np.float64)
    gt_raw = np.array([r["gt_score"] for r in rows], dtype=np.float64)
    pred = np.array([r["pred_score"] for r in rows], dtype=np.float64)
    unc = np.array([r[score_key] for r in rows], dtype=np.float64)
    mapped_norm = fit_4p_logistic(pred, gt)
    sq_err = (mapped_norm - gt) ** 2
    n = len(rows)

    # Sort ascending by uncertainty (most confident first)
    order = np.argsort(unc)
    cum_risk = np.cumsum(sq_err[order]) / np.arange(1, n + 1)
    aurc = float(np.mean(cum_risk))

    # Oracle sorting (smallest squared error first)
    oracle_order = np.argsort(sq_err)
    oracle_cum = np.cumsum(sq_err[oracle_order]) / np.arange(1, n + 1)
    aurc_oracle = float(np.mean(oracle_cum))
    e_aurc = aurc - aurc_oracle

    # Random baseline AURC = full MSE
    full_mse = float(np.mean(sq_err))
    full_rmse = math.sqrt(full_mse)
    full_srcc = float(spearmanr(pred, gt_raw).statistic)

    # 80% coverage (drop top-20% most uncertain)
    k80 = int(round(0.80 * n))
    idx80 = order[:k80]
    rmse80 = math.sqrt(float(np.mean(sq_err[idx80])))
    srcc80 = float(spearmanr(pred[idx80], gt_raw[idx80]).statistic)

    # 70% coverage
    k70 = int(round(0.70 * n))
    idx70 = order[:k70]
    rmse70 = math.sqrt(float(np.mean(sq_err[idx70])))
    srcc70 = float(spearmanr(pred[idx70], gt_raw[idx70]).statistic)

    # Relative AURC reduction vs random: (full_mse - aurc) / (full_mse - aurc_oracle)
    denom = max(full_mse - aurc_oracle, 1e-12)
    aurc_skill = (full_mse - aurc) / denom

    return {
        "full_srcc": full_srcc,
        "full_rmse": full_rmse,
        "full_mse": full_mse,
        "aurc": aurc,
        "aurc_oracle": aurc_oracle,
        "e_aurc": e_aurc,
        "aurc_skill": aurc_skill,
        "rmse80": rmse80,
        "srcc80": srcc80,
        "rmse70": rmse70,
        "srcc70": srcc70,
    }


def eval_cascade(
    fast_exp: str,
    slow_exp: str,
    unc_key: str = "entropy",
    ratios: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.5, 1.0),
    blend_weight: float = 0.5,
) -> Dict[float, Dict[str, float]]:
    """Escalate top-k% highest-uncertainty samples from fast_exp to blend(fast_exp, slow_exp)."""
    out: Dict[float, Dict[str, float]] = {r: {} for r in ratios}
    for ds in DATASETS:
        fast_rows = load_preds(fast_exp, ds)
        slow_rows = load_preds(slow_exp, ds)
        assert len(fast_rows) == len(slow_rows) and len(fast_rows) > 0, f"Mismatch {fast_exp} vs {slow_exp} on {ds}"
        gt_raw = np.array([r["gt_score"] for r in fast_rows], dtype=np.float64)
        s_fast = np.array([r["pred_score"] for r in fast_rows], dtype=np.float64)
        s_slow = np.array([r["pred_score"] for r in slow_rows], dtype=np.float64)
        unc = np.array([r[unc_key] for r in fast_rows], dtype=np.float64)
        n = len(fast_rows)
        desc = np.argsort(-unc)  # highest uncertainty first

        # Also compare against random escalation (50 seeds averaged) for k=0.2
        for ratio in ratios:
            k = int(round(ratio * n))
            s_comb = s_fast.copy()
            if k > 0:
                esc_idx = desc[:k]
                s_comb[esc_idx] = (1.0 - blend_weight) * s_fast[esc_idx] + blend_weight * s_slow[esc_idx]
            srcc = float(spearmanr(s_comb, gt_raw).statistic)
            out[ratio][ds] = srcc

            if abs(ratio - 0.2) < 1e-6:
                rng = np.random.default_rng(42)
                rand_srccs = []
                for _ in range(50):
                    r_idx = rng.choice(n, size=k, replace=False)
                    s_r = s_fast.copy()
                    s_r[r_idx] = (1.0 - blend_weight) * s_fast[r_idx] + blend_weight * s_slow[r_idx]
                    rand_srccs.append(float(spearmanr(s_r, gt_raw).statistic))
                out[ratio][f"{ds}_rand"] = float(np.mean(rand_srccs))

    for ratio in ratios:
        out[ratio]["Avg"] = float(np.mean([out[ratio][ds] for ds in DATASETS]))
        if abs(ratio - 0.2) < 1e-6:
            out[ratio]["Avg_rand"] = float(np.mean([out[ratio][f"{ds}_rand"] for ds in DATASETS]))
    return out


def main():
    lines: List[str] = []
    lines.append("# Direction 4A: Offline Selective IQA Risk-Coverage (AURC) & Uncertainty-Gated Cascade\n")

    # 1. Selective IQA Risk-Coverage Table (gated by variance)
    lines.append("## 1. Selective IQA Risk-Coverage (Gated by Predictive Variance)\n")
    lines.append("| Experiment | KONIQ Full→@80% RMSE | KONIQ AURC Skill | LIVE-W Full→@80% RMSE | LIVE-W AURC Skill | AGIQA3K Full→@80% RMSE | AGIQA3K AURC Skill | Avg SRCC (100%→80%) |")
    lines.append("| :--- | :---: | ---: | :---: | ---: | :---: | ---: | :---: |")

    all_rc = {}
    for exp in MODELS:
        all_rc[exp] = {}
        for ds in DATASETS:
            rows = load_preds(exp, ds)
            if rows:
                all_rc[exp][ds] = risk_coverage_metrics(rows, "variance")
        k = all_rc[exp]["KONIQ"]
        lw = all_rc[exp]["LIVE-WILD"]
        ag = all_rc[exp]["AGIQA3K"]
        avg_full = np.mean([all_rc[exp][d]["full_srcc"] for d in DATASETS])
        avg_80 = np.mean([all_rc[exp][d]["srcc80"] for d in DATASETS])
        lines.append(
            f"| `{exp}` | {k['full_rmse']:.4f} → {k['rmse80']:.4f} | {k['aurc_skill']*100:+.1f}% | "
            f"{lw['full_rmse']:.4f} → {lw['rmse80']:.4f} | {lw['aurc_skill']*100:+.1f}% | "
            f"{ag['full_rmse']:.4f} → {ag['rmse80']:.4f} | {ag['aurc_skill']*100:+.1f}% | "
            f"{avg_full:.4f} → **{avg_80:.4f}** |"
        )

    lines.append("")

    # 2. Uncertainty-Gated Cascade experiments
    cascades = [
        ("D3-S1 → B1 (Generalist ZS Anchor)", "D3_S1_singvl_emd_fid_plcc_e3", "B1_singvl_s1_4b_zs", "entropy", 0.5),
        ("D1-S1 → B1 (Generalist ZS Anchor)", "D1_S1_singvl_orderaug_anc_e3", "B1_singvl_s1_4b_zs", "entropy", 0.5),
        ("D3-S1 → D3-S1_wise0p50 (Same-Ckpt WiSE)", "D3_S1_singvl_emd_fid_plcc_e3", "D3_S1_singvl_emd_fid_plcc_e3_wise0p50", "entropy", 0.7),
        ("D1-S1 → D1-S1_wise0p50 (Same-Ckpt WiSE)", "D1_S1_singvl_orderaug_anc_e3", "D1_S1_singvl_orderaug_anc_e3_wise0p50", "entropy", 0.7),
        ("D3-S1 → D3-V1 (Cross-Backbone Ensemble)", "D3_S1_singvl_emd_fid_plcc_e3", "D3_V1_qwen35_emd_fid_plcc_e3", "entropy", 0.5),
    ]

    lines.append("## 2. Uncertainty-Gated System-1 Cascade (Escalate Top-k% Highest-Entropy Samples)\n")
    cascade_results = {}
    for title, fast_exp, slow_exp, unc_key, w in cascades:
        res = eval_cascade(fast_exp, slow_exp, unc_key=unc_key, blend_weight=w)
        cascade_results[title] = res
        lines.append(f"### {title} (`w_slow={w}`, gate=`{unc_key}`)\n")
        lines.append("| Escalate % | Rel. Cost | KONIQ SRCC | LIVE-WILD SRCC | AGIQA3K SRCC | KADID10K SRCC | 4-DS Avg SRCC |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for ratio, vals in res.items():
            lines.append(
                f"| {int(ratio*100)}% | {1.0+ratio:.2f}× | {vals['KONIQ']:.4f} | {vals['LIVE-WILD']:.4f} | "
                f"{vals['AGIQA3K']:.4f} | {vals['KADID10K']:.4f} | **{vals['Avg']:.4f}** |"
            )
            if abs(ratio - 0.2) < 1e-6:
                lines.append(
                    f"| *20% (Random)* | *1.20×* | *{vals['KONIQ_rand']:.4f}* | *{vals['LIVE-WILD_rand']:.4f}* | "
                    f"*{vals['AGIQA3K_rand']:.4f}* | *{vals['KADID10K_rand']:.4f}* | *{vals['Avg_rand']:.4f}* |"
                )
        lines.append("")

    out_md = ROOT / "results" / "D4A_selective_cascade_summary.md"
    out_json = ROOT / "results" / "D4A_selective_cascade_summary.json"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    out_json.write_text(json.dumps({"risk_coverage": all_rc, "cascades": cascade_results}, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
