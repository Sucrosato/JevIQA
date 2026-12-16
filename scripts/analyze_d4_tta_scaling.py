#!/usr/bin/env python3
"""Direction 4 (Part B): Analyze Single-Model Uncertainty-Gated Multi-View TTA Scaling."""
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/data/langqingqian/scrst/jeviqa")
DATASETS = ["KONIQ", "LIVE-WILD", "AGIQA3K", "KADID10K"]
EXPS = [
    "B1_singvl_s1_4b_zs",
    "D3_S1_singvl_emd_fid_plcc_e3",
    "D3_V1_qwen35_emd_fid_plcc_e3",
    "D3_S2_singvl_best_synthesis_e3",
    "D3_S2_singvl_best_synthesis_e3_wise0p50",
    "D3_V2_qwen35_best_synthesis_e3",
    "D3_S2_singvl_best_synthesis_e5",
    "D3_S2_singvl_best_synthesis_e5_wise0p50",
]


def load_jsonl(p: Path) -> List[dict]:
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows.sort(key=lambda r: r["index"])
    return rows


def eval_tta_curve(
    exp: str,
    extra_views: List[str],
    unc_key: str = "variance",
    ratios: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.5, 1.0),
) -> Dict[float, Dict[str, float]]:
    out: Dict[float, Dict[str, float]] = {r: {} for r in ratios}
    n_views = 1 + len(extra_views)
    for ds in DATASETS:
        orig = load_jsonl(ROOT / "outputs" / exp / "preds" / f"{ds}.jsonl")
        extras = [load_jsonl(ROOT / "outputs" / exp / "preds_tta" / f"{ds}_{v}.jsonl") for v in extra_views]
        gt = np.array([r["gt_score"] for r in orig], dtype=np.float64)
        s_orig = np.array([r["pred_score"] for r in orig], dtype=np.float64)
        s_all = np.mean([s_orig] + [np.array([r["pred_score"] for r in ex], dtype=np.float64) for ex in extras], axis=0)
        unc = np.array([r[unc_key] for r in orig], dtype=np.float64)
        n = len(orig)
        desc = np.argsort(-unc)

        for ratio in ratios:
            k = int(round(ratio * n))
            s_comb = s_orig.copy()
            if k > 0:
                idx = desc[:k]
                s_comb[idx] = s_all[idx]
            out[ratio][ds] = float(spearmanr(s_comb, gt).statistic)
            if abs(ratio - 0.2) < 1e-6:
                rng = np.random.default_rng(42)
                r_scores = []
                for _ in range(50):
                    ridx = rng.choice(n, size=k, replace=False)
                    sr = s_orig.copy()
                    sr[ridx] = s_all[ridx]
                    r_scores.append(float(spearmanr(sr, gt).statistic))
                out[ratio][f"{ds}_rand"] = float(np.mean(r_scores))

    for ratio in ratios:
        out[ratio]["Avg"] = float(np.mean([out[ratio][ds] for ds in DATASETS]))
        out[ratio]["RelCost"] = 1.0 + ratio * len(extra_views)
        if abs(ratio - 0.2) < 1e-6:
            out[ratio]["Avg_rand"] = float(np.mean([out[ratio][f"{ds}_rand"] for ds in DATASETS]))
    return out


def main():
    lines: List[str] = []
    lines.append("# Direction 4B: Single-Model Uncertainty-Gated Multi-View TTA Scaling\n")
    all_res = {}
    for exp in EXPS:
        all_res[exp] = {}
        lines.append(f"## Model: `{exp}`\n")
        configs = [
            ("2-View (`orig + hflip_rev`)", ["hflip_rev"]),
            ("2-View (`orig + crop85_fwd`)", ["crop85_fwd"]),
            ("3-View (`orig + hflip_rev + crop85_fwd`)", ["hflip_rev", "crop85_fwd"]),
        ]
        for label, views in configs:
            res = eval_tta_curve(exp, views, unc_key="variance")
            all_res[exp][label] = res
            lines.append(f"### {label}\n")
            lines.append("| Escalate % | Rel. Cost | KONIQ SRCC | LIVE-WILD SRCC | AGIQA3K SRCC | KADID10K SRCC | 4-DS Avg SRCC |")
            lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for ratio, vals in res.items():
                lines.append(
                    f"| {int(ratio*100)}% | {vals['RelCost']:.2f}× | {vals['KONIQ']:.4f} | {vals['LIVE-WILD']:.4f} | "
                    f"{vals['AGIQA3K']:.4f} | {vals['KADID10K']:.4f} | **{vals['Avg']:.4f}** |"
                )
                if abs(ratio - 0.2) < 1e-6:
                    lines.append(
                        f"| *20% (Random)* | *{vals['RelCost']:.2f}×* | *{vals['KONIQ_rand']:.4f}* | *{vals['LIVE-WILD_rand']:.4f}* | "
                        f"*{vals['AGIQA3K_rand']:.4f}* | *{vals['KADID10K_rand']:.4f}* | *{vals['Avg_rand']:.4f}* |"
                    )
            lines.append("")

    out_md = ROOT / "results" / "D4B_tta_scaling_summary.md"
    out_json = ROOT / "results" / "D4B_tta_scaling_summary.json"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
