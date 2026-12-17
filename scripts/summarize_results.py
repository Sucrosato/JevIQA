#!/usr/bin/env python3
"""Aggregate B0 / B1 / B0' / B2 / B3 summary JSONs into a unified comparison Markdown report."""
from __future__ import annotations

import argparse
import glob
import json
import os


ORDER = [
    "B0_qwen35_4b_zs",
    "B1_singvl_s1_4b_zs",
    "B0p_qwen25vl_7b_zs",
    "B2_qwen35_4b_lora_koniq",
    "B3_singvl_s1_4b_lora_koniq",
    "D2_0a_B0_native_res",
    "D2_0a_B1_native_res",
    "D2_0a_B2_native_res",
    "D2_0a_B3_native_res",
    "D2_0b_B0_prefix_bidir_zs",
    "D2_A1_qwen35_prefix_bidir_e3",
    "D2_A2_qwen35_native_res_e3",
    "D2_A3_qwen35_bidir_singvl_prompt_e3",
    "D2_V1_qwen35_merger_e3",
    "D2_V2_qwen35_merger_vitlora_e3",
    "D2_S1_singvl_best_e3",
    "D1_W_singvl_a0p25",
    "D1_W_singvl_a0p50",
    "D1_W_singvl_a0p75",
    "D1_W_qwen35_a0p50",
    "D1_S1_singvl_orderaug_anc_e3",
    "D1_S1_singvl_orderaug_anc_e3_wise0p50",
    "D1_V1_qwen35_orderaug_anc_e3",
    "D3_V1_qwen35_emd_fid_plcc_e3",
    "D3_S1_singvl_emd_fid_plcc_e3",
    "D3_S1_singvl_emd_fid_plcc_e3_wise0p50",
    "D3_S2_singvl_best_synthesis_e3",
    "D3_S2_singvl_best_synthesis_e3_wise0p50",
    "D3_V2_qwen35_best_synthesis_e3",
    "D3_S2_singvl_best_synthesis_e5",
    "D3_S2_singvl_best_synthesis_e5_wise0p50",
    "QA_ZS_qwen35_4b",
    "QA_qalign_qwen35_koniq_e3",
    "QA_deqa_qwen35_koniq_e3",
]

DATASETS = ["KONIQ", "LIVE-WILD", "AGIQA3K", "KADID10K"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="/data/langqingqian/scrst/jeviqa/results")
    parser.add_argument("--out", default="/data/langqingqian/scrst/jeviqa/results/baseline_comparison.md")
    args = parser.parse_args()

    summaries = {}
    for p in sorted(glob.glob(os.path.join(args.results_dir, "*_summary.json"))):
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "exp_name" not in data:
            continue
        summaries[data["exp_name"]] = data

    ordered_names = [n for n in ORDER if n in summaries] + [
        n for n in sorted(summaries) if n not in ORDER
    ]

    lines = [
        "# Vanilla Jev-IQA Baselines Comparison",
        "",
        "## 1. Core IQA Generalization (SRCC / PLCC_4p)",
        "",
        "| Experiment | KONIQ SRCC | KONIQ PLCC_4p | LIVE-WILD SRCC | LIVE-WILD PLCC_4p | AGIQA3K SRCC | AGIQA3K PLCC_4p | KADID10K SRCC | KADID10K PLCC_4p | Avg SRCC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ordered_names:
        ds = summaries[name]["datasets"]
        vals = []
        srccs = []
        for d in DATASETS:
            if d in ds:
                vals.append(f"{ds[d]['SRCC']:.4f}")
                vals.append(f"{ds[d]['PLCC_4p']:.4f}")
                srccs.append(ds[d]["SRCC"])
            else:
                vals.extend(["—", "—"])
        avg_s = f"{sum(srccs)/len(srccs):.4f}" if srccs else "—"
        lines.append(f"| `{name}` | " + " | ".join(vals) + f" | **{avg_s}** |")

    lines.extend(
        [
            "",
            "## 2. Calibration, Uncertainty & Efficiency (KONIQ / LIVE-WILD)",
            "",
            "| Experiment | KONIQ RMSE | KONIQ Err-Var SRCC | KONIQ AUROC(Var) | KONIQ TS-NLL | KONIQ TS-ECE | LIVE-W Err-Var SRCC | LIVE-W AUROC(Var) | ms/img (KONIQ) | Peak VRAM (GB) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name in ordered_names:
        ds = summaries[name]["datasets"]
        k = ds.get("KONIQ", {})
        lw = ds.get("LIVE-WILD", {})
        def fmt(d, key, prec=4):
            return f"{d[key]:.{prec}f}" if key in d else "—"
        lines.append(
            f"| `{name}` | {fmt(k, 'RMSE_norm')} | {fmt(k, 'Error_Var_SRCC')} | {fmt(k, 'Error_AUROC_Var')} | "
            f"{fmt(k, 'TS_NLL')} | {fmt(k, 'TS_ECE')} | {fmt(lw, 'Error_Var_SRCC')} | {fmt(lw, 'Error_AUROC_Var')} | "
            f"{fmt(k, 'avg_ms_per_img', 1)} | {fmt(k, 'peak_vram_gb', 2)} |"
        )

    lines.extend(
        [
            "",
            "## 3. Option-Order Bias Probe (LIVE-WILD Forward vs Reverse)",
            "",
            "| Experiment | SRCC_fwd | SRCC_rev | Delta_SRCC | Mean \\|s_fwd - s_rev\\| | Fwd-Rev SRCC |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name in ordered_names:
        ob = summaries[name].get("order_bias_livew")
        if not ob:
            lines.append(f"| `{name}` | — | — | — | — | — |")
        else:
            lines.append(
                f"| `{name}` | {ob['SRCC_fwd']:.4f} | {ob['SRCC_rev']:.4f} | {ob['Delta_SRCC']:+.4f} | "
                f"{ob['Mean_Abs_Diff']:.4f} | {ob['Fwd_Rev_SRCC']:.4f} |"
            )
    lines.append("")

    text = "\n".join(lines)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"Saved comparison table to {args.out}")


if __name__ == "__main__":
    main()
