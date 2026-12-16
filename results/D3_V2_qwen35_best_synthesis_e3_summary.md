# Evaluation Summary: `D3_V2_qwen35_best_synthesis_e3`

- **Model**: `/data/langqingqian/scrst/data/models/Qwen3.5-4B` (family=`qwen3_5`, prompt_style=`qwen3_5`, prefix_bidir=`False`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D3_V2_qwen35_best_synthesis_e3/best_lora` (extra_trainable=`6`, weight_alpha=`1.0`)
- **Option Labels / IDs**: `['A', 'B', 'C', 'D', 'E']` / `[32, 33, 34, 35, 36]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.1175`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9364 | 0.9500 | 0.9500 | 0.2127 | 0.1769 | 0.1776 | 0.6175 | 0.6179 | 0.7450 | 0.3608 | 182.5 | 8.90 |
| LIVE-WILD | 1162 | 0.8848 | 0.9095 | 0.9122 | 0.3738 | 0.2601 | 0.2639 | 0.6865 | 0.6893 | 0.9288 | 0.1484 | 135.2 | 8.66 |
| AGIQA3K | 2982 | 0.7735 | 0.8262 | 0.8263 | 0.5008 | 0.2111 | 0.2086 | 0.6393 | 0.6380 | 1.0051 | 0.1577 | 135.3 | 8.61 |
| KADID10K | 2000 | 0.7359 | 0.7313 | 0.7421 | 0.7407 | 0.0995 | 0.0935 | 0.5376 | 0.5301 | 1.4215 | 0.0422 | 134.0 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8848 |
| SRCC_rev | 0.8873 |
| Delta_SRCC (rev - fwd) | +0.0026 |
| Mean \|s_fwd - s_rev\| | 0.0390 |
| Mean (s_fwd - s_rev) | +0.0301 |
| Fwd-Rev SRCC | 0.9986 |
