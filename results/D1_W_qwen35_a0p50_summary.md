# Evaluation Summary: `D1_W_qwen35_a0p50`

- **Model**: `/data/langqingqian/scrst/data/models/Qwen3.5-4B` (family=`qwen3_5`, prompt_style=`qwen3_5`, prefix_bidir=`False`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D2_V2_qwen35_merger_vitlora_e3/best_lora` (extra_trainable=`6`, weight_alpha=`0.5`)
- **Option Labels / IDs**: `['A', 'B', 'C', 'D', 'E']` / `[32, 33, 34, 35, 36]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.1243`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9163 | 0.9339 | 0.9340 | 0.2434 | 0.1864 | 0.1860 | 0.6385 | 0.6378 | 0.7701 | 0.3438 | 182.2 | 8.90 |
| LIVE-WILD | 1162 | 0.8616 | 0.8934 | 0.8968 | 0.4035 | 0.2306 | 0.2369 | 0.6652 | 0.6680 | 0.9752 | 0.1392 | 136.6 | 8.66 |
| AGIQA3K | 2982 | 0.7832 | 0.8392 | 0.8394 | 0.4832 | 0.1921 | 0.1976 | 0.6313 | 0.6364 | 1.0267 | 0.1820 | 133.4 | 8.61 |
| KADID10K | 2000 | 0.7338 | 0.7287 | 0.7416 | 0.7413 | 0.0719 | 0.0671 | 0.5274 | 0.5219 | 1.3935 | 0.0607 | 131.1 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8616 |
| SRCC_rev | 0.8617 |
| Delta_SRCC (rev - fwd) | +0.0001 |
| Mean \|s_fwd - s_rev\| | 0.0876 |
| Mean (s_fwd - s_rev) | +0.0498 |
| Fwd-Rev SRCC | 0.9957 |
