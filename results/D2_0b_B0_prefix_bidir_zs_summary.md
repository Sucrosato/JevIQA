# Evaluation Summary: `D2_0b_B0_prefix_bidir_zs`

- **Model**: `/data/langqingqian/scrst/data/models/Qwen3.5-4B` (family=`qwen3_5`, prompt_style=`qwen3_5`, prefix_bidir=`True`)
- **LoRA Adapter**: `None (Zero-shot)` (extra_trainable=`0`)
- **Option Labels / IDs**: `['A', 'B', 'C', 'D', 'E']` / `[32, 33, 34, 35, 36]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `3.1167`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.7500 | 0.7909 | 0.8008 | 0.4080 | 0.1036 | 0.0931 | 0.6020 | 0.5931 | 1.1873 | 0.2592 | 182.4 | 8.90 |
| LIVE-WILD | 1162 | 0.7942 | 0.8233 | 0.8309 | 0.5075 | 0.1110 | 0.1123 | 0.6165 | 0.6170 | 1.2812 | 0.2497 | 130.2 | 8.66 |
| AGIQA3K | 2982 | 0.7564 | 0.8172 | 0.8296 | 0.4964 | 0.0834 | 0.0751 | 0.5791 | 0.5739 | 1.3703 | 0.1661 | 130.9 | 8.61 |
| KADID10K | 2000 | 0.6279 | 0.6045 | 0.6458 | 0.8438 | -0.1216 | -0.1278 | 0.4425 | 0.4336 | 1.6113 | 0.0658 | 128.9 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.7942 |
| SRCC_rev | 0.8113 |
| Delta_SRCC (rev - fwd) | +0.0170 |
| Mean \|s_fwd - s_rev\| | 0.5242 |
| Mean (s_fwd - s_rev) | +0.5241 |
| Fwd-Rev SRCC | 0.9771 |
