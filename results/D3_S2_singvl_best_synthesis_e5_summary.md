# Evaluation Summary: `D3_S2_singvl_best_synthesis_e5`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`, prompt_style=`singvl_s1`, prefix_bidir=`True`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D3_S2_singvl_best_synthesis_e5/best_lora` (extra_trainable=`6`, weight_alpha=`1.0`)
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.1761`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9400 | 0.9541 | 0.9541 | 0.2039 | 0.1736 | 0.1731 | 0.6159 | 0.6165 | 0.7500 | 0.3719 | 183.5 | 8.90 |
| LIVE-WILD | 1162 | 0.8879 | 0.9137 | 0.9150 | 0.3680 | 0.2486 | 0.2499 | 0.6703 | 0.6707 | 0.9081 | 0.1516 | 134.8 | 8.66 |
| AGIQA3K | 2982 | 0.7943 | 0.8416 | 0.8416 | 0.4801 | 0.1940 | 0.2013 | 0.6306 | 0.6371 | 0.9759 | 0.1638 | 135.0 | 8.61 |
| KADID10K | 2000 | 0.7456 | 0.7404 | 0.7545 | 0.7253 | 0.0700 | 0.0611 | 0.5268 | 0.5196 | 1.3963 | 0.0482 | 132.2 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8879 |
| SRCC_rev | 0.8879 |
| Delta_SRCC (rev - fwd) | -0.0001 |
| Mean \|s_fwd - s_rev\| | 0.0142 |
| Mean (s_fwd - s_rev) | +0.0032 |
| Fwd-Rev SRCC | 0.9994 |
