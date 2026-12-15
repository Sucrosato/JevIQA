# Evaluation Summary: `D1_W_singvl_a0p50`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`, prompt_style=`singvl_s1`, prefix_bidir=`True`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D2_S1_singvl_best_e3/best_lora` (extra_trainable=`6`, weight_alpha=`0.5`)
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.1966`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9280 | 0.9437 | 0.9442 | 0.2244 | 0.1876 | 0.1856 | 0.6418 | 0.6413 | 0.7756 | 0.3598 | 183.9 | 8.90 |
| LIVE-WILD | 1162 | 0.8740 | 0.9034 | 0.9037 | 0.3906 | 0.2408 | 0.2420 | 0.6839 | 0.6847 | 0.8965 | 0.1773 | 133.2 | 8.66 |
| AGIQA3K | 2982 | 0.8130 | 0.8609 | 0.8610 | 0.4522 | 0.1933 | 0.2029 | 0.6316 | 0.6380 | 0.9893 | 0.1643 | 133.7 | 8.61 |
| KADID10K | 2000 | 0.7678 | 0.7524 | 0.7748 | 0.6986 | 0.0323 | 0.0358 | 0.5017 | 0.4992 | 1.4072 | 0.0681 | 132.1 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8740 |
| SRCC_rev | 0.8737 |
| Delta_SRCC (rev - fwd) | -0.0003 |
| Mean \|s_fwd - s_rev\| | 0.0522 |
| Mean (s_fwd - s_rev) | +0.0492 |
| Fwd-Rev SRCC | 0.9994 |
