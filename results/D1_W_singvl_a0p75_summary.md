# Evaluation Summary: `D1_W_singvl_a0p75`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`, prompt_style=`singvl_s1`, prefix_bidir=`True`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D2_S1_singvl_best_e3/best_lora` (extra_trainable=`6`, weight_alpha=`0.75`)
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.2585`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9369 | 0.9512 | 0.9514 | 0.2098 | 0.1809 | 0.1794 | 0.6240 | 0.6226 | 0.7636 | 0.3730 | 183.9 | 8.90 |
| LIVE-WILD | 1162 | 0.8818 | 0.9094 | 0.9096 | 0.3790 | 0.2434 | 0.2456 | 0.6789 | 0.6806 | 0.9090 | 0.1598 | 134.4 | 8.66 |
| AGIQA3K | 2982 | 0.7996 | 0.8475 | 0.8479 | 0.4714 | 0.2047 | 0.2107 | 0.6403 | 0.6441 | 0.9703 | 0.1739 | 134.1 | 8.61 |
| KADID10K | 2000 | 0.7540 | 0.7430 | 0.7610 | 0.7169 | 0.0452 | 0.0527 | 0.5010 | 0.5025 | 1.3905 | 0.0498 | 131.3 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8818 |
| SRCC_rev | 0.8823 |
| Delta_SRCC (rev - fwd) | +0.0005 |
| Mean \|s_fwd - s_rev\| | 0.0742 |
| Mean (s_fwd - s_rev) | +0.0731 |
| Fwd-Rev SRCC | 0.9993 |
