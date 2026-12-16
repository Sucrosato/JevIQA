# Evaluation Summary: `D3_S2_singvl_best_synthesis_e3`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`, prompt_style=`singvl_s1`, prefix_bidir=`True`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D3_S2_singvl_best_synthesis_e3/best_lora` (extra_trainable=`6`, weight_alpha=`1.0`)
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.1861`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9391 | 0.9535 | 0.9536 | 0.2052 | 0.1735 | 0.1731 | 0.6351 | 0.6354 | 0.7520 | 0.3725 | 183.2 | 8.90 |
| LIVE-WILD | 1162 | 0.8851 | 0.9114 | 0.9118 | 0.3746 | 0.2554 | 0.2545 | 0.6823 | 0.6813 | 0.8986 | 0.1668 | 134.0 | 8.66 |
| AGIQA3K | 2982 | 0.7918 | 0.8393 | 0.8394 | 0.4833 | 0.2145 | 0.2210 | 0.6491 | 0.6545 | 0.9797 | 0.1638 | 135.7 | 8.61 |
| KADID10K | 2000 | 0.7486 | 0.7429 | 0.7559 | 0.7235 | 0.0806 | 0.0755 | 0.5304 | 0.5250 | 1.3820 | 0.0406 | 132.1 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8851 |
| SRCC_rev | 0.8847 |
| Delta_SRCC (rev - fwd) | -0.0004 |
| Mean \|s_fwd - s_rev\| | 0.0146 |
| Mean (s_fwd - s_rev) | -0.0004 |
| Fwd-Rev SRCC | 0.9994 |
