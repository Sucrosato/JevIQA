# Evaluation Summary: `D3_S1_singvl_emd_fid_plcc_e3`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`, prompt_style=`singvl_s1`, prefix_bidir=`True`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D3_S1_singvl_emd_fid_plcc_e3/best_lora` (extra_trainable=`6`, weight_alpha=`1.0`)
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.2378`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9408 | 0.9545 | 0.9545 | 0.2031 | 0.1725 | 0.1719 | 0.6307 | 0.6306 | 0.7555 | 0.3724 | 183.6 | 8.90 |
| LIVE-WILD | 1162 | 0.8852 | 0.9112 | 0.9118 | 0.3744 | 0.2747 | 0.2746 | 0.6907 | 0.6904 | 0.9117 | 0.1565 | 134.3 | 8.66 |
| AGIQA3K | 2982 | 0.7811 | 0.8314 | 0.8316 | 0.4939 | 0.2185 | 0.2228 | 0.6555 | 0.6590 | 0.9771 | 0.1600 | 135.7 | 8.61 |
| KADID10K | 2000 | 0.7394 | 0.7359 | 0.7479 | 0.7336 | 0.0834 | 0.0825 | 0.5356 | 0.5331 | 1.3793 | 0.0338 | 132.4 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8852 |
| SRCC_rev | 0.8849 |
| Delta_SRCC (rev - fwd) | -0.0003 |
| Mean \|s_fwd - s_rev\| | 0.0140 |
| Mean (s_fwd - s_rev) | +0.0030 |
| Fwd-Rev SRCC | 0.9994 |
