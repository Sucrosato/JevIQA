# Evaluation Summary: `D1_S1_singvl_orderaug_anc_e3`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`, prompt_style=`singvl_s1`, prefix_bidir=`True`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D1_S1_singvl_orderaug_anc_e3/best_lora` (extra_trainable=`6`, weight_alpha=`1.0`)
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.2052`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9400 | 0.9540 | 0.9541 | 0.2041 | 0.1651 | 0.1634 | 0.6179 | 0.6183 | 0.7531 | 0.3709 | 183.4 | 8.90 |
| LIVE-WILD | 1162 | 0.8838 | 0.9109 | 0.9112 | 0.3757 | 0.2776 | 0.2777 | 0.6858 | 0.6861 | 0.8998 | 0.1677 | 133.3 | 8.66 |
| AGIQA3K | 2982 | 0.7894 | 0.8375 | 0.8377 | 0.4856 | 0.2069 | 0.2130 | 0.6434 | 0.6480 | 0.9766 | 0.1622 | 133.8 | 8.61 |
| KADID10K | 2000 | 0.7490 | 0.7421 | 0.7562 | 0.7232 | 0.0833 | 0.0815 | 0.5331 | 0.5294 | 1.3765 | 0.0407 | 131.0 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8838 |
| SRCC_rev | 0.8843 |
| Delta_SRCC (rev - fwd) | +0.0005 |
| Mean \|s_fwd - s_rev\| | 0.0176 |
| Mean (s_fwd - s_rev) | +0.0068 |
| Fwd-Rev SRCC | 0.9994 |
