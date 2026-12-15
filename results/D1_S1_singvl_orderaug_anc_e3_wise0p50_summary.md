# Evaluation Summary: `D1_S1_singvl_orderaug_anc_e3_wise0p50`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`, prompt_style=`singvl_s1`, prefix_bidir=`True`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D1_S1_singvl_orderaug_anc_e3/best_lora` (extra_trainable=`6`, weight_alpha=`0.5`)
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.1445`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9239 | 0.9400 | 0.9405 | 0.2314 | 0.1920 | 0.1921 | 0.6335 | 0.6346 | 0.7851 | 0.3287 | 183.5 | 8.90 |
| LIVE-WILD | 1162 | 0.8694 | 0.8999 | 0.9002 | 0.3973 | 0.2394 | 0.2404 | 0.6959 | 0.6972 | 0.8901 | 0.1852 | 134.1 | 8.66 |
| AGIQA3K | 2982 | 0.8153 | 0.8632 | 0.8632 | 0.4488 | 0.1871 | 0.1995 | 0.6282 | 0.6376 | 1.0098 | 0.1535 | 133.6 | 8.61 |
| KADID10K | 2000 | 0.7730 | 0.7567 | 0.7796 | 0.6921 | 0.0481 | 0.0362 | 0.5115 | 0.5014 | 1.4154 | 0.0748 | 131.3 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8694 |
| SRCC_rev | 0.8710 |
| Delta_SRCC (rev - fwd) | +0.0015 |
| Mean \|s_fwd - s_rev\| | 0.0208 |
| Mean (s_fwd - s_rev) | -0.0092 |
| Fwd-Rev SRCC | 0.9992 |
