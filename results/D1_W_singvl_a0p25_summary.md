# Evaluation Summary: `D1_W_singvl_a0p25`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`, prompt_style=`singvl_s1`, prefix_bidir=`True`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D2_S1_singvl_best_e3/best_lora` (extra_trainable=`6`, weight_alpha=`0.25`)
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.1555`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9088 | 0.9278 | 0.9282 | 0.2534 | 0.1925 | 0.1932 | 0.6487 | 0.6480 | 0.8249 | 0.2952 | 183.5 | 8.90 |
| LIVE-WILD | 1162 | 0.8603 | 0.8923 | 0.8926 | 0.4111 | 0.2445 | 0.2454 | 0.6910 | 0.6915 | 0.9042 | 0.1885 | 134.7 | 8.66 |
| AGIQA3K | 2982 | 0.8250 | 0.8731 | 0.8732 | 0.4334 | 0.1768 | 0.1876 | 0.6243 | 0.6344 | 1.0460 | 0.1591 | 135.0 | 8.61 |
| KADID10K | 2000 | 0.7799 | 0.7603 | 0.7868 | 0.6821 | 0.0227 | 0.0111 | 0.5028 | 0.4949 | 1.4412 | 0.0987 | 132.2 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8603 |
| SRCC_rev | 0.8615 |
| Delta_SRCC (rev - fwd) | +0.0012 |
| Mean \|s_fwd - s_rev\| | 0.0283 |
| Mean (s_fwd - s_rev) | +0.0144 |
| Fwd-Rev SRCC | 0.9993 |
