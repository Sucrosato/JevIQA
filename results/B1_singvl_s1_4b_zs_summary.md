# Evaluation Summary: `B1_singvl_s1_4b_zs`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`)
- **LoRA Adapter**: `None (Zero-shot)`
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.1640`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.8798 | 0.9040 | 0.9040 | 0.2912 | 0.2216 | 0.2267 | 0.6633 | 0.6663 | 0.9194 | 0.2278 | 182.8 | 8.90 |
| LIVE-WILD | 1162 | 0.8392 | 0.8758 | 0.8760 | 0.4398 | 0.2474 | 0.2450 | 0.6763 | 0.6805 | 0.9491 | 0.1989 | 133.3 | 8.66 |
| AGIQA3K | 2982 | 0.8317 | 0.8786 | 0.8805 | 0.4215 | 0.1648 | 0.1768 | 0.6179 | 0.6278 | 1.1477 | 0.1492 | 133.1 | 8.61 |
| KADID10K | 2000 | 0.7885 | 0.7667 | 0.7954 | 0.6699 | 0.0248 | -0.0079 | 0.5097 | 0.4935 | 1.4851 | 0.1340 | 130.6 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8392 |
| SRCC_rev | 0.8426 |
| Delta_SRCC (rev - fwd) | +0.0034 |
| Mean \|s_fwd - s_rev\| | 0.0338 |
| Mean (s_fwd - s_rev) | -0.0276 |
| Fwd-Rev SRCC | 0.9992 |
