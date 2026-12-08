# Evaluation Summary: `B3_singvl_s1_4b_lora_koniq`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/B3_singvl_s1_4b_lora_koniq/best_lora`
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.3030`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9320 | 0.9476 | 0.9477 | 0.2174 | 0.1857 | 0.1842 | 0.6290 | 0.6287 | 0.7834 | 0.3750 | 182.2 | 8.90 |
| LIVE-WILD | 1162 | 0.8721 | 0.9039 | 0.9044 | 0.3892 | 0.2382 | 0.2403 | 0.6853 | 0.6871 | 0.9233 | 0.1545 | 132.9 | 8.66 |
| AGIQA3K | 2982 | 0.7851 | 0.8343 | 0.8349 | 0.4894 | 0.2329 | 0.2358 | 0.6519 | 0.6544 | 0.9836 | 0.1753 | 131.8 | 8.61 |
| KADID10K | 2000 | 0.7317 | 0.7206 | 0.7380 | 0.7458 | 0.0398 | 0.0450 | 0.5175 | 0.5179 | 1.4264 | 0.0501 | 129.6 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8721 |
| SRCC_rev | 0.8719 |
| Delta_SRCC (rev - fwd) | -0.0002 |
| Mean \|s_fwd - s_rev\| | 0.0662 |
| Mean (s_fwd - s_rev) | +0.0648 |
| Fwd-Rev SRCC | 0.9994 |
