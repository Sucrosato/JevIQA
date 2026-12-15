# Evaluation Summary: `D2_S1_singvl_best_e3`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`, prompt_style=`singvl_s1`, prefix_bidir=`True`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D2_S1_singvl_best_e3/best_lora` (extra_trainable=`6`)
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.3255`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9411 | 0.9547 | 0.9547 | 0.2027 | 0.1690 | 0.1672 | 0.6219 | 0.6213 | 0.7670 | 0.3734 | 183.6 | 8.90 |
| LIVE-WILD | 1162 | 0.8874 | 0.9126 | 0.9130 | 0.3721 | 0.2379 | 0.2398 | 0.6844 | 0.6858 | 0.9321 | 0.1404 | 133.3 | 8.66 |
| AGIQA3K | 2982 | 0.7857 | 0.8343 | 0.8348 | 0.4895 | 0.2076 | 0.2118 | 0.6357 | 0.6383 | 0.9692 | 0.1703 | 134.2 | 8.61 |
| KADID10K | 2000 | 0.7404 | 0.7333 | 0.7475 | 0.7341 | 0.0584 | 0.0663 | 0.5156 | 0.5175 | 1.3804 | 0.0362 | 131.6 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8874 |
| SRCC_rev | 0.8867 |
| Delta_SRCC (rev - fwd) | -0.0007 |
| Mean \|s_fwd - s_rev\| | 0.0903 |
| Mean (s_fwd - s_rev) | +0.0895 |
| Fwd-Rev SRCC | 0.9994 |
