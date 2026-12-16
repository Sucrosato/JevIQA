# Evaluation Summary: `D3_S1_singvl_emd_fid_plcc_e3_wise0p50`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`, prompt_style=`singvl_s1`, prefix_bidir=`True`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D3_S1_singvl_emd_fid_plcc_e3/best_lora` (extra_trainable=`6`, weight_alpha=`0.5`)
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.1565`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9268 | 0.9426 | 0.9431 | 0.2264 | 0.1921 | 0.1928 | 0.6420 | 0.6425 | 0.7818 | 0.3334 | 183.8 | 8.90 |
| LIVE-WILD | 1162 | 0.8716 | 0.9019 | 0.9020 | 0.3938 | 0.2382 | 0.2379 | 0.6741 | 0.6749 | 0.8899 | 0.1865 | 134.3 | 8.66 |
| AGIQA3K | 2982 | 0.8113 | 0.8598 | 0.8598 | 0.4540 | 0.1935 | 0.2038 | 0.6314 | 0.6402 | 1.0040 | 0.1570 | 135.5 | 8.61 |
| KADID10K | 2000 | 0.7699 | 0.7550 | 0.7767 | 0.6961 | 0.0556 | 0.0456 | 0.5161 | 0.5075 | 1.4106 | 0.0639 | 133.5 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8716 |
| SRCC_rev | 0.8721 |
| Delta_SRCC (rev - fwd) | +0.0005 |
| Mean \|s_fwd - s_rev\| | 0.0181 |
| Mean (s_fwd - s_rev) | -0.0093 |
| Fwd-Rev SRCC | 0.9994 |
