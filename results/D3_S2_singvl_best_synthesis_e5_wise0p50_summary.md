# Evaluation Summary: `D3_S2_singvl_best_synthesis_e5_wise0p50`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`, prompt_style=`singvl_s1`, prefix_bidir=`True`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D3_S2_singvl_best_synthesis_e5/best_lora` (extra_trainable=`6`, weight_alpha=`0.5`)
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.1314`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9253 | 0.9414 | 0.9417 | 0.2291 | 0.1964 | 0.1968 | 0.6353 | 0.6355 | 0.7830 | 0.3314 | 183.7 | 8.90 |
| LIVE-WILD | 1162 | 0.8733 | 0.9035 | 0.9037 | 0.3906 | 0.2394 | 0.2402 | 0.6888 | 0.6898 | 0.8879 | 0.1874 | 136.0 | 8.66 |
| AGIQA3K | 2982 | 0.8180 | 0.8651 | 0.8651 | 0.4459 | 0.1819 | 0.1946 | 0.6219 | 0.6331 | 1.0080 | 0.1549 | 134.9 | 8.61 |
| KADID10K | 2000 | 0.7738 | 0.7570 | 0.7803 | 0.6912 | 0.0565 | 0.0409 | 0.5184 | 0.5068 | 1.4246 | 0.0825 | 133.8 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8733 |
| SRCC_rev | 0.8733 |
| Delta_SRCC (rev - fwd) | +0.0000 |
| Mean \|s_fwd - s_rev\| | 0.0171 |
| Mean (s_fwd - s_rev) | -0.0075 |
| Fwd-Rev SRCC | 0.9994 |
