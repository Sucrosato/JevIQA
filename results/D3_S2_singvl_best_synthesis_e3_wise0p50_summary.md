# Evaluation Summary: `D3_S2_singvl_best_synthesis_e3_wise0p50`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`, prompt_style=`singvl_s1`, prefix_bidir=`True`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D3_S2_singvl_best_synthesis_e3/best_lora` (extra_trainable=`6`, weight_alpha=`0.5`)
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.1351`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9237 | 0.9399 | 0.9404 | 0.2316 | 0.1936 | 0.1935 | 0.6430 | 0.6423 | 0.7876 | 0.3301 | 184.1 | 8.90 |
| LIVE-WILD | 1162 | 0.8709 | 0.9010 | 0.9011 | 0.3955 | 0.2500 | 0.2504 | 0.6967 | 0.6972 | 0.8885 | 0.1887 | 134.6 | 8.66 |
| AGIQA3K | 2982 | 0.8159 | 0.8638 | 0.8638 | 0.4480 | 0.1894 | 0.2017 | 0.6326 | 0.6427 | 1.0121 | 0.1500 | 136.0 | 8.61 |
| KADID10K | 2000 | 0.7719 | 0.7570 | 0.7789 | 0.6931 | 0.0478 | 0.0336 | 0.5188 | 0.5077 | 1.4197 | 0.0762 | 133.8 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8709 |
| SRCC_rev | 0.8706 |
| Delta_SRCC (rev - fwd) | -0.0003 |
| Mean \|s_fwd - s_rev\| | 0.0185 |
| Mean (s_fwd - s_rev) | -0.0113 |
| Fwd-Rev SRCC | 0.9994 |
