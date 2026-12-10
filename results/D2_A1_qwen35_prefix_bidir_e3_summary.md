# Evaluation Summary: `D2_A1_qwen35_prefix_bidir_e3`

- **Model**: `/data/langqingqian/scrst/data/models/Qwen3.5-4B` (family=`qwen3_5`, prompt_style=`qwen3_5`, prefix_bidir=`True`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D2_A1_qwen35_prefix_bidir_e3/best_lora` (extra_trainable=`0`)
- **Option Labels / IDs**: `['A', 'B', 'C', 'D', 'E']` / `[32, 33, 34, 35, 36]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.3214`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9293 | 0.9450 | 0.9450 | 0.2227 | 0.1816 | 0.1796 | 0.6305 | 0.6293 | 0.7779 | 0.3633 | 182.0 | 8.90 |
| LIVE-WILD | 1162 | 0.8675 | 0.8991 | 0.9015 | 0.3947 | 0.2520 | 0.2547 | 0.6898 | 0.6913 | 0.9564 | 0.1251 | 131.0 | 8.66 |
| AGIQA3K | 2982 | 0.7541 | 0.8130 | 0.8137 | 0.5168 | 0.1711 | 0.1764 | 0.6071 | 0.6113 | 1.0019 | 0.1726 | 132.8 | 8.61 |
| KADID10K | 2000 | 0.7078 | 0.7109 | 0.7157 | 0.7719 | 0.1075 | 0.1087 | 0.5624 | 0.5603 | 1.3730 | 0.0295 | 131.4 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8675 |
| SRCC_rev | 0.8665 |
| Delta_SRCC (rev - fwd) | -0.0009 |
| Mean \|s_fwd - s_rev\| | 0.0917 |
| Mean (s_fwd - s_rev) | +0.0825 |
| Fwd-Rev SRCC | 0.9973 |
