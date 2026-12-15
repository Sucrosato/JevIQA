# Evaluation Summary: `D1_V1_qwen35_orderaug_anc_e3`

- **Model**: `/data/langqingqian/scrst/data/models/Qwen3.5-4B` (family=`qwen3_5`, prompt_style=`qwen3_5`, prefix_bidir=`False`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D1_V1_qwen35_orderaug_anc_e3/best_lora` (extra_trainable=`6`, weight_alpha=`1.0`)
- **Option Labels / IDs**: `['A', 'B', 'C', 'D', 'E']` / `[32, 33, 34, 35, 36]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.1374`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9357 | 0.9492 | 0.9493 | 0.2142 | 0.1723 | 0.1713 | 0.6168 | 0.6169 | 0.7476 | 0.3632 | 182.6 | 8.90 |
| LIVE-WILD | 1162 | 0.8844 | 0.9105 | 0.9126 | 0.3729 | 0.2505 | 0.2558 | 0.6799 | 0.6830 | 0.9269 | 0.1464 | 132.3 | 8.66 |
| AGIQA3K | 2982 | 0.7717 | 0.8254 | 0.8257 | 0.5016 | 0.2102 | 0.2082 | 0.6419 | 0.6448 | 1.0008 | 0.1600 | 132.5 | 8.61 |
| KADID10K | 2000 | 0.7312 | 0.7261 | 0.7375 | 0.7463 | 0.1200 | 0.1135 | 0.5591 | 0.5508 | 1.4121 | 0.0402 | 130.1 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8844 |
| SRCC_rev | 0.8865 |
| Delta_SRCC (rev - fwd) | +0.0021 |
| Mean \|s_fwd - s_rev\| | 0.0446 |
| Mean (s_fwd - s_rev) | +0.0314 |
| Fwd-Rev SRCC | 0.9985 |
