# Evaluation Summary: `D2_V2_qwen35_merger_vitlora_e3`

- **Model**: `/data/langqingqian/scrst/data/models/Qwen3.5-4B` (family=`qwen3_5`, prompt_style=`qwen3_5`, prefix_bidir=`False`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D2_V2_qwen35_merger_vitlora_e3/best_lora` (extra_trainable=`6`)
- **Option Labels / IDs**: `['A', 'B', 'C', 'D', 'E']` / `[32, 33, 34, 35, 36]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.3207`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9406 | 0.9532 | 0.9533 | 0.2057 | 0.1885 | 0.1865 | 0.6269 | 0.6255 | 0.7676 | 0.3779 | 186.2 | 8.90 |
| LIVE-WILD | 1162 | 0.8871 | 0.9133 | 0.9144 | 0.3693 | 0.2542 | 0.2570 | 0.6843 | 0.6868 | 0.9331 | 0.1560 | 131.6 | 8.66 |
| AGIQA3K | 2982 | 0.7580 | 0.8124 | 0.8128 | 0.5179 | 0.2013 | 0.2028 | 0.6300 | 0.6323 | 0.9981 | 0.1637 | 131.8 | 8.61 |
| KADID10K | 2000 | 0.7292 | 0.7280 | 0.7357 | 0.7486 | 0.1320 | 0.1330 | 0.5707 | 0.5682 | 1.3561 | 0.0313 | 129.0 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8871 |
| SRCC_rev | 0.8860 |
| Delta_SRCC (rev - fwd) | -0.0011 |
| Mean \|s_fwd - s_rev\| | 0.1122 |
| Mean (s_fwd - s_rev) | +0.0804 |
| Fwd-Rev SRCC | 0.9974 |
