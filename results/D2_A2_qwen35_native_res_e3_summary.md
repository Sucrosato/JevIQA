# Evaluation Summary: `D2_A2_qwen35_native_res_e3`

- **Model**: `/data/langqingqian/scrst/data/models/Qwen3.5-4B` (family=`qwen3_5`, prompt_style=`qwen3_5`, prefix_bidir=`False`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D2_A2_qwen35_native_res_e3/best_lora` (extra_trainable=`0`)
- **Option Labels / IDs**: `['A', 'B', 'C', 'D', 'E']` / `[32, 33, 34, 35, 36]`
- **Resolution**: `min_pixels=65536`, `max_pixels=1048576`
- **Calibration Temp T (fit on KONIQ)**: `1.3138`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9300 | 0.9453 | 0.9454 | 0.2221 | 0.1836 | 0.1834 | 0.6347 | 0.6349 | 0.7769 | 0.3629 | 224.6 | 8.93 |
| LIVE-WILD | 1162 | 0.8642 | 0.8990 | 0.8998 | 0.3980 | 0.2417 | 0.2453 | 0.6800 | 0.6822 | 0.9415 | 0.1373 | 131.3 | 8.67 |
| AGIQA3K | 2982 | 0.7579 | 0.8186 | 0.8197 | 0.5093 | 0.1780 | 0.1800 | 0.6179 | 0.6195 | 0.9857 | 0.1732 | 130.4 | 8.61 |
| KADID10K | 2000 | 0.7008 | 0.7011 | 0.7106 | 0.7775 | 0.0561 | 0.0557 | 0.5446 | 0.5414 | 1.4447 | 0.0538 | 127.4 | 8.60 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8642 |
| SRCC_rev | 0.8660 |
| Delta_SRCC (rev - fwd) | +0.0018 |
| Mean \|s_fwd - s_rev\| | 0.0596 |
| Mean (s_fwd - s_rev) | +0.0014 |
| Fwd-Rev SRCC | 0.9967 |
