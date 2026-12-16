# Evaluation Summary: `D3_V1_qwen35_emd_fid_plcc_e3`

- **Model**: `/data/langqingqian/scrst/data/models/Qwen3.5-4B` (family=`qwen3_5`, prompt_style=`qwen3_5`, prefix_bidir=`False`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D3_V1_qwen35_emd_fid_plcc_e3/best_lora` (extra_trainable=`6`, weight_alpha=`1.0`)
- **Option Labels / IDs**: `['A', 'B', 'C', 'D', 'E']` / `[32, 33, 34, 35, 36]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.3139`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9400 | 0.9532 | 0.9532 | 0.2060 | 0.1806 | 0.1791 | 0.6247 | 0.6236 | 0.7696 | 0.3751 | 181.7 | 8.90 |
| LIVE-WILD | 1162 | 0.8877 | 0.9125 | 0.9140 | 0.3700 | 0.2744 | 0.2751 | 0.6929 | 0.6951 | 0.9330 | 0.1408 | 132.7 | 8.66 |
| AGIQA3K | 2982 | 0.7556 | 0.8099 | 0.8103 | 0.5211 | 0.2090 | 0.2113 | 0.6361 | 0.6389 | 0.9985 | 0.1504 | 134.7 | 8.61 |
| KADID10K | 2000 | 0.7255 | 0.7228 | 0.7324 | 0.7524 | 0.1241 | 0.1217 | 0.5579 | 0.5551 | 1.3963 | 0.0456 | 132.5 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8877 |
| SRCC_rev | 0.8897 |
| Delta_SRCC (rev - fwd) | +0.0020 |
| Mean \|s_fwd - s_rev\| | 0.0233 |
| Mean (s_fwd - s_rev) | +0.0042 |
| Fwd-Rev SRCC | 0.9988 |
