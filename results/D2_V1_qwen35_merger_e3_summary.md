# Evaluation Summary: `D2_V1_qwen35_merger_e3`

- **Model**: `/data/langqingqian/scrst/data/models/Qwen3.5-4B` (family=`qwen3_5`, prompt_style=`qwen3_5`, prefix_bidir=`False`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/D2_V1_qwen35_merger_e3/best_lora` (extra_trainable=`6`)
- **Option Labels / IDs**: `['A', 'B', 'C', 'D', 'E']` / `[32, 33, 34, 35, 36]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.3331`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9298 | 0.9457 | 0.9457 | 0.2214 | 0.1768 | 0.1759 | 0.6291 | 0.6291 | 0.7785 | 0.3597 | 181.2 | 8.90 |
| LIVE-WILD | 1162 | 0.8730 | 0.9041 | 0.9052 | 0.3877 | 0.2401 | 0.2422 | 0.6763 | 0.6781 | 0.9441 | 0.1427 | 129.6 | 8.66 |
| AGIQA3K | 2982 | 0.7535 | 0.8151 | 0.8161 | 0.5138 | 0.1789 | 0.1815 | 0.6109 | 0.6126 | 0.9947 | 0.1721 | 130.7 | 8.61 |
| KADID10K | 2000 | 0.7198 | 0.7204 | 0.7271 | 0.7587 | 0.1070 | 0.1084 | 0.5565 | 0.5545 | 1.3719 | 0.0282 | 128.9 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8730 |
| SRCC_rev | 0.8729 |
| Delta_SRCC (rev - fwd) | -0.0001 |
| Mean \|s_fwd - s_rev\| | 0.0694 |
| Mean (s_fwd - s_rev) | +0.0216 |
| Fwd-Rev SRCC | 0.9971 |
