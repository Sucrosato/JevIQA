# Evaluation Summary: `B2_qwen35_4b_lora_koniq`

- **Model**: `/data/langqingqian/scrst/data/models/Qwen3.5-4B` (family=`qwen3_5`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/B2_qwen35_4b_lora_koniq/best_lora`
- **Option Labels / IDs**: `['A', 'B', 'C', 'D', 'E']` / `[32, 33, 34, 35, 36]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.2847`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9298 | 0.9449 | 0.9454 | 0.2220 | 0.1840 | 0.1826 | 0.6422 | 0.6416 | 0.7809 | 0.3721 | 181.2 | 8.90 |
| LIVE-WILD | 1162 | 0.8732 | 0.9056 | 0.9062 | 0.3857 | 0.2494 | 0.2521 | 0.6801 | 0.6819 | 0.9541 | 0.1286 | 131.9 | 8.66 |
| AGIQA3K | 2982 | 0.7621 | 0.8199 | 0.8211 | 0.5075 | 0.1654 | 0.1671 | 0.6040 | 0.6051 | 0.9903 | 0.1775 | 133.0 | 8.61 |
| KADID10K | 2000 | 0.7084 | 0.7070 | 0.7158 | 0.7717 | 0.1144 | 0.1144 | 0.5605 | 0.5574 | 1.3830 | 0.0347 | 131.4 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.8732 |
| SRCC_rev | 0.8713 |
| Delta_SRCC (rev - fwd) | -0.0020 |
| Mean \|s_fwd - s_rev\| | 0.1054 |
| Mean (s_fwd - s_rev) | +0.0649 |
| Fwd-Rev SRCC | 0.9967 |
