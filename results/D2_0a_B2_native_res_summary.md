# Evaluation Summary: `D2_0a_B2_native_res`

- **Model**: `/data/langqingqian/scrst/data/models/Qwen3.5-4B` (family=`qwen3_5`, prompt_style=`qwen3_5`, prefix_bidir=`False`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/B2_qwen35_4b_lora_koniq/best_lora` (extra_trainable=`0`)
- **Option Labels / IDs**: `['A', 'B', 'C', 'D', 'E']` / `[32, 33, 34, 35, 36]`
- **Resolution**: `min_pixels=65536`, `max_pixels=1048576`
- **Calibration Temp T (fit on KONIQ)**: `1.3016`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9282 | 0.9437 | 0.9443 | 0.2242 | 0.1756 | 0.1762 | 0.6277 | 0.6280 | 0.7831 | 0.3767 | 224.7 | 8.93 |
| KADID10K | 2000 | 0.6948 | 0.6946 | 0.7032 | 0.7857 | 0.0876 | 0.0871 | 0.5640 | 0.5611 | 1.4079 | 0.0188 | 125.7 | 8.60 |
