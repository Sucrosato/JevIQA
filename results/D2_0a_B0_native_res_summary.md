# Evaluation Summary: `D2_0a_B0_native_res`

- **Model**: `/data/langqingqian/scrst/data/models/Qwen3.5-4B` (family=`qwen3_5`, prompt_style=`qwen3_5`, prefix_bidir=`False`)
- **LoRA Adapter**: `None (Zero-shot)` (extra_trainable=`0`)
- **Option Labels / IDs**: `['A', 'B', 'C', 'D', 'E']` / `[32, 33, 34, 35, 36]`
- **Resolution**: `min_pixels=65536`, `max_pixels=1048576`
- **Calibration Temp T (fit on KONIQ)**: `1.8317`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.7800 | 0.8172 | 0.8204 | 0.3895 | 0.1676 | 0.1610 | 0.6514 | 0.6466 | 1.1786 | 0.2503 | 223.9 | 8.93 |
| KADID10K | 2000 | 0.6921 | 0.6862 | 0.7013 | 0.7878 | -0.0302 | -0.0708 | 0.4986 | 0.4737 | 1.6083 | 0.0947 | 126.5 | 8.60 |
