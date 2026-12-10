# Evaluation Summary: `D2_0a_B1_native_res`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`, prompt_style=`singvl_s1`, prefix_bidir=`True`)
- **LoRA Adapter**: `None (Zero-shot)` (extra_trainable=`0`)
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=65536`, `max_pixels=1048576`
- **Calibration Temp T (fit on KONIQ)**: `1.2013`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.8853 | 0.9075 | 0.9076 | 0.2860 | 0.2181 | 0.2216 | 0.6650 | 0.6675 | 0.9425 | 0.2035 | 226.8 | 8.93 |
| KADID10K | 2000 | 0.7846 | 0.7610 | 0.7876 | 0.6810 | 0.0305 | 0.0006 | 0.5154 | 0.5001 | 1.4942 | 0.1359 | 127.7 | 8.60 |
