# Evaluation Summary: `D2_0a_B3_native_res`

- **Model**: `/data/langqingqian/scrst/data/models/SingVL_S1_4B` (family=`singvl_s1`, prompt_style=`singvl_s1`, prefix_bidir=`True`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/B3_singvl_s1_4b_lora_koniq/best_lora` (extra_trainable=`0`)
- **Option Labels / IDs**: `['AA', 'AB', 'AC', 'AD', 'AE']` / `[5840, 1803, 1646, 1745, 13276]`
- **Resolution**: `min_pixels=65536`, `max_pixels=1048576`
- **Calibration Temp T (fit on KONIQ)**: `1.3231`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9311 | 0.9467 | 0.9468 | 0.2191 | 0.1701 | 0.1709 | 0.6160 | 0.6174 | 0.7954 | 0.3771 | 227.2 | 8.93 |
| KADID10K | 2000 | 0.7251 | 0.7141 | 0.7312 | 0.7539 | 0.0211 | 0.0273 | 0.5084 | 0.5105 | 1.4383 | 0.0479 | 128.2 | 8.60 |
