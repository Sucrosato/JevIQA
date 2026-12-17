# Evaluation Summary: `QA_qalign_qwen35_koniq_e3`

- **Model**: `/data/langqingqian/scrst/data/models/Qwen3.5-4B` (family=`qwen3_5`, prompt_style=`qalign_deqa_level_words`)
- **LoRA Adapter**: `/data/langqingqian/scrst/jeviqa/outputs/QA_qalign_qwen35_koniq_e3/best_lora` (extra_trainable=`6`)
- **Level Words / IDs**: `[' bad', ' poor', ' fair', ' good', ' excellent']` / `[3743, 7604, 6415, 1603, 8800]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `3.9347`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.9262 | 0.9337 | 0.9340 | 0.2433 | 0.0325 | 0.0393 | 0.5240 | 0.5279 | 0.8478 | 0.2005 | 371.9 | 8.90 |
| LIVE-WILD | 1162 | 0.8698 | 0.8979 | 0.8995 | 0.3986 | 0.1008 | 0.1102 | 0.5864 | 0.5898 | 0.9228 | 0.2049 | 247.1 | 8.66 |
| AGIQA3K | 2982 | 0.7440 | 0.7995 | 0.8035 | 0.5293 | 0.1001 | 0.1047 | 0.5763 | 0.5798 | 1.1110 | 0.1069 | 247.1 | 8.61 |
| KADID10K | 2000 | 0.7102 | 0.6870 | 0.7086 | 0.7798 | -0.1523 | -0.1476 | 0.3754 | 0.3752 | 1.4221 | 0.0499 | 221.7 | 8.60 |
