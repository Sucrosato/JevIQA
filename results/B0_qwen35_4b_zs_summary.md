# Evaluation Summary: `B0_qwen35_4b_zs`

- **Model**: `/data/langqingqian/scrst/data/models/Qwen3.5-4B` (family=`qwen3_5`)
- **LoRA Adapter**: `None (Zero-shot)`
- **Option Labels / IDs**: `['A', 'B', 'C', 'D', 'E']` / `[32, 33, 34, 35, 36]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `1.7850`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.7864 | 0.8192 | 0.8222 | 0.3878 | 0.1471 | 0.1457 | 0.6374 | 0.6361 | 1.1723 | 0.2443 | 179.9 | 8.90 |
| LIVE-WILD | 1162 | 0.7973 | 0.7946 | 0.8331 | 0.5045 | 0.0945 | 0.1183 | 0.5908 | 0.6042 | 1.2974 | 0.1741 | 130.4 | 8.66 |
| AGIQA3K | 2982 | 0.7641 | 0.8370 | 0.8376 | 0.4857 | 0.1485 | 0.1295 | 0.6231 | 0.6145 | 1.3702 | 0.0816 | 131.3 | 8.61 |
| KADID10K | 2000 | 0.7001 | 0.6934 | 0.7088 | 0.7795 | -0.0368 | -0.0794 | 0.5065 | 0.4732 | 1.5928 | 0.0984 | 129.2 | 8.61 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.7973 |
| SRCC_rev | 0.8090 |
| Delta_SRCC (rev - fwd) | +0.0117 |
| Mean \|s_fwd - s_rev\| | 0.2589 |
| Mean (s_fwd - s_rev) | +0.1639 |
| Fwd-Rev SRCC | 0.9750 |
