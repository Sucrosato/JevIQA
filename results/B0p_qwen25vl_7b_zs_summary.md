# Evaluation Summary: `B0p_qwen25vl_7b_zs`

- **Model**: `/data/langqingqian/flow/Qwen2.5-VL-7B-Instruct` (family=`qwen2_5_vl`)
- **LoRA Adapter**: `None (Zero-shot)`
- **Option Labels / IDs**: `['A', 'B', 'C', 'D', 'E']` / `[32, 33, 34, 35, 36]`
- **Resolution**: `min_pixels=200704`, `max_pixels=602112`
- **Calibration Temp T (fit on KONIQ)**: `2.5298`

## Multi-Dataset Performance

| Dataset | N | SRCC | PLCC_raw | PLCC_4p | RMSE_norm | Err-Var SRCC | Err-Ent SRCC | AUROC(Var) | AUROC(Ent) | TS-NLL | TS-ECE | ms/img | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KONIQ | 2010 | 0.6890 | 0.7711 | 0.7712 | 0.4337 | 0.1008 | 0.0964 | 0.6209 | 0.6165 | 0.9756 | 0.2128 | 385.1 | 15.66 |
| LIVE-WILD | 1162 | 0.7476 | 0.7943 | 0.8009 | 0.5461 | 0.1389 | 0.1342 | 0.6259 | 0.6223 | 1.1255 | 0.1586 | 211.9 | 15.65 |
| AGIQA3K | 2982 | 0.7547 | 0.8221 | 0.8270 | 0.4998 | 0.0781 | 0.0885 | 0.5742 | 0.5806 | 1.1566 | 0.1714 | 211.7 | 15.57 |
| KADID10K | 2000 | 0.5821 | 0.5840 | 0.6286 | 0.8595 | -0.2277 | -0.2266 | 0.3878 | 0.3852 | 1.5434 | 0.1925 | 171.8 | 15.56 |

## Order-Bias Probe (LIVE-WILD Forward vs Reverse)

| Metric | Value |
| :--- | ---: |
| SRCC_fwd | 0.7476 |
| SRCC_rev | 0.7594 |
| Delta_SRCC (rev - fwd) | +0.0118 |
| Mean \|s_fwd - s_rev\| | 0.1177 |
| Mean (s_fwd - s_rev) | -0.1080 |
| Fwd-Rev SRCC | 0.9930 |
