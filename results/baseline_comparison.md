# Vanilla Jev-IQA Baselines Comparison

## 1. Core IQA Generalization (SRCC / PLCC_4p)

| Experiment | KONIQ SRCC | KONIQ PLCC_4p | LIVE-WILD SRCC | LIVE-WILD PLCC_4p | AGIQA3K SRCC | AGIQA3K PLCC_4p | KADID10K SRCC | KADID10K PLCC_4p | Avg SRCC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_qwen35_4b_zs` | 0.7864 | 0.8222 | 0.7973 | 0.8331 | 0.7641 | 0.8376 | 0.7001 | 0.7088 | **0.7620** |
| `B1_singvl_s1_4b_zs` | 0.8798 | 0.9040 | 0.8392 | 0.8760 | 0.8317 | 0.8805 | 0.7885 | 0.7954 | **0.8348** |
| `B0p_qwen25vl_7b_zs` | 0.6890 | 0.7712 | 0.7476 | 0.8009 | 0.7547 | 0.8270 | 0.5821 | 0.6286 | **0.6933** |
| `B2_qwen35_4b_lora_koniq` | 0.9298 | 0.9454 | 0.8732 | 0.9062 | 0.7621 | 0.8211 | 0.7084 | 0.7158 | **0.8184** |
| `B3_singvl_s1_4b_lora_koniq` | 0.9320 | 0.9477 | 0.8721 | 0.9044 | 0.7851 | 0.8349 | 0.7317 | 0.7380 | **0.8302** |

## 2. Calibration, Uncertainty & Efficiency (KONIQ / LIVE-WILD)

| Experiment | KONIQ RMSE | KONIQ Err-Var SRCC | KONIQ AUROC(Var) | KONIQ TS-NLL | KONIQ TS-ECE | LIVE-W Err-Var SRCC | LIVE-W AUROC(Var) | ms/img (KONIQ) | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_qwen35_4b_zs` | 0.3878 | 0.1471 | 0.6374 | 1.1723 | 0.2443 | 0.0945 | 0.5908 | 179.9 | 8.90 |
| `B1_singvl_s1_4b_zs` | 0.2912 | 0.2216 | 0.6633 | 0.9194 | 0.2278 | 0.2474 | 0.6763 | 182.8 | 8.90 |
| `B0p_qwen25vl_7b_zs` | 0.4337 | 0.1008 | 0.6209 | 0.9756 | 0.2128 | 0.1389 | 0.6259 | 385.1 | 15.66 |
| `B2_qwen35_4b_lora_koniq` | 0.2220 | 0.1840 | 0.6422 | 0.7809 | 0.3721 | 0.2494 | 0.6801 | 181.2 | 8.90 |
| `B3_singvl_s1_4b_lora_koniq` | 0.2174 | 0.1857 | 0.6290 | 0.7834 | 0.3750 | 0.2382 | 0.6853 | 182.2 | 8.90 |

## 3. Option-Order Bias Probe (LIVE-WILD Forward vs Reverse)

| Experiment | SRCC_fwd | SRCC_rev | Delta_SRCC | Mean \|s_fwd - s_rev\| | Fwd-Rev SRCC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `B0_qwen35_4b_zs` | 0.7973 | 0.8090 | +0.0117 | 0.2589 | 0.9750 |
| `B1_singvl_s1_4b_zs` | 0.8392 | 0.8426 | +0.0034 | 0.0338 | 0.9992 |
| `B0p_qwen25vl_7b_zs` | 0.7476 | 0.7594 | +0.0118 | 0.1177 | 0.9930 |
| `B2_qwen35_4b_lora_koniq` | 0.8732 | 0.8713 | -0.0020 | 0.1054 | 0.9967 |
| `B3_singvl_s1_4b_lora_koniq` | 0.8721 | 0.8719 | -0.0002 | 0.0662 | 0.9994 |
