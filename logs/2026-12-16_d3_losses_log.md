# Direction 3 Experiment Log (2026-12-16)

- **Code commit**: `ea67eea` (`feat(d3): add ordinal squared EMD, variance-aware Thurstone fidelity, and batch PLCC losses`)
- **Hardware**: `2 × RTX 3090` (GPUs `2, 5`), `bs/gpu = 4`, `grad_accum = 4`, `global_bs = 32`, `3 epochs`

## 1. Smoke Test (`_smoke_D3`)
- Command: `torchrun --nproc_per_node=2 src/train_lora.py --exp-name _smoke_D3 ... --max-steps 2 --per-device-batch-size 4 --grad-accum-steps 4 --lambda-emd 1.0 --lambda-fid 0.5 --lambda-plcc 0.25`
- Result: Passed in `0.91 min`; `peak_vram = 11.30 GB`; no DDP `all_gather` deadlock under `no_sync()`; finite loss/grad norms (`loss: 0.5875 -> 0.4311`, `gnorm: 19.18 -> 16.53`). Cleaned up `outputs/_smoke_D3`.

## 2. `D3-V1` (`D3_V1_qwen35_emd_fid_plcc_e3`)
- Command: `bash scripts/run_d3_losses.sh D3-V1 2,5 3 4`
- Duration: `2h 47m 23s` (training `~138m` + 4-dataset & rev eval `~29m`)
- Epoch trajectory (KONIQ val):
  - E1 (`46.2m`): `SRCC=0.9318 | PLCC_4p=0.9433 | RMSE=0.2261 | Err-Var=0.1821`
  - E2 (`45.9m`): `SRCC=0.9385 | PLCC_4p=0.9519 | RMSE=0.2087 | Err-Var=0.1726`
  - E3 (`45.9m`): `SRCC=0.9399 | PLCC_4p=0.9532 | RMSE=0.2059 | Err-Var=0.1781` (best)
- Final 4-dataset eval: `KONIQ 0.9400 / 0.9532`, `LIVE-W 0.8877 (rev 0.8897)`, `AGIQA3K 0.7556`, `KADID 0.7255`, `Avg 0.8272`, `LIVE-W Err-Var 0.2744 / AUROC 0.6929`, `OrderBias 0.0233`.
- Clean log: [D3_V1_clean.log](file:///data/langqingqian/scrst/jeviqa/logs/2026-12-16_d3_losses_runs/D3_V1_clean.log)

## 3. `D3-S1` (`D3_S1_singvl_emd_fid_plcc_e3` + `_wise0p50`)
- Command: `bash scripts/run_d3_losses.sh D3-S1 2,5 3 4`
- Duration: `3h 08m 11s` (training `~144m` + 2 full 4-dataset evals `~44m`)
- Epoch trajectory (KONIQ val):
  - E1 (`48.2m`): `SRCC=0.9330 | PLCC_4p=0.9464 | RMSE=0.2200 | Err-Var=0.2000`
  - E2 (`47.7m`): `SRCC=0.9402 | PLCC_4p=0.9540 | RMSE=0.2042 | Err-Var=0.1671`
  - E3 (`47.7m`): `SRCC=0.9404 | PLCC_4p=0.9545 | RMSE=0.2032 | Err-Var=0.1672` (best)
- Final eval (`alpha=1.0`): `KONIQ 0.9408 / 0.9545`, `LIVE-W 0.8852`, `AGIQA3K 0.7811`, `KADID 0.7394`, `Avg 0.8366`, `LIVE-W Err-Var 0.2747 / AUROC 0.6907`, `AGIQA3K Err-Var 0.2185 / AUROC(Ent) 0.6590`, `OrderBias 0.0140`.
- Final eval (`WiSE-FT alpha=0.50`): `KONIQ 0.9268`, `LIVE-W 0.8716`, `AGIQA3K 0.8113`, `KADID 0.7699`, `Avg 0.8449`, `KONIQ AUROC(Var) 0.6420`, `OrderBias 0.0181`.
- Clean log: [D3_S1_clean.log](file:///data/langqingqian/scrst/jeviqa/logs/2026-12-16_d3_losses_runs/D3_S1_clean.log)

## 4. `D3-S2` (`D3_S2_singvl_best_synthesis_e3` + `_wise0p50`)
- Command: `bash scripts/run_d3_losses.sh D3-S2 2,5 3 4` (`Anchor-KL 0.20 + L2-SP 1e-4 + EMD 0.5 + Fidelity 0.5 + Order-Aug 0.5`, no PLCC)
- Duration: `3h 08m 22s`
- Epoch trajectory (KONIQ val):
  - E1 (`48.1m`): `SRCC=0.9315 | PLCC_4p=0.9451 | RMSE=0.2227 | Err-Var=0.2055`
  - E2 (`47.8m`): `SRCC=0.9381 | PLCC_4p=0.9525 | RMSE=0.2075 | Err-Var=0.1700`
  - E3 (`47.7m`): `SRCC=0.9394 | PLCC_4p=0.9538 | RMSE=0.2048 | Err-Var=0.1721` (best)
- Final eval (`alpha=1.0`): `KONIQ 0.9391 / 0.9536`, `LIVE-W 0.8851`, `AGIQA3K 0.7918`, `KADID 0.7486`, **`Avg 0.8412`** (new single-checkpoint peak!), `KONIQ TS-NLL 0.7520`, `KONIQ AUROC(Var) 0.6351`, `OrderBias 0.0146` (signed `-0.0004`).
- Final eval (`WiSE-FT alpha=0.50`): `KONIQ 0.9237`, `LIVE-W 0.8709`, `AGIQA3K 0.8159`, `KADID 0.7719`, **`Avg 0.8456`**, **`KONIQ AUROC(Var) 0.6430`**, **`LIVE-W AUROC(Var/Ent) 0.6967 / 0.6972`** (all-time best!), `OrderBias 0.0185`.
- Clean log: [D3_S2_clean.log](file:///data/langqingqian/scrst/jeviqa/logs/2026-12-16_d3_losses_runs/D3_S2_clean.log)

## 5. `D3-V2` (`D3_V2_qwen35_best_synthesis_e3`)
- Command: `bash scripts/run_d3_losses.sh D3-V2 2,5 3 4` (`Qwen3.5-4B` + `Anchor-KL 0.20 + L2-SP 1e-4 + EMD 0.5 + Fidelity 0.5 + Order-Aug 0.5`, no PLCC)
- Duration: `2h 51m 31s`
- Epoch trajectory (KONIQ val):
  - E1 (`47.7m`): `SRCC=0.9295 | PLCC_4p=0.9408 | RMSE=0.2309 | Err-Var=0.1858`
  - E2 (`47.1m`): `SRCC=0.9343 | PLCC_4p=0.9476 | RMSE=0.2175 | Err-Var=0.1843`
  - E3 (`47.2m`): `SRCC=0.9367 | PLCC_4p=0.9501 | RMSE=0.2124 | Err-Var=0.1736` (best)
- Final eval (`alpha=1.0`): `KONIQ 0.9364 / 0.9500`, `LIVE-W 0.8848 (rev 0.8873)`, **`AGIQA3K 0.7735`**, **`KADID 0.7359`**, **`Avg 0.8327`** (new pure open-source `Qwen3.5-4B` record!), **`KONIQ TS-NLL 0.7450`** (all-time best calibration NLL!), `OrderBias 0.0390`.
- Clean log: [D3_V2_clean.log](file:///data/langqingqian/scrst/jeviqa/logs/2026-12-16_d3_losses_runs/D3_V2_clean.log)

## 6. `D3-S2 (5-Epoch Horizon Ablation)` (`D3_S2_singvl_best_synthesis_e5` + `_wise0p50`)
- Command: `bash scripts/run_d3_losses.sh D3-S2 2,5 5 4`
- Duration: `4h 55m 08s`
- Epoch trajectory (KONIQ val): E1 `0.9330` → E2 `0.9392` → **E3 `0.9404` (best)** → E4 `0.9388` → E5 `0.9378` (confirms E3 is optimal stopping point, while the flatter 5-epoch cosine LR schedule yields a strictly stronger E3 checkpoint!).
- Final eval (`alpha=1.0`): `KONIQ 0.9400 / 0.9541`, **`LIVE-W 0.8879`** (all-time single-view high!), **`AGIQA3K 0.7943`** (all-time trained high!), `KADID 0.7456`, **`Avg 0.8420`** (new single-weight record!), `KONIQ TS-NLL 0.7500`, `OrderBias 0.0142` (`Delta_SRCC = -0.0001`).
- Final eval (`WiSE-FT alpha=0.50`): `KONIQ 0.9253`, `LIVE-W 0.8733`, `AGIQA3K 0.8180`, `KADID 0.7738`, **`Avg 0.8476`** (new all-time single-view record across all 30 runs!), `KONIQ Err-Var SRCC 0.1964`, `OrderBias 0.0171` (`Delta_SRCC = +0.0000`).
- Clean log: [D3_S2_e5_clean.log](file:///data/langqingqian/scrst/jeviqa/logs/2026-12-16_d3_losses_runs/D3_S2_e5_clean.log)
