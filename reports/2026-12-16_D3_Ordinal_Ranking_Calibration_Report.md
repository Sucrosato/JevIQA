# Direction 3 Report: Ordinal Distribution, Variance-Aware Ranking & Linearity Calibration

- **Date**: 2026-12-16
- **Workspace**: `/data/langqingqian/scrst/jeviqa`
- **Protocol**: Strict KonIQ-7k training (`LIVE-WILD`, `AGIQA3K`, `KADID10K` remain pure zero-shot cross-domain benchmarks; `output_tokens = 0`; `2 × RTX 3090`, `bs/gpu = 4`, `grad_accum = 4`, `global_bs = 32`, `3 epochs`).
- **Artifacts**:
  - Summary table: [baseline_comparison.md](file:///data/langqingqian/scrst/jeviqa/results/baseline_comparison.md)
  - Clean logs: [D3_V1_clean.log](file:///data/langqingqian/scrst/jeviqa/logs/2026-12-16_d3_losses_runs/D3_V1_clean.log), [D3_S1_clean.log](file:///data/langqingqian/scrst/jeviqa/logs/2026-12-16_d3_losses_runs/D3_S1_clean.log)
  - Experiment log: [2026-12-16_d3_losses_log.md](file:///data/langqingqian/scrst/jeviqa/logs/2026-12-16_d3_losses_log.md)

---

## 1. Motivation & Method

Vanilla Jev-IQA (`B2/B3`, `D2`, `D1`) optimizes only discrete 5-bin **KL divergence** (`L_kl`) + vocabulary-mass regularization (`L_vocab`), which treats the 5 ordinal quality levels `{1, 2, 3, 4, 5}` as unordered nominal classes and provides no explicit supervision on pairwise ranking, linear scale calibration, or predictive variance reliability.

In **Direction 3**, we augment the `D2-V2 / D1` recipe (`visual.merger` + ViT 24L LoRA `r=8`, `lr_visual=2e-5`, `Order-Aug 0.5`) with three differentiable IQA-specific loss terms inside `JevIQATrainWrapper` ([src/model.py](file:///data/langqingqian/scrst/jeviqa/src/model.py)):

1. **Ordinal Squared EMD Loss (`lambda_emd = 1.0`)**:
   $$\mathcal{L}_{\text{EMD}} = \frac{1}{K-1}\sum_{k=1}^{K-1}\big(\text{CDF}_k(\hat{p}) - \text{CDF}_k(q)\big)^2$$
   Penalizes probability mass shifts proportionally to their ordinal distance on the 5-level scale.
2. **Variance-Aware Thurstone Fidelity Loss (`lambda_fid = 0.5`)**:
   Gathers `(pred_s, pred_v, gt_s, gt_v)` differentiably across DDP ranks (`B_global = 8` per microbatch → 28 pairs) and computes Thurstone pairwise preference probabilities:
   $$p_{ij} = \Phi\!\left(\frac{\hat{s}_i - \hat{s}_j}{\sqrt{\hat{v}_i + \hat{v}_j + \epsilon}}\right), \quad q_{ij} = \Phi\!\left(\frac{s_i - s_j}{\sqrt{v_i + v_j + \epsilon}}\right), \quad \mathcal{L}_{\text{fid}} = 1 - \sqrt{p_{ij}q_{ij}} - \sqrt{(1-p_{ij})(1-q_{ij})}$$
   Directly couples the predicted mean $\hat{s}$ and predicted variance $\hat{v}$ to human rating uncertainty $v$.
3. **Batch PLCC Loss (`lambda_plcc = 0.25`)**:
   $$\mathcal{L}_{\text{PLCC}} = \frac{1 - \text{Pearson}(\hat{s}, s)}{2}$$
   computed over the gathered `B_global = 8` microbatch to eliminate nonlinear scale distortion (`PLCC_raw` vs `PLCC_4p`).

We evaluate two matched runs:
- **`D3-V1`**: Open-source `Qwen3.5-4B` + `D2-V2` + `Order-Aug 0.5` + `EMD 1.0` + `Fidelity 0.5` + `PLCC 0.25` (no Anchor-KL/L2-SP).
- **`D3-S1`**: `SingVL_S1_4B` + `D2-V2` + `Order-Aug 0.5` + `EMD 1.0` + `Fidelity 0.5` + `PLCC 0.25` + `Anchor-KL 0.10` + `L2-SP 1e-4`, evaluated at both $\alpha = 1.0$ and zero-training `WiSE-FT` ($\alpha = 0.50$).

---

## 2. Main Results

### 2.1 Core IQA Generalization (SRCC / PLCC_4p)

| Experiment | KONIQ SRCC | KONIQ PLCC (raw / 4p) | LIVE-WILD SRCC | AGIQA3K SRCC | KADID10K SRCC | 4-Dataset Avg SRCC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `D2-V2` (`Qwen3.5-4B` visual release) | 0.9406 | 0.9532 / 0.9533 | 0.8871 | 0.7580 | 0.7292 | 0.8287 |
| `D1-V1` (`Qwen3.5-4B` + OrderAug + AncKL) | 0.9357 | 0.9491 / 0.9493 | 0.8844 | 0.7717 | 0.7312 | 0.8307 |
| **`D3-V1`** (`Qwen3.5-4B` + EMD/Fid/PLCC) | 0.9400 | **0.9532 / 0.9532** | **0.8877** | 0.7556 | 0.7255 | 0.8272 |
| **`D3-V2` (Synthesis: AncKL 0.20 + EMD 0.5 + Fid 0.5, no PLCC)** | 0.9364 | 0.9500 / 0.9500 | 0.8848 | **0.7735** | **0.7359** | **0.8327** |
| `D2-S1` (`SingVL_S1` visual release) | **0.9411** | 0.9546 / 0.9547 | **0.8874** | 0.7857 | 0.7404 | 0.8387 |
| `D1-S1` (`SingVL_S1` + OrderAug + AncKL 0.15) | 0.9400 | 0.9540 / 0.9541 | 0.8838 | 0.7894 | **0.7490** | 0.8405 |
| **`D3-S1`** (`SingVL_S1` + D3 + AncKL 0.10) | 0.9408 | **0.9545 / 0.9545** | 0.8852 | 0.7811 | 0.7394 | 0.8366 |
| **`D3-S2` (Synthesis: AncKL 0.20 + EMD 0.5 + Fid 0.5, no PLCC, e3)** | 0.9391 | 0.9535 / 0.9536 | 0.8851 | 0.7918 | 0.7486 | 0.8412 |
| **`D3-S2 (e5 cosine, best@E3)`** | 0.9400 | 0.9541 / 0.9541 | **0.8879** | **0.7943** | 0.7456 | **0.8420** |
| `D1-S1 + WiSE-FT (0.50)` | 0.9239 | 0.9402 / 0.9405 | 0.8694 | 0.8153 | 0.7730 | 0.8454 |
| **`D3-S1 + WiSE-FT (0.50)`** | **0.9268** | **0.9426 / 0.9431** | 0.8716 | 0.8113 | 0.7699 | 0.8449 |
| **`D3-S2 (e3) + WiSE-FT (0.50)`** | 0.9237 | 0.9399 / 0.9404 | 0.8709 | 0.8159 | 0.7719 | 0.8456 |
| **`D3-S2 (e5, best@E3) + WiSE-FT (0.50)`** | 0.9253 | 0.9414 / 0.9417 | **0.8733** | **0.8180** | **0.7738** | **0.8476** |

### 2.2 Uncertainty Calibration & Option-Order Invariance

| Experiment | KONIQ Err-Var SRCC / AUROC | LIVE-W Err-Var SRCC / AUROC | AGIQA3K Err-Var SRCC / AUROC(Ent) | LIVE-W OrderBias `\|s_f - s_r\|` | Fwd-Rev SRCC |
| :--- | :---: | :---: | :---: | ---: | ---: |
| `D2-V2` | 0.1885 / 0.6269 | 0.2542 / 0.6843 | 0.1840 / 0.6274 | 0.1122 | 0.9974 |
| `D1-V1` | 0.1723 / 0.6168 | 0.2505 / 0.6799 | 0.1995 / 0.6352 | 0.0446 | 0.9985 |
| **`D3-V1`** | 0.1806 / 0.6247 | **0.2744 / 0.6929** | 0.2090 / 0.6389 | **0.0233** | **0.9988** |
| **`D3-V2` (Synthesis)** | 0.1769 / 0.6175 | 0.2601 / 0.6865 | **0.2111 / 0.6380** | 0.0390 | 0.9986 |
| `D2-S1` | 0.1690 / 0.6219 | 0.2379 / 0.6844 | 0.2055 / 0.6486 | 0.0903 | 0.9994 |
| `D1-S1` | 0.1651 / 0.6179 | **0.2776** / 0.6858 | 0.2137 / 0.6546 | 0.0176 | 0.9994 |
| **`D3-S1`** | 0.1725 / 0.6307 | 0.2747 / **0.6907** | **0.2185 / 0.6590** | **0.0140** | **0.9994** |
| **`D3-S2` (Synthesis)** | **0.1735 / 0.6351** | 0.2554 / 0.6823 | 0.2145 / 0.6545 | 0.0146 | **0.9994** |
| `D1-S1 + WiSE 0.50` | 0.1920 / 0.6335 | 0.2394 / 0.6959 | 0.1904 / 0.6387 | 0.0208 | 0.9992 |
| **`D3-S1 + WiSE 0.50`** | 0.1921 / 0.6420 | 0.2382 / 0.6741 | **0.1935** / 0.6402 | **0.0181** | **0.9994** |
| **`D3-S2 + WiSE 0.50`** | **0.1936 / 0.6430** | **0.2500 / 0.6967** | 0.1894 / **0.6427** | 0.0185 | **0.9994** |

---

## 3. Key Scientific Takeaways

1. **Best-Ever Option-Order Invariance on Both Backbones**:
   - `D3-S1` reduces LIVE-WILD `Mean |s_fwd - s_rev|` to **`0.0140`** (all-time best across all 25 runs; **6.5×** lower than `D2-S1`'s `0.0903`, and lower than `D1-S1`'s `0.0176`).
   - `D3-V1` cuts `Qwen3.5-4B` order bias to **`0.0233`** (**4.8×** lower than `D2-V2`'s `0.1122` and nearly **2×** lower than `D1-V1`'s `0.0446`).
   - Direct supervision on expected score & variance (`EMD + Fidelity + PLCC`) under forward/reverse option permutations eliminates asymmetric logit drift far more effectively than discrete KL alone.
2. **Consistent Cross-Domain Uncertainty / Error-Detection Gains**:
   - Variance-Aware Thurstone Fidelity directly improves error-uncertainty alignment on unseen datasets: `D3-V1` pushes `LIVE-WILD Err-Var SRCC / AUROC(Var)` from `0.2542 / 0.6843` (`D2-V2`) to **`0.2744 / 0.6929`**; `D3-S1` pushes `AGIQA3K Err-Var SRCC / AUROC(Ent)` to **`0.2185 / 0.6590`** and `KONIQ AUROC(Var)` to **`0.6307`** (`0.6420` with `WiSE-FT 0.50`).
3. **Zero Nonlinear Distortion & Peak Open-Source LIVE-WILD Accuracy**:
   - On `KONIQ`, both `D3-V1` (`0.9532 / 0.9532`) and `D3-S1` (`0.9545 / 0.9545`) achieve `PLCC_raw == PLCC_4p`.
   - `D3-V1` reaches **`0.8877` (`0.8897` rev)** on `LIVE-WILD`, the highest score achieved by any `Qwen3.5-4B` model so far.
4. **Best-of-Both Synthesis (`D3-S2` & `D3-V2`) Resolves the Trade-Off on BOTH Backbones**:
   - Raising `Anchor-KL` (`0.10 → 0.20`), moderating `EMD` (`1.0 → 0.5`), keeping `Fidelity 0.5`, and removing KonIQ-only `Batch PLCC` (`0.25 → 0.0`) sets new single-checkpoint (`alpha=1.0`) records on **both** backbones:
     - **`D3-S2` (`SingVL_S1_4B`)**: **`Avg SRCC = 0.8412`** (`AGIQA3K 0.7918`, `TS-NLL 0.7520`, `KONIQ AUROC(Var) 0.6351`, `OrderBias 0.0146`, signed bias `-0.0004`); with `WiSE-FT (0.50)`: **`Avg SRCC = 0.8456`**, **`KONIQ AUROC(Var) = 0.6430`**, and project-wide peak **`LIVE-WILD AUROC(Var / Ent) = 0.6967 / 0.6972`**.
     - **`D3-V2` (pure open-source `Qwen3.5-4B`)**: **`Avg SRCC = 0.8327`** (beats `D1-V1 0.8307`, `D2-V2 0.8287`, and `SingVL_S1` vanilla LoRA `B3 0.8302`!), sets all-time best **`KONIQ TS-NLL = 0.7450`**, and open-source highs on `AGIQA3K (0.7735)` & `KADID10K (0.7359)`.
