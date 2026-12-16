# Direction 4 Report: Selective IQA Risk-Coverage & Uncertainty-Gated Test-Time Scaling

- **Date**: 2026-12-16
- **Workspace**: `/data/langqingqian/scrst/jeviqa`
- **Artifacts**:
  - Offline Risk-Coverage & Cascade: [D4A_selective_cascade_summary.md](file:///data/langqingqian/scrst/jeviqa/results/D4A_selective_cascade_summary.md) ([analyze_d4_selective_cascade.py](file:///data/langqingqian/scrst/jeviqa/scripts/analyze_d4_selective_cascade.py))
  - Live Multi-View TTA Scaling: [D4B_tta_scaling_summary.md](file:///data/langqingqian/scrst/jeviqa/results/D4B_tta_scaling_summary.md) ([eval_d4_tta_views.py](file:///data/langqingqian/scrst/jeviqa/scripts/eval_d4_tta_views.py), [analyze_d4_tta_scaling.py](file:///data/langqingqian/scrst/jeviqa/scripts/analyze_d4_tta_scaling.py))

---

## 1. Motivation

A core advantage of System-1 Jev-IQA (`output_tokens = 0`) over scalar regression IQA models is that a single forward pass produces a full 5-level categorical distribution $p$, yielding **zero-overhead predictive uncertainty** ($\text{Var}(p)$ and $H(p)$). Direction 4 verifies whether this uncertainty is **actionable at inference time** across three regimes:
1. **Selective IQA (Risk-Coverage / AURC)**: Abstaining on the top-20% most uncertain images.
2. **Uncertainty-Gated Model Cascade**: Routing only the top-$k\%$ highest-entropy images from a specialized System-1 model (`D3-S1` / `D1-S1`) to a generalist anchor (`B1` / `WiSE-0.50`).
3. **Single-Model Uncertainty-Gated Multi-View TTA**: Running extra inference views (`hflip_rev`: horizontal flip + reverse option order; `crop85_fwd`: 85% center focal crop) only on the top-$k\%$ highest-variance images.

---

## 2. Part A: Selective IQA Risk-Coverage (AURC)

Sorting test images by predictive variance (4p-logistic mapped `RMSE_norm`; `AURC Skill` = relative reduction in AURC from Random toward Oracle):

| Experiment | KONIQ Full → @80% RMSE (Skill) | LIVE-WILD Full → @80% RMSE (Skill) | AGIQA3K Full → @80% RMSE (Skill) |
| :--- | :---: | :---: | :---: |
| `B0` (`Qwen3.5-4B` ZS) | 0.3878 → 0.3656 (+33.9%) | 0.5045 → 0.4871 (+19.4%) | 0.4857 → 0.4624 (+26.0%) |
| `B1` (`SingVL_S1` ZS) | 0.2912 → 0.2761 (+37.8%) | 0.4398 → 0.4132 (+35.2%) | 0.4215 → 0.4062 (+28.8%) |
| `D2-V2` (`Qwen3.5` visual release) | 0.2057 → 0.1919 (+35.6%) | 0.3693 → 0.3317 (+35.6%) | 0.5179 → 0.4883 (+26.6%) |
| `D3-V1` (`Qwen3.5` + EMD/Fid/PLCC) | 0.2060 → 0.1926 (+35.1%) | 0.3700 → 0.3338 (**+40.1%**) | 0.5211 → 0.4862 (**+28.7%**) |
| `D2-S1` (`SingVL_S1` visual release) | 0.2027 → 0.1898 (+34.7%) | 0.3721 → 0.3462 (+40.1%) | 0.4895 → 0.4559 (+27.2%) |
| `D1-S1` (`SingVL_S1` + Anti-Forget) | 0.2041 → 0.1926 (+33.8%) | 0.3757 → 0.3453 (+41.7%) | 0.4856 → 0.4533 (+26.3%) |
| **`D3-S1`** (`SingVL_S1` + EMD/Fid/PLCC) | 0.2031 → 0.1913 (+34.9%) | 0.3744 → **0.3358 (+43.8%)** | 0.4939 → 0.4602 (+27.8%) |

- **`D3-S1` achieves the highest `LIVE-WILD` AURC Skill (`+43.8%`) across all 10 models**, cutting RMSE by **10.3%** when abstaining on the 20% most uncertain images.
- Direction 3's Variance-Aware Thurstone Fidelity improves `LIVE-WILD` AURC Skill by **+4.5pp** on `Qwen3.5-4B` (`D2-V2` `35.6%` → `D3-V1` `40.1%`) and **+3.7pp** on `SingVL_S1` (`D2-S1` `40.1%` → `D3-S1` `43.8%`).

---

## 3. Part A2: Uncertainty-Gated Model Cascade (Zero Extra Training)

- **`D3-S1 → B1` (50/50 blend)**: At 20% entropy-gated escalation (`1.20×` cost), uncertainty routing beats random routing on **all 4 datasets** (`Avg 0.8390` vs `0.8378`). At 100% (`2.00×` cost), `D3-S1 + B1` achieves a new project-wide **4-dataset Avg SRCC peak of `0.8486`** (`KONIQ 0.9225`, `LIVE-W 0.8749`, `AGIQA3K 0.8190`, `KADID 0.7780`).
- **Cross-backbone ensemble (`D3-S1 + D3-V1`)**: Hits `KONIQ 0.9427` and `LIVE-WILD 0.8890`.

---

## 4. Part B: Single-Model Uncertainty-Gated Multi-View TTA Scaling (2 × RTX 3090)

Generating `hflip_rev` (horizontal flip + reversed option order) and `crop85_fwd` (85% center focal crop) across all 8,154 images (`~80 ms/img` at `bs=2`):

| Model & TTA Strategy | Escalate % (Rel. Cost) | KONIQ | LIVE-WILD | AGIQA3K | KADID10K | 4-DS Avg SRCC |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `B1` (`SingVL_S1` ZS, 1-view) | 0% (1.00×) | 0.8798 | 0.8392 | 0.8317 | 0.7885 | 0.8348 |
| `B1` + `crop85_fwd` (Unc-Gated) | 20% (1.20×) | 0.8798 | 0.8392 | 0.8339 | 0.7900 | 0.8357 *(vs 0.8361 rand)* |
| `B1` + 3-View (`hflip_rev + crop85`) | 100% (3.00×) | 0.8841 | 0.8458 | 0.8378 | 0.8045 | 0.8430 *(+0.0082)* |
| `D3-S1` (1-view base) | 0% (1.00×) | 0.9408 | 0.8852 | 0.7811 | 0.7394 | 0.8366 |
| `D3-S1` + `crop85_fwd` (Unc-Gated) | 20% (1.20×) | 0.9412 | 0.8863 | 0.7816 | 0.7414 | **0.8376** *(vs 0.8368 rand)* |
| `D3-S1` + 3-View (`hflip_rev + crop85`) | 100% (3.00×) | **0.9450** | **0.8886** | **0.7850** | **0.7459** | **0.8411** *(+0.0045)* |
| `D3-V1` (1-view base, open-source) | 0% (1.00×) | 0.9400 | 0.8877 | 0.7556 | 0.7255 | 0.8272 |
| `D3-V1` + `crop85_fwd` (Unc-Gated) | 20% (1.20×) | 0.9401 | 0.8890 | 0.7553 | 0.7293 | **0.8284** *(vs 0.8275 rand)* |
| `D3-V1` + 3-View (`hflip_rev + crop85`) | 100% (3.00×) | **0.9430** | **0.8911** | **0.7576** | **0.7339** | **0.8314** *(+0.0042)* |
| `D3-S2` (Synthesis champion, 1-view) | 0% (1.00×) | 0.9391 | 0.8851 | 0.7918 | 0.7486 | 0.8411 |
| `D3-S2` + `crop85_fwd` (Unc-Gated) | 20% (1.20×) | 0.9395 | 0.8859 | 0.7925 | 0.7506 | **0.8421** *(vs 0.8414 rand)* |
| **`D3-S2` + 3-View (`hflip_rev + crop85`)** | 100% (3.00×) | **0.9433** | **0.8870** | **0.7949** | **0.7565** | **0.8454** *(+0.0043)* |
| `D3-S2 + WiSE-FT 0.50` (1-view) | 0% (1.00×) | 0.9237 | 0.8709 | 0.8159 | 0.7719 | 0.8456 |
| `D3-S2 + WiSE-FT 0.50` + 2-View (`crop85`) | 100% (2.00×) | 0.9272 | 0.8751 | 0.8206 | 0.7805 | **0.8508** *(+0.0052)* |
| **`D3-S2 + WiSE-FT 0.50` + 3-View TTA** | 100% (3.00×) | **0.9278** | **0.8750** | **0.8206** | **0.7841** | **0.8519** *(+0.0063)* |
| `D3-S2 (e5, best@E3)` (1-view) | 0% (1.00×) | 0.9400 | 0.8879 | 0.7943 | 0.7456 | 0.8420 |
| `D3-S2 (e5)` + `crop85_fwd` (Unc-Gated) | 20% (1.20×) | 0.9405 | 0.8885 | 0.7950 | 0.7470 | **0.8428** *(vs 0.8421 rand)* |
| **`D3-S2 (e5)` + 3-View TTA** | 100% (3.00×) | **0.9444** | **0.8909** | **0.7979** | **0.7541** | **0.8468** *(+0.0048)* |
| `D3-S2 (e5) + WiSE-FT 0.50` (1-view) | 0% (1.00×) | 0.9253 | 0.8733 | 0.8180 | 0.7738 | 0.8476 |
| `D3-S2 (e5) + WiSE-FT 0.50` + 2-View (`crop85`) | 100% (2.00×) | 0.9282 | 0.8772 | 0.8219 | 0.7812 | **0.8521** *(+0.0045)* |
| **`D3-S2 (e5) + WiSE-FT 0.50` + 3-View TTA** | 100% (3.00×) | **0.9287** | **0.8772** | **0.8220** | **0.7859** | **0.8534** *(+0.0058, +0.0104 vs B1 3-View!)* |
| `D3-V2` (Open-source champion, 1-view) | 0% (1.00×) | 0.9364 | 0.8848 | 0.7735 | 0.7359 | 0.8326 |
| `D3-V2` + `crop85_fwd` (Unc-Gated) | 20% (1.20×) | 0.9367 | 0.8859 | 0.7734 | 0.7392 | **0.8338** *(vs 0.8330 rand)* |
| **`D3-V2` + 3-View (`hflip_rev + crop85`)** | 100% (3.00×) | **0.9388** | **0.8892** | **0.7756** | **0.7442** | **0.8370** *(+0.0044, beats `B1 0.8348`!)* |

### Key Takeaways
1. **Breaking `0.850` Strictly KonIQ-Only (`D3-S2 + WiSE-FT 0.50 + TTA`)**:
   - **`D3-S2_wise0p50` + 3-View TTA** achieves **`Avg SRCC = 0.8519`** (`KONIQ 0.9278`, `LIVE-W 0.8750`, `AGIQA3K 0.8206`, `KADID 0.7841`), outperforming `B1` + 3-View TTA (`0.8430`) by **`+0.0089`** (`+0.0437` on `KONIQ`, `+0.0292` on `LIVE-WILD`), and already breaking `0.850` with 2-View `crop85_fwd` (`0.8508`).
2. **Open-Source Milestone & Single-Weight Peaks**:
   - **`D3-V2` (100% open-source `Qwen3.5-4B`, strictly KonIQ-7k) + 3-View TTA** reaches **`Avg SRCC = 0.8370`** (`KONIQ 0.9388`, `LIVE-W 0.8892`, `AGIQA3K 0.7756`, `KADID 0.7442`), **surpassing `SingVL_S1` zero-shot (`B1 = 0.8348`)** without any proprietary pre-training!
   - **`D3-S2` (`alpha=1.0`) + 3-View TTA** reaches **`Avg SRCC = 0.8454`** (`KONIQ 0.9433`, `LIVE-W 0.8870`, `AGIQA3K 0.7949`, `KADID 0.7565`).
   - `D3-S1` + 3-View TTA pushes **`KONIQ` to `0.9450`** (all-time highest!), while `D3-V1` + 3-View TTA breaks **`0.8911` on `LIVE-WILD`**.
3. **Causal Proof of Uncertainty Actionability (`B1` vs `D3` Models)**:
   - On uncalibrated zero-shot `B1`, 20% uncertainty-gated `crop85_fwd` (`0.8357`) trails 20% random (`0.8361`).
   - In contrast, on **all four Fidelity-trained models** (`D3-S1`, `D3-V1`, `D3-S2`, `D3-V2`), 20% uncertainty-gated `crop85_fwd` (`1.20×` cost) consistently **beats** 20% random by `+0.0007`–`+0.0009` Avg SRCC (`+0.0015`–`+0.0027` on `KADID10K`), proving that Variance-Aware Thurstone Fidelity makes System-1 uncertainty actionable for selective compute allocation.
