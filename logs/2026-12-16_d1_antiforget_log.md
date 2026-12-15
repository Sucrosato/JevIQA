---
title: Direction 1 Execution Log (KonIQ-Only Anti-Forgetting & Order-Invariance)
date: 2026-12-16
workspace: /data/langqingqian/scrst/jeviqa
---

# 方向 1（严格单库防遗忘与顺序增强）实验执行记录（2026-12-16）

## 1. 硬件与配置快照

- **GPU 分配**：全程仅使用空闲 **GPU 2、5**（`CUDA_VISIBLE_DEVICES=2,5`，2×RTX 3090）。
- **代码提交**：Git `b4807e2` 在 `src/model.py`、`src/eval_iqa.py`、`src/train_lora.py` 中新增 `--weight-alpha`（WiSE-FT 同步插值 LoRA 与 `visual.merger`）、`--order-aug-prob`、`--anchor-logits-path`、`--lambda-anchor-kl`、`--lambda-l2sp`，并新增 `scripts/precompute_anchor_logits.py` 与 `scripts/run_d1_antiforget.sh`。

## 2. 执行时间线

1. **`D1-W` WiSE-FT 零训练探针（2026-12-15 21:30–22:29，耗时 `60m`，Git `41848ed`）**：
   - `SingVL_S1`（`D2-S1` vs `B1`）：$\alpha=0.25$ `Avg 0.8435`、$\alpha=0.50$ `Avg 0.8457`（全实验新高）、$\alpha=0.75$ `Avg 0.8431`；
   - `Qwen3.5-4B`（`D2-V2` vs `B0`）：$\alpha=0.50$ `AGIQA3K 0.7832`、`KADID10K 0.7338`、`Avg 0.8237`。
2. **离线预计算 KonIQ-7k 正反排冻结锚点 Logits（22:30–23:22，耗时 `52m`）**：
   - 生成 `outputs/anchor_logits/singvl_s1_4b_koniq7k.pt` 与 `qwen35_4b_koniq7k.pt`（均含 `fwd (7046, 5)`、`rev (7046, 5)`）。
3. **`D1-S1`（`SingVL_S1` + `Order-Aug 0.5` + `Anchor-KL 0.15` + `L2-SP 1e-4`，23:23–02:44，耗时 `3h 21m`，Git `09e3ad7`）**：
   - 峰值显存 `10.60 GB`；$\alpha=1.0$：`KONIQ 0.9400`、`LIVE-W 0.8838`、`AGIQA3K 0.7894`、`KADID10K 0.7490`、`Avg 0.8405`、`TS-NLL 0.7531`、`OrderBias 0.0176`、`LIVE-W Err-Var SRCC 0.2776`；
   - WiSE-FT $\alpha=0.50$：`Avg 0.8454`、`AGIQA3K 0.8153`、`KADID10K 0.7730`、`OrderBias 0.0208`、`LIVE-W AUROC(Var) 0.6959`。
4. **`D1-V1`（`Qwen3.5-4B` 同配方，02:45–05:49，耗时 `3h 04m`）**：
   - 峰值显存 `10.58 GB`；`KONIQ 0.9357`、`LIVE-W 0.8844`、`AGIQA3K 0.7717`（`+0.0137`）、`KADID10K 0.7312`、`Avg 0.8307`（超越 `B3 0.8302`）、`TS-NLL 0.7476`（全实验最优）、`OrderBias 0.0446`。

## 3. 归档清单

- 正式报告：`reports/2026-12-16_D1_AntiForgetting_OrderAug_Report.md`
- 清洗日志与指标 JSON：`logs/2026-12-16_d1_antiforget_runs/`
