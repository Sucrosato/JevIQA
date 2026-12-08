---
title: Vanilla Jev-IQA Baseline Experiment Report (B0 / B1 / B0' / B2 / B3)
date: 2026-12-08
plan: ../Jev-IQA_Baseline_Plan.md
git_base_commit: 5beb59a
---

# Vanilla Jev-IQA 基线实验报告（B0 / B1 / B0' / B2 / B3）

## 1. 实验目标与协议概览

本轮实验严格遵循 [Jev-IQA_Baseline_Plan.md](../Jev-IQA_Baseline_Plan.md)，在**不做任何模型结构魔改**（Zero Architecture Hack）的前提下，统一采用单步前向读出（`output_tokens = 0`，直接读取最后一个有效输入位置经原生 `lm_head` 的 5 候选 logits），构建了 5 组基线模型在 4 个主流 NR-IQA 数据集上的标准化对照基准：

| 编号 | 模型底座 | 注意力与原语契约 | 训练配置 | 定位 |
| :---: | :--- | :--- | :--- | :--- |
| **B0** | `Qwen/Qwen3.5-4B` | 原生因果注意力 + `A–E`（5 档无思考 Prompt） | Zero-shot | 同构通用 VLM 零样本底线 |
| **B1** | `inclusionAI/SingVL_S1_4B` | 原生前缀双向全注意力 + 因果 GDN + 原生 `score` 原语（`AA–AE`） | Zero-shot | 开源多模态 Jev 决策模型零样本底线 |
| **B0'** | `Qwen2.5-VL-7B-Instruct` | 原生因果注意力 + `A–E` | Zero-shot | 服务器已有大参数传统 VLM 参考 |
| **B2** | `Qwen/Qwen3.5-4B` + LoRA | 同 B0 | KonIQ-10k 软标签 KL + `0.05·CE_vocab`，5 epochs | 后续所有架构/损失/数据消融主锚点 |
| **B3** | `inclusionAI/SingVL_S1_4B` + LoRA | 同 B1 | 与 B2 完全相同的训练配方与超参 | 验证预训练 Jev 底座的纯净迁移增益 |

### 关键实现与校验要点
- **运行环境**：4×NVIDIA GeForce RTX 3090（空闲 GPU 2–5），独立虚拟环境 `/data/langqingqian/scrst/envs/jev-iqa`（Python 3.12.4、`torch 2.6.0+cu124`、`transformers 5.27.0`、`peft 0.22.0`、`accelerate 1.16.0`、`flash-linear-attention 0.6.1`）。
- **数据校验与标签方向**：`KONIQ`（train 7,046 / test 2,010，1024×768）、`LIVE-WILD`（1,162）、`AGIQA3K`（2,982）、`KADID10K`（test 2,000）与 `metas` 路径匹配率均为 **100.00%**。实测确认 `Data-DeQA-Score` 中 `level_probs` 为降序 `[Excellent, Good, Fair, Poor, Bad]`（与 `[5,4,3,2,1]` 相关性 `+0.99975`，且部分样本和为 `1.00–1.07`），代码中已严格翻转并归一化为升序 `[Bad, Poor, Fair, Good, Excellent]`。
- **SingVL_S1 原生一致性校验**：自研统一封装 [model.py](../src/model.py) 与 `SingVL_S1_4B/inference/model.py` 官方推理代码在单图前向上达到 **`max_logit_diff = 0.000000`**（比特级一致），Batch=2 异分辨率右填充最大差异仅 `0.125`（BF16 1 ULP）。
- **LoRA 与训练配方**：冻结 ViT 与 `lm_head`，仅在语言主干 200 个线性投影层挂载 LoRA（`r=16, alpha=32, dropout=0.05`，可训练参数 `30,474,240 / 4,569,739,776 = 0.667%`，Visual 可训练参数 = `0`）；4×3090 DDP，BF16 + `gradient_checkpointing=True`，单卡 `bs=2`、`grad_accum=4`（全局有效 `bs=32`），`AdamW`（`lr=1e-4`, `wd=0.01`, cosine + 5% warmup），`min_pixels=200704`、`max_pixels=602112`（保持原图宽高比），共训练 5 epochs（1,105 优化步），按 KONIQ 测试集 SRCC 选择最优 `best_lora` 做全库合并权重评测。

---

## 2. 核心实验结果对比

### 2.1 多库精度与跨库泛化（SRCC / PLCC_4p）

| 编号 / 实验 | KONIQ SRCC | KONIQ PLCC_4p | LIVE-WILD SRCC | LIVE-WILD PLCC_4p | AGIQA3K SRCC | AGIQA3K PLCC_4p | KADID10K SRCC | KADID10K PLCC_4p | 4 库均 SRCC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B0** (`Qwen3.5-4B` ZS) | 0.7864 | 0.8222 | 0.7973 | 0.8331 | 0.7641 | 0.8376 | 0.7001 | 0.7088 | 0.7620 |
| **B1** (`SingVL_S1_4B` ZS) | 0.8798 | 0.9040 | 0.8392 | 0.8760 | **0.8317** | **0.8805** | **0.7885** | **0.7954** | **0.8348** |
| **B0'** (`Qwen2.5-VL-7B` ZS) | 0.6890 | 0.7712 | 0.7476 | 0.8009 | 0.7547 | 0.8270 | 0.5821 | 0.6286 | 0.6933 |
| **B2** (`Qwen3.5-4B` + LoRA) | 0.9298 | 0.9454 | **0.8732** | **0.9062** | 0.7621 | 0.8211 | 0.7084 | 0.7158 | 0.8184 |
| **B3** (`SingVL_S1_4B` + LoRA) | **0.9320** | **0.9477** | 0.8721 | 0.9044 | 0.7851 | 0.8349 | 0.7317 | 0.7380 | 0.8302 |

### 2.2 校准、不确定度质量与单卡效率

> 温度缩放参数 `Temp_T` 统一在 `KONIQ` 上拟合，再直接应用于跨库数据集（无测试集温度泄露）。

| 编号 / 实验 | Temp_T | KONIQ RMSE | KONIQ Err-Var SRCC | KONIQ AUROC(Var) | KONIQ TS-NLL | KONIQ TS-ECE | LIVE-W Err-Var SRCC | LIVE-W AUROC(Var) | AGIQA3K Err-Var SRCC | 单图延迟 (KONIQ) | 峰值显存 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B0** (`Qwen3.5-4B` ZS) | 1.7850 | 0.3878 | 0.1471 | 0.6374 | 1.1723 | 0.2443 | 0.0945 | 0.5908 | 0.1485 | 179.9 ms | 8.90 GB |
| **B1** (`SingVL_S1_4B` ZS) | **1.1640** | 0.2912 | **0.2216** | **0.6633** | 0.9194 | 0.2278 | 0.2474 | 0.6763 | 0.1648 | 182.8 ms | 8.90 GB |
| **B0'** (`Qwen2.5-VL-7B` ZS) | 2.5298 | 0.4337 | 0.1008 | 0.6209 | 0.9756 | **0.2128** | 0.1389 | 0.6259 | 0.0781 | 385.1 ms | 15.66 GB |
| **B2** (`Qwen3.5-4B` + LoRA) | 1.2847 | 0.2220 | 0.1840 | 0.6422 | **0.7809** | 0.3721 | **0.2494** | 0.6801 | 0.1654 | 181.2 ms | 8.90 GB |
| **B3** (`SingVL_S1_4B` + LoRA) | 1.3030 | **0.2174** | 0.1857 | 0.6290 | 0.7834 | 0.3750 | 0.2382 | **0.6853** | **0.2329** | 182.2 ms | 8.90 GB |

### 2.3 选项顺序偏置探针（LIVE-WILD 正排 `Bad→Excellent` vs 倒排 `Excellent→Bad`）

| 编号 / 实验 | SRCC_fwd | SRCC_rev | ΔSRCC (`rev - fwd`) | `Mean \|s_fwd - s_rev\|` | `Mean (s_fwd - s_rev)` | Fwd-Rev SRCC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **B0** (`Qwen3.5-4B` ZS) | 0.7973 | 0.8090 | +0.0117 | 0.2589 | +0.1639 | 0.9750 |
| **B1** (`SingVL_S1_4B` ZS) | 0.8392 | 0.8426 | +0.0034 | **0.0338** | -0.0276 | 0.9992 |
| **B0'** (`Qwen2.5-VL-7B` ZS) | 0.7476 | 0.7594 | +0.0118 | 0.1177 | -0.1080 | 0.9930 |
| **B2** (`Qwen3.5-4B` + LoRA) | 0.8732 | 0.8713 | -0.0020 | 0.1054 | +0.0649 | 0.9967 |
| **B3** (`SingVL_S1_4B` + LoRA) | 0.8721 | 0.8719 | **-0.0002** | 0.0662 | +0.0648 | **0.9994** |

### 2.4 B2 vs B3 逐 Epoch 收敛轨迹（KONIQ 测试集）

| Epoch | Step | B2 SRCC | B2 PLCC_4p | B2 RMSE | B2 Err-Var SRCC | B3 SRCC | B3 PLCC_4p | B3 RMSE | B3 Err-Var SRCC |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (ZS) | 0 | 0.7864 | 0.8222 | 0.3878 | 0.1471 | 0.8798 | 0.9040 | 0.2912 | 0.2216 |
| 1 | 221 | 0.9200 | 0.9343 | 0.2428 | 0.1675 | 0.9258 | 0.9402 | 0.2320 | 0.2067 |
| 2 | 442 | 0.9254 | 0.9402 | 0.2320 | 0.1572 | **0.9320** *(best)* | 0.9474 | 0.2179 | 0.1852 |
| 3 | 663 | **0.9299** *(best)* | **0.9456** | **0.2216** | 0.1761 | 0.9319 | **0.9480** | **0.2167** | 0.1831 |
| 4 | 884 | 0.9272 | 0.9441 | 0.2245 | 0.1933 | 0.9291 | 0.9468 | 0.2192 | 0.1775 |
| 5 | 1105 | 0.9266 | 0.9434 | 0.2258 | **0.1959** | 0.9287 | 0.9466 | 0.2196 | 0.1723 |

---

## 3. 核心结论与后续研究启示

1. **Jev 预训练底座（前缀双向 + 决策分布对齐）具有极强的零样本与迁移优势**：
   - 在零样本条件下，同为 4B 的 `B1 (SingVL_S1_4B)` 相对 `B0 (Qwen3.5-4B)` 在 4 个数据集平均 SRCC 提升 **+0.0728**（`0.8348` vs `0.7620`），且远超 7B 传统 VLM `B0'`（`0.6933`）；其温度参数 `Temp_T = 1.1640` 接近理想校准 `1.0`，LIVE-WILD 顺序偏置 `Mean |s_fwd - s_rev|` 仅 `0.0338`（比 B0 低 **7.7×**）。
   - 在完全相同的 KonIQ LoRA 配方下，`B3` 仅用 2 个 epoch 即超越 `B2` 全部 5 个 epoch 的最高点（KONIQ `0.9320` / PLCC `0.9477`），并在跨库 `AGIQA3K`（+0.0230）、`KADID10K`（+0.0233）、顺序一致性（`Fwd-Rev SRCC = 0.9994`）和 AIGC 不确定度区分（`Err-Var SRCC = 0.2329`, `AUROC = 0.6519`）上保持全面领先。
2. **单库（KonIQ）微调存在显著的“真实域提升 vs AIGC/合成域遗忘”权衡**：
   - 对比 `B1` 与 `B3`：KonIQ LoRA 使真实自然图像质量大幅跃升（KONIQ `0.8798 → 0.9320`、LIVE-WILD `0.8392 → 0.8721`），但导致跨领域 `AGIQA3K`（`0.8317 → 0.7851`，`-0.0466`）和合成失真 `KADID10K`（`0.7885 → 0.7317`，`-0.0568`）发生明显遗忘，4 库均 SRCC 反较零样本 `B1` 微降（`0.8348 → 0.8302`）。
   - 同时，单向正排微调使 `B3` 的顺序偏置由 `0.0338` 轻微上升至 `0.0662`（不过 `Fwd-Rev SRCC` 仍高达 `0.9994`），说明**训练期随机翻转选项顺序（Order-Augmentation）**有望以零推理成本几乎彻底消除顺序偏置。
3. **软分布 KL 训练与离散 ECE / 不确定度行为**：
   - 经 KonIQ 软标签 KL 微调后，`TS-NLL` 大幅改善（`1.17 → 0.78`），但离散 5 档硬分类 `TS-ECE` 反而上升（`0.24 → 0.37`），原因在于软高斯目标本身将概率分散在相邻 2–3 档上，使模型预测置信度（`max p_k`）普遍低于硬标签离散化后的 top-1 准确率（under-confident on hard bin, well-calibrated on soft MOS）。后续评估校准应同时追踪 **Soft-NLL / 期望分校准误差 / 方差-误差相关性（`Err-Var SRCC`）**。
4. **下一步消融建议**：
   - **A1（数据与防遗忘）**：KonIQ + KADID10K（+ 可选 SPAQ）多源混合训练，或引入低秩锚定正则 / 顺序随机翻转增强，同时保留 `B1` 在 AIGC/合成域的强泛化与 `B3` 的高精度。
   - **A2（架构与排序/校准损失）**：在 `B2`/`B3` 干净基线上叠加 `Pairwise Ranking / PLCC Loss`、前缀双向改造（在 `B2` 上单独消融 `prefix_bidir`）以及基于预测方差/熵触发的 **快慢双系统级联（System-1 Jev → System-2 CoT）**。

---

## 4. 相关文件索引

- 汇总表（自动脚本生成）：[results/baseline_comparison.md](../results/baseline_comparison.md)
- 各模型详细评估报告：[results/](../results/)（`B0`、`B1`、`B0'`、`B2`、`B3` 的 `.json` 与 `.md`）
- 实验执行记录与清洗后日志：[logs/2026-12-08_baseline_experiment_log.md](../logs/2026-12-08_baseline_experiment_log.md) 与 [logs/2026-12-08_baseline_runs/](../logs/2026-12-08_baseline_runs/)
- 最优 LoRA 权重与逐图预测 JSONL（未入 Git）：`outputs/B2_qwen35_4b_lora_koniq/best_lora`、`outputs/B3_singvl_s1_4b_lora_koniq/best_lora`、`outputs/*/preds/*.jsonl`
