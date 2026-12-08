---
tags:
  - jev
  - iqa
  - nr-iqa
  - experiment-plan
  - baseline
  - qwen3-5
aliases:
  - Jev-IQA 基线实施方案
  - Vanilla Jev-IQA Baseline Plan
created: 2026-12-07
---

# Vanilla Jev-IQA 基线实施方案（6×RTX 3090 服务器执行指南）

> **文档定位**：本文档用于直接指导 **6×RTX 3090 服务器上的 Antigravity SSH 会话**完成环境检查、缺失模型与数据集下载、最朴实（Zero Architecture Hack）的 Jev-like NR-IQA 基线训练与标准化评测闭环，为后续架构创新（前缀双向/共享视觉前缀并行分支、排序/校准损失、快慢双系统级联）提供干净的消融基准。
> 相关背景笔记：[[Jev（System One 决策模型）]]、[[IQA（图像质量评估）]]、[[Visual Jev (2026)]]、[[DeQA-Score (2025)]]

---

## 一、核心目标与实验对照矩阵

本阶段**不做任何模型结构魔改**，完全复用原生 `lm_head` 单步前向读出（`output_tokens = 0`），用同一套评测协议跑出以下基线对照表：

| 编号 | 模型底座 | 训练配置 | 作用与定位 |
| :---: | :--- | :--- | :--- |
| **B0** | `Qwen/Qwen3.5-4B` | Zero-shot（直接读 `A–E` logits） | 同构通用 VLM 零样本底线 |
| **B1** | `inclusionAI/SingVL_S1_4B` | Zero-shot（原生 `score` 原语） | 开源多模态 Jev 模型零样本底线 |
| **B0'** *(可选)* | `Qwen2.5-VL-7B-Instruct` *(服务器已有)* | Zero-shot（直接读 `A–E` logits） | 已有大参数量传统 VLM 零样本参考 |
| **B2** | `Qwen/Qwen3.5-4B` + LoRA | KonIQ-10k 软标签 KL（**核心朴素基线**） | 后续所有结构/损失/数据消融的主锚点 |
| **B3** | `inclusionAI/SingVL_S1_4B` + LoRA | 与 B2 完全相同的训练配方 | 验证从预训练 Jev 底座迁移的纯净增益 |

*(注：服务器已有 `hyperIQA` 的 `koniq_pretrained.pkl`，可按需作为传统 CNN NR-IQA 数值参考。)*

---

## 二、服务器资产盘点与缺口清单

### 1. 可直接复用的已有资产
* **元数据（核心利好）**：`Data-DeQA-Score` 目录已具备 `KONIQ`、`SPAQ`、`KADID10K`、`LIVE-WILD`、`AGIQA3K`、`CSIQ`、`TID2013`、`PIPAL` 共 8 个 IQA 库的 **`metas` 元数据**（已标准化划分、MOS、SD 及软分布标签）。
* **已有权重**：`Qwen2.5-VL-7B-Instruct`（~15.6 GB，可直接跑 B0'）、`hyperIQA/koniq_pretrained.pkl`（105 MB）。

### 2. 缺失且需下载的资产

#### (A) 缺失模型（全部为公开非门控仓库 `gated=False`）
| 优先级 | Hugging Face Repo | 体积 | 用途 |
| :---: | :--- | ---: | :--- |
| **P0 必下** | `Qwen/Qwen3.5-4B` | ~8.70 GB | B0 / B2 核心底座（与 SingVL_S1_4B 同源同构） |
| **P0 必下** | `inclusionAI/SingVL_S1_4B` | ~8.47 GB | B1 / B3 直接参考模型（含官方 `inference/` 代码） |
| **P2 兜底** | `Qwen/Qwen3-VL-4B-Instruct` | ~8.28 GB | 仅在 3090 环境无法兼容 Qwen3.5 GDN 算子时作为纯 Transformer 替代底座 |

#### (B) 缺失图像数据（`Data-DeQA-Score` 目前仅有 `metas`，缺少原始图像）
全部对应原始图像压缩包已核实托管在 Hugging Face 数据集 **`chaofengc/IQA-PyTorch-Datasets`**（无需逐个去高校官网手动填表）：

| 优先级 | HF 压缩包文件名 | 大小 | 对应 `Data-DeQA-Score` 子目录 | 用途 |
| :---: | :--- | ---: | :--- | :--- |
| **P0 必下** | `koniq10k.tgz` | 6.05 GB | `KONIQ/images/` | **主训练集 + 库内测试集** |
| **P0 必下** | `live_challenge.tgz` | 0.31 GB | `LIVE-WILD/images/` | 零样本跨库测试（真实失真，体积极小） |
| **P0 必下** | `AGIQA-3K.zip` | 0.09 GB | `AGIQA3K/images/` | 零样本跨库测试（AIGC 失真，仅 93 MB） |
| **P0 必下** | `kadid10k.tgz` | 2.93 GB | `KADID10K/images/` | 零样本跨库测试（合成失真，后续可做失真分类） |
| **P1 推荐** | `csiq.tgz` | 0.36 GB | `CSIQ/images/` | 补齐经典合成跨库评测 |
| **P1 推荐** | `tid2013.tgz` | 1.17 GB | `TID2013/images/` | 补齐经典合成跨库评测 |
| **P2 按需** | `spaq.tgz` | 33.23 GB | `SPAQ/images/` | 体积较大；磁盘充裕时下载（高分辨率真实跨库 + 后续 5 维度属性训练核心） |
| **P2 可选** | `pipal.tar` | 5.57 GB | `PIPAL/images/` | 后续扩展评测用，第一轮可暂缓 |

> **磁盘预算**：P0 全部下载（2 个模型 + 4 个核心数据集）约需 **27 GB 压缩/权重 + ~12 GB 解压空间（共 ~40 GB）**；若加 P1+P2 的 `SPAQ`，需预留 **~110 GB** 以上空闲空间。

---

## 三、缺失模型与数据集下载步骤（服务器执行命令）

> **网络提示**：若服务器直连 `huggingface.co` 较慢，先执行 `export HF_ENDPOINT=https://hf-mirror.com` 使用镜像加速；务必先用 `df -h` 确认目标挂载盘剩余空间。

### 1. 准备工作与工具安装
```bash
# 检查磁盘空间与 GPU
df -h
nvidia-smi

# 安装/升级 huggingface_hub（支持高速断点续传）
pip install -U "huggingface_hub[cli]" hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1
# 如国内网络较慢请取消下行注释：
# export HF_ENDPOINT=https://hf-mirror.com
```

### 2. 下载缺失模型权重
假设服务器模型统一存放于 `$MODEL_ROOT`（请服务器 Agent 先确认现有 `Qwen2.5-VL-7B-Instruct` 所在父目录并沿用同一目录）：
```bash
export MODEL_ROOT="/path/to/your/models"   # 替换为服务器实际模型根目录
mkdir -p "$MODEL_ROOT"

# P0: 下载 Qwen3.5-4B（~8.7 GB）
huggingface-cli download Qwen/Qwen3.5-4B \
  --local-dir "$MODEL_ROOT/Qwen3.5-4B"

# P0: 下载 inclusionAI/SingVL_S1_4B（~8.5 GB，含官方 inference/ 代码）
huggingface-cli download inclusionAI/SingVL_S1_4B \
  --local-dir "$MODEL_ROOT/SingVL_S1_4B"
```

### 3. 下载并解压缺失的 IQA 图像数据集
假设服务器已有 `Data-DeQA-Score` 目录位于 `$DEQA_ROOT`（先定位其绝对路径），下载压缩包到临时目录 `$DEQA_ROOT/_archives` 后按 `metas` 期望结构解压：
```bash
export DEQA_ROOT="/path/to/Data-DeQA-Score"  # 替换为服务器实际路径
mkdir -p "$DEQA_ROOT/_archives"

# P0 必下（共 ~9.4 GB）+ P1 推荐（共 ~1.5 GB）
huggingface-cli download chaofengc/IQA-PyTorch-Datasets \
  --repo-type dataset \
  --include "koniq10k.tgz" "live_challenge.tgz" "AGIQA-3K.zip" "kadid10k.tgz" "csiq.tgz" "tid2013.tgz" \
  --local-dir "$DEQA_ROOT/_archives"

# P2 按需下载 SPAQ（33.2 GB，建议在 tmux 中后台下载）
# huggingface-cli download chaofengc/IQA-PyTorch-Datasets \
#   --repo-type dataset --include "spaq.tgz" --local-dir "$DEQA_ROOT/_archives"
```

### 4. 解压并严格对齐 `Data-DeQA-Score` 目录结构
`Data-DeQA-Score` 官方要求各子目录图像路径如下（**解压前请先用 `tar -tzf ... | head` 或 `unzip -l ... | head` 查看压缩包内顶层目录名，避免出现 `images/images/` 多套一层的问题**）：
```text
Data-DeQA-Score/
├── KONIQ/
│   ├── images/*.jpg               # 10,073 张（通常来自 koniq10k_1024x768 或 images/）
│   └── metas/
├── LIVE-WILD/
│   ├── images/*.bmp               # 1,162 张
│   └── metas/
├── AGIQA3K/
│   ├── images/*.jpg               # 2,982 张
│   └── metas/
├── KADID10K/
│   ├── images/*.png               # 10,125 张
│   └── metas/
├── CSIQ/
│   ├── images/dst_imgs/*/*.png
│   └── metas/
├── TID2013/
│   ├── images/distorted_images/*.bmp
│   └── metas/
└── SPAQ/                          # (若下载)
    ├── images/*.jpg               # 11,125 张
    └── metas/
```

> **强制校验步骤（服务器 Agent 必须执行）**：解压完毕后，写一段 20 行 Python 脚本遍历每个数据集 `metas/` 下的 JSON/JSONL 文件，检查每条样本的 `image` 字段拼接 `$DEQA_ROOT` 后 `os.path.exists()` 命中率必须为 **100%**，确认无缺失后再进入下一步（确认完毕后可删除 `_archives/` 释放磁盘）。

*(备用官方源，仅当 HF 仓库不可用时查阅：KonIQ `database.mmsp-kn.de/koniq-10k-database.html`、KADID `database.mmsp-kn.de/kadid-10k-database.html`、SPAQ `github.com/h4nwei/SPAQ`、AGIQA-3K `github.com/lcysyzxdxc/AGIQA-3k-Database`、LIVE-Wild `live.ece.utexas.edu/research/ChallengeDB/`。)*

---

## 四、Python 环境配置与 3090 兼容性验证

建议新建独立环境（如 `conda create -n jev-iqa python=3.12 -y`），避免污染服务器上其他项目的旧版 `transformers`：

```bash
conda create -n jev-iqa python=3.12 -y
conda activate jev-iqa

# 1. 安装与服务器 CUDA 匹配的 PyTorch + torchvision（优先 CUDA 12.1/12.4）
# 2. 核心依赖（Qwen3.5 与 SingVL_S1_4B 要求 transformers >= 5.2）
pip install "transformers>=5.2.0" accelerate peft datasets scipy scikit-learn pillow tqdm pyyaml

# 3. 可选加速（RTX 3090 为 SM86，按需编译；若编译失败先用 PyTorch SDPA/原生算子跑通）
# pip install flash-attn --no-build-isolation
# pip install causal-conv1d flash-linear-attention
```

**环境冒烟测试（Phase 0 必做）**：
1. 用单卡加载 `Qwen3.5-4B`（`torch.bfloat16`）与 `SingVL_S1_4B`（直接跑 `SingVL_S1_4B/inference/` 自带示例），验证单图前向传播无报错、无 NaN、记录单图推理时间与显存占用；
2. 若 3090 上 `Qwen3.5-4B` 的 GDN 线性注意力遇到不可解的驱动/CUDA 兼容问题，立即回报并回退至 `Qwen/Qwen3-VL-4B-Instruct`（纯 Transformer 架构，同为 4B）。

---

## 五、项目结构与“最朴实”核心技术规范

### 1. 推荐项目目录（在服务器上初始化 Git 私库托管）
```text
jev-iqa/
├── .gitignore              # 严格忽略 checkpoints/ outputs/ runs/ datasets/ *.safetensors *.pt
├── configs/
│   └── baseline_koniq.yaml # 模型路径、数据路径、分辨率、LoRA 与训练超参
├── src/
│   ├── data.py             # 读取 Data-DeQA-Score metas，构造软标签与 prompt
│   ├── model.py            # 统一封装 Qwen3.5 / SingVL_S1 / Qwen2.5-VL 的单步 logits 读出
│   ├── metrics.py          # SRCC, PLCC(原始+4P拟合), RMSE, ECE/UCE, AUROC, 偏置探针
│   ├── eval_iqa.py         # 统一多库评估入口（支持多卡分片推理）
│   └── train_lora.py       # 6×3090 DDP + LoRA 极简训练脚本
├── scripts/
│   ├── verify_datasets.py  # 校验 Data-DeQA-Score metas 与图像路径 100% 匹配
│   ├── run_b0_b1_eval.sh   # 跑通 B0 / B1 (/ B0') 零样本基线
│   └── run_b2_train.sh     # 启动 B2 / B3 训练（建议在 tmux 内运行）
└── results/                # 仅保存轻量的评估 JSON / Markdown 汇总表，纳入 Git 追踪
```

### 2. 统一 Prompt 与单步读出规范（对齐 `SingVL_S1`）
* **固定 Prompt 模板**（五档 `SCORE` 原语，禁用思考模式）：
  ```text
  <|im_start|>user
  <|vision_start|><|image_pad|><|vision_end|>
  Rate the overall perceptual quality of this image. Output ONLY the option letter.

  Options:
  A: Bad
  B: Poor
  C: Fair
  D: Good
  E: Excellent<|im_end|>
  <|im_start|>assistant
  <think>

  </think>

  ```
* **单步前向读出（`output_tokens = 0`）**：
  * 取最后一个有效输入位置 `last_hidden = hidden[batch_idx, seq_lens - 1, :]`，经原生 `lm_head` 得到词表 logits；
  * 提取单 token 索引 `[id("A"), id("B"), id("C"), id("D"), id("E")]` 对应的 5 维 logits $\mathbf{z} \in \mathbb{R}^5$；
  * 概率分布 $\mathbf{p} = \text{softmax}(\mathbf{z} / T)$（训练与默认推理 $T=1$）；
  * 连续预测分：$\hat{s} = \sum_{k=0}^{4} k \cdot p_k \in [0, 4]$；
  * 预测不确定度：分布方差 $\sigma^2 = \sum_{k=0}^{4} p_k (k - \hat{s})^2$ 与信息熵 $H(\mathbf{p}) = -\sum_k p_k \log p_k$。

### 3. 标签构造与最朴实训练损失
* **目标分布 $\mathbf{q} \in \Delta^4$**：
  * 优先直接读取 `Data-DeQA-Score/KONIQ/metas/` 中已有的 5 档高斯软标签分布（顺序严格对齐 `[Bad, Poor, Fair, Good, Excellent]`，请检查 meta 文件中档位是从高到低还是从低到高，**切勿搞反方向！**）；
  * 若某条样本仅有标量 MOS（及可选 SD），归一化到 $[0, 4]$ 后用高斯离散化（$\sigma = 0.5$ 或对应归一化 SD）或相邻两档线性插值生成 5 维软分布 $\mathbf{q}$。
* **损失函数（朴素版）**：
  $$\mathcal{L} = \text{KL}\!\left(\mathbf{q} \,\|\, \text{softmax}(\mathbf{z}_{A..E})\right) + \lambda_{\text{vocab}} \cdot \text{CE}_{\text{vocab}}\!\left(y^*, \mathbf{z}_{\text{full}}\right)$$
  其中主损失为 5 候选上的 KL 散度；$\lambda_{\text{vocab}} = 0.05$（$y^* = \arg\max \mathbf{q}$）用于极轻量约束概率质量留在合法选项集合内（后续可做 $\lambda_{\text{vocab}} = 0$ 消融）。

### 4. 6×RTX 3090 训练超参默认值
* **微调范围**：冻结 ViT 主干；语言主干挂 **LoRA**（`r=16`, `lora_alpha=32`, `lora_dropout=0.05`，覆盖注意力与 MLP 线性投影层）；可设开关决定是否解冻视觉 `merger/projector`（默认先纯 LoRA 跑通，再测解冻 projector 增益）。
* **图像分辨率**：保持原图宽高比，不做 CenterCrop；动态分辨率设为 `min_pixels = 256*28*28`，`max_pixels = 768*28*28`（约 0.6M 像素；若显存充裕可提到 `1024*28*28`）。
* **并行与优化器**：`accelerate launch --num_processes 6`（纯 PyTorch DDP），`bf16`，`gradient_checkpointing=True`；单卡 `batch_size=2`、`grad_accum=3`（全局有效 `batch_size=36`）；`AdamW`，`lr=1e-4`（cosine decay + 5% warmup），`weight_decay=0.01`，训练 **5 epochs**，每 0.5 或 1 epoch 在 KonIQ val/test 上评估并保存最优 checkpoint。

---

## 六、统一评估协议（每次实验必须全部输出）

评估脚本 `src/eval_iqa.py` 对每个数据集保存逐图预测 JSONL（含 `image`, `gt_mos`, `pred_score`, `probs`, `variance`, `entropy`），并汇总以下 5 类指标到 Markdown/JSON：

1. **核心 IQA 指标**：`SRCC`、`PLCC_raw`、`PLCC_4p`（4 参数 Logistic 非线性映射后）、`RMSE`（映射后）；
2. **多库泛化覆盖**：库内 `KONIQ` + 跨库 `LIVE-WILD`、`AGIQA3K`、`KADID10K`（以及可选的 `CSIQ`、`TID2013`、`SPAQ`）；
3. **校准与不确定度质量（Jev 特色）**：
   * `Error-Var SRCC` / `Error-Entropy SRCC`：分布方差/熵与真实绝对误差 $|\hat{s}_{\text{mapped}} - s_{\text{gt}}|$ 的 Spearman 相关性（越大说明模型越“有自知之明”）；
   * `Error-Discrimination AUROC`：将误差最大的前 20% 样本标为“错例”，用预测熵/方差区分错例的 AUROC；
   * `Temp-Scaled NLL / ECE`：在验证集拟合单参数温度 $T$ 后的 NLL 与离散 5 档 ECE；
4. **顺序偏置探针（零训练成本）**：在 `LIVE-WILD`（1,162 张，极快）上将 Prompt 选项倒排为 `A: Excellent ... E: Bad`（对应权重反转为 `4..0`）再测一次，汇报 `SRCC_rev`、`ΔSRCC` 与 `Mean |s_fwd - s_rev|`；
5. **效率统计**：单卡平均单图延迟（`ms/img`）与峰值显存（`GB`）。

---

## 七、给服务器 Antigravity 会话的分步执行 Checklist

请服务器上的 Agent 严格按以下阶段推进，每完成一个阶段向用户汇报核心数字并做一次 `git commit`：

- [ ] **Step 1：服务器现场勘察**
  * 检查 `nvidia-smi`、CUDA/PyTorch 版本、`df -h` 磁盘空间；定位已有 `Data-DeQA-Score`、`Qwen2.5-VL-7B-Instruct` 的实际绝对路径，检查 `Data-DeQA-Score/*/metas/` 的具体 JSON 字段格式与分值方向。
- [ ] **Step 2：下载缺失模型与 P0/P1 图像数据集**
  * 下载 `Qwen/Qwen3.5-4B` 和 `inclusionAI/SingVL_S1_4B`；
  * 从 `chaofengc/IQA-PyTorch-Datasets` 下载并解压 `koniq10k`、`live_challenge`、`AGIQA-3K`、`kadid10k`（及推荐的 `csiq`、`tid2013`；若磁盘充裕则后台下载 `spaq`）；
  * 运行 `verify_datasets.py` 确认全部数据集 `metas` 与图像文件 100% 匹配。
- [ ] **Step 3：搭建环境并跑通单图冒烟测试**
  * 创建 `jev-iqa` 环境，验证 `Qwen3.5-4B` 与 `SingVL_S1_4B` 在 RTX 3090 上 BF16 前向读出正常（含 `A–E` token IDs 校验与单图延迟测试）。
- [ ] **Step 4：跑通统一评估脚本并产出零样本基线（B0 / B1 / 可选 B0'）**
  * 初始化 Git 仓库，实现 `data.py`、`model.py`、`metrics.py`、`eval_iqa.py`；
  * 分别跑完 `B0 (Qwen3.5-4B Zero-shot)`、`B1 (SingVL_S1_4B Zero-shot)`（可选加 `B0' Qwen2.5-VL-7B`），产出首份多库指标表（含顺序偏置探针与不确定度指标）并 `git commit`。
- [ ] **Step 5：跑通 6×3090 DDP LoRA 训练并产出核心基线（B2 / B3）**
  * 先用 64 张图跑 2 steps 冒烟验证梯度、loss 下降与显存占用；
  * 在 `tmux` 中跑完 `B2 (Qwen3.5-4B + LoRA on KonIQ)` 全量 5 epochs，自动触发多库评估脚本并保存结果表；
  * 用完全相同的脚本与超参跑完 `B3 (SingVL_S1_4B + LoRA on KonIQ)`；
  * 输出 **B0 / B1 / B2 / B3 完整对比汇总表**，完成阶段汇报与 `git commit`。
