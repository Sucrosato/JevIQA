---
title: Vanilla Jev-IQA Baseline Experiment Execution Log (Steps 3–5)
date: 2026-12-08
workspace: /data/langqingqian/scrst/jeviqa
---

# Vanilla Jev-IQA 实验执行记录（2026-12-08）

## 1. 环境与资源隔离快照

- **写入范围**：全部环境、缓存、代码、输出、报告与日志均严格限定于 `/data/langqingqian/scrst/`。
- **硬件状态**：服务器共 6×RTX 3090（24 GB），驱动 `530.30.02`（CUDA 12.1）。实验期间 GPU 0–1 持续被其他用户占用，本实验全程仅使用空闲 **GPU 2, 3, 4, 5**（`CUDA_VISIBLE_DEVICES=2,3,4,5`）。
- **虚拟环境**：`/data/langqingqian/scrst/envs/jev-iqa`（基于 `/data/langqingqian/anaconda3/bin/python3` Python 3.12.4 创建 `venv`）：
  - `torch==2.6.0+cu124`、`torchvision==0.21.0`
  - `transformers==5.27.0`、`peft==0.22.0`、`accelerate==1.16.0`
  - `flash-linear-attention==0.6.1`、`fla-core==0.6.1`、`triton==3.2.0`
  - `datasets==5.2.0`、`scipy==1.18.1`、`scikit-learn==1.9.1`、`pillow==13.0.0`
- **隔离环境变量**：`HOME=/data/langqingqian/scrst/.cache/home`、`HF_HOME=/data/langqingqian/scrst/.cache/huggingface`、`TORCH_HOME=/data/langqingqian/scrst/.cache/torch`、`TRITON_CACHE_DIR=/data/langqingqian/scrst/.cache/triton`、`HF_HUB_OFFLINE=1`、`USE_HUB_KERNELS=0`。

---

## 2. 按时间线执行记录

### 2.1 数据集路径与标签方向校验（10:41–10:43）
- 运行 `scripts/verify_datasets.py`，4 个 P0 数据集路径命中率全部 **100.00%**：
  - `KONIQ`: `mos.json` 10073/10073、`train_koniq_7k.json` 7046/7046、`test_koniq_2k.json` 2010/2010
  - `LIVE-WILD`: `test_livew_1k.json` 1162/1162
  - `AGIQA3K`: `test_agiqa_3k.json` 2982/2982
  - `KADID10K`: `mos.json` 10125/10125、`train_kadid_8k.json` 8125/8125、`test_kadid_2k.json` 2000/2000
- 统计校验 `level_probs`：
  - `train_koniq_7k.json`: `sum ∈ [1.0000, 1.0655]`，按降序 `[5,4,3,2,1]` 加权与 `gt_score_norm` 相关系数 **`+0.99975`**（MAE `0.0134`），升序为 `-0.99975`。
  - `train_kadid_8k.json`: `sum ∈ [1.0000, 1.0702]`，降序相关系数 **`+0.99953`**（MAE `0.0385`）。
  - 处理策略：`src/data.py` 中对 `level_probs` 先逆序 `[::-1]` 再除以总和归一化，确保与升序标签 `[Bad, Poor, Fair, Good, Excellent]` 严格对齐。

### 2.2 Step 3：单图冒烟测试与加速对比（10:49–10:55）
- 脚本：`CUDA_VISIBLE_DEVICES=2 /data/langqingqian/scrst/envs/jev-iqa/bin/python scripts/smoke_test.py --device cuda:0`
- 测试结论：

| 模型 | 选项 Labels / IDs | PyTorch 回退延迟 / 显存 | 安装 FLA 0.6.1 后延迟 / 显存 | Batch=2 右填充最大误差 | 官方 SingVLS1 对比 `max_logit_diff` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen3.5-4B` | `['A','B','C','D','E']` / `[32..36]` | 227.6 ms / 8.74 GB | **178.0 ms** / 8.90 GB | 0.125 (BF16 1 ULP) | N/A |
| `SingVL_S1_4B` | `['AA','AB','AC','AD','AE']` / `[5840,1803,1646,1745,13276]` | 228.0 ms / 8.74 GB | **179.3 ms** / 8.67 GB | 0.125 (BF16 1 ULP) | **0.000000** |

- 确认 `Qwen3.5-4B` 语言主干线性层名称：
  - `linear_attn`（24 层）：`in_proj_a`, `in_proj_b`, `in_proj_qkv`, `in_proj_z`, `out_proj`
  - `self_attn`（8 层）：`q_proj`, `k_proj`, `v_proj`, `o_proj`
  - `mlp`（32 层）：`gate_proj`, `up_proj`, `down_proj`
- Git commit：`dbd9a9a` (`feat: initialize Vanilla Jev-IQA baseline pipeline and pass Step 3 smoke test`)

### 2.3 Step 4：零样本基线评测 B0 / B1 / B0'（10:56–11:24）
- 命令：`RUN_B0_PRIME=1 CUDA_VISIBLE_DEVICES=2,3,4,5 bash scripts/run_b0_b1_eval.sh`
- 总耗时约 27 分钟（4 卡分片推理，每个模型评测 9,316 张图含 LIVE-WILD 倒排探针）：
  - `B0_qwen35_4b_zs`: KONIQ `0.7864` | LIVE-W `0.7973` | AGIQA3K `0.7641` | KADID10K `0.7001` | Avg `0.7620`
  - `B1_singvl_s1_4b_zs`: KONIQ `0.8798` | LIVE-W `0.8392` | AGIQA3K `0.8317` | KADID10K `0.7885` | Avg `0.8348`
  - `B0p_qwen25vl_7b_zs`: KONIQ `0.6890` | LIVE-W `0.7476` | AGIQA3K `0.7547` | KADID10K `0.5821` | Avg `0.6933`
- Git commit：`45f514f` (`results: add Step 4 zero-shot baseline evaluations (B0, B1, B0')`)

### 2.4 Step 5a：64 图 4-step DDP + LoRA 冒烟测试与排障（11:24–11:34）
- **遇到问题 1**：`transformers 5.27.0` 在训练模式下默认启用 `use_kernels=True`，向 `huggingface.co/api/kernels` 请求远程 kernel 触发 429 与 `trust_remote_code` 报错。
  - **解决**：在 `src/model.py` 中 `from_pretrained(..., use_kernels=False)`，并在启动脚本设置 `HF_HUB_OFFLINE=1` 与 `USE_HUB_KERNELS=0`，强制离线直接使用本地已安装的 `flash-linear-attention`。
- **冒烟通过**：
  - `B2` 冒烟：匹配 200 个语言主干线性层（`30.47M / 0.667%`，Visual 可训练 = 0），4 steps 无 NaN，峰值显存 `9.83 GB`。
  - `B3` 冒烟：同上配置，4 steps 耗时 `0.81 min`，峰值显存 `9.85 GB`。
- **额外显存/速度对比**：实测关闭 `gradient_checkpointing` 后 `bs=2` 峰值显存升至 `20.23 GB` 且速度更慢（`1958.5 ms/img`），确认保留 `gradient_checkpointing=True` 为最优选择。
- Git commit：`b8a07a3` (`fix: disable remote hub kernels in offline training mode`)

### 2.5 Step 5b：B2 (`Qwen3.5-4B` + LoRA on KonIQ) 全量训练与评测（11:35–13:30）
- 命令：`bash scripts/run_b2_train.sh B2 2,3,4,5`
- 训练配置：`world_size=4`, `bs/gpu=2`, `grad_accum=4`, `global_bs=32`, `epochs=5`, `total_opt_steps=1105`, `warmup=55`, `lr=1e-4`, `lambda_vocab=0.05`
- 训练总耗时：`106.05 min`（每 epoch ~19.0 min + 2.1 min KONIQ 验证），峰值显存 `9.84 GB`
- 关键 Loss 与验证里程碑（详见 [B2_train_eval.log](./2026-12-08_baseline_runs/B2_train_eval.log) 与 [B2_train_log.json](./2026-12-08_baseline_runs/B2_train_log.json)）：
  - `E1 step 1`: `loss=0.9076 (kl=0.8382, vocab=1.3878)` -> `E1 end`: `KONIQ SRCC=0.9200`
  - `E2 step 440`: `loss=0.0889 (kl=0.0555)` -> `E2 end`: `KONIQ SRCC=0.9254`
  - `E3 step 660`: `loss=0.0814 (kl=0.0475)` -> `E3 end`: **`KONIQ SRCC=0.9299`** *(saved `best_lora`)*
  - `E4 step 880`: `loss=0.0631 (kl=0.0313)` -> `E4 end`: `KONIQ SRCC=0.9272`
  - `E5 step 1105`: `loss=0.0518 (kl=0.0215)` -> `E5 end`: `KONIQ SRCC=0.9266`
- 全量合并评测（`best_lora`）：KONIQ `0.9298` | LIVE-W `0.8732` | AGIQA3K `0.7621` | KADID10K `0.7084` | Avg `0.8184`
- Git commit：`c065fe5` (`results: add B2 (Qwen3.5-4B + LoRA on KonIQ) full evaluation`)

### 2.6 Step 5c：B3 (`SingVL_S1_4B` + LoRA on KonIQ) 全量训练与评测（13:31–15:28）
- 命令：`bash scripts/run_b2_train.sh B3 2,3,4,5`
- 训练配置：与 B2 完全一致（`global_bs=32`, `epochs=5`, `lr=1e-4`, `lambda_vocab=0.05`）
- 训练总耗时：`107.02 min`（每 epoch ~19.2 min + 2.1 min KONIQ 验证），峰值显存 `9.85 GB`
- 关键 Loss 与验证里程碑（详见 [B3_train_eval.log](./2026-12-08_baseline_runs/B3_train_eval.log) 与 [B3_train_log.json](./2026-12-08_baseline_runs/B3_train_log.json)）：
  - `E1 step 1`: `loss=0.3455 (kl=0.2915, vocab=1.0793)` -> `E1 end`: `KONIQ SRCC=0.9258`
  - `E2 step 440`: `loss=0.0829 (kl=0.0497)` -> `E2 end`: **`KONIQ SRCC=0.9320`** *(saved `best_lora`)*
  - `E3 step 660`: `loss=0.0695 (kl=0.0368)` -> `E3 end`: `KONIQ SRCC=0.9319` (`PLCC_4p=0.9480`)
  - `E4 step 880`: `loss=0.0476 (kl=0.0169)` -> `E4 end`: `KONIQ SRCC=0.9291`
  - `E5 step 1105`: `loss=0.0396 (kl=0.0095)` -> `E5 end`: `KONIQ SRCC=0.9287`
- 全量合并评测（`best_lora`）：KONIQ `0.9320` | LIVE-W `0.8721` | AGIQA3K `0.7851` | KADID10K `0.7317` | Avg `0.8302`
- Git commit：`5beb59a` (`results: add B3 (SingVL_S1_4B + LoRA on KonIQ) and final B0-B3 comparison`)

---

## 3. 归档记录文件清单（`logs/2026-12-08_baseline_runs/`）

| 文件 | 说明 |
| :--- | :--- |
| [B2_train_eval.log](./2026-12-08_baseline_runs/B2_train_eval.log) | B2 全量训练与评测完整清洗日志（去除进度条刷新） |
| [B3_train_eval.log](./2026-12-08_baseline_runs/B3_train_eval.log) | B3 全量训练与评测完整清洗日志（去除进度条刷新） |
| [B2_train_log.json](./2026-12-08_baseline_runs/B2_train_log.json) | B2 逐 epoch KONIQ 验证结构化指标 JSON |
| [B3_train_log.json](./2026-12-08_baseline_runs/B3_train_log.json) | B3 逐 epoch KONIQ 验证结构化指标 JSON |
| [B0_qwen35_4b_zs_summary.json](./2026-12-08_baseline_runs/B0_qwen35_4b_zs_summary.json) | B0 全库评测结构化指标 |
| [B1_singvl_s1_4b_zs_summary.json](./2026-12-08_baseline_runs/B1_singvl_s1_4b_zs_summary.json) | B1 全库评测结构化指标 |
| [B0p_qwen25vl_7b_zs_summary.json](./2026-12-08_baseline_runs/B0p_qwen25vl_7b_zs_summary.json) | B0' 全库评测结构化指标 |
| [B2_qwen35_4b_lora_koniq_summary.json](./2026-12-08_baseline_runs/B2_qwen35_4b_lora_koniq_summary.json) | B2 全库评测结构化指标 |
| [B3_singvl_s1_4b_lora_koniq_summary.json](./2026-12-08_baseline_runs/B3_singvl_s1_4b_lora_koniq_summary.json) | B3 全库评测结构化指标 |
