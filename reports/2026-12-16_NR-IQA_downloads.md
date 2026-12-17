# Jev-IQA 数据盘点与下载清单 · 2026-12-16

以 [Jev-IQA 现有结果](../results/baseline_comparison.md) 和 [DeQA-Score 补充材料表格](https://openaccess.thecvf.com/content/CVPR2025/supplemental/You_Teaching_Large_Language_CVPR_2025_supplemental.pdf#page=3) 为基准。优先级按 KonIQ 单库训练后验证跨域泛化的用途排列。

## 已有数据

项目根目录为 `/data/langqingqian/scrst`，四库位于 `data/Data-DeQA-Score/`。逐条核对现有 train/test JSON 中的图片路径，缺失 0 张。下表按标注统计，未逐图解码。

| 目录 | 有评分的图片 | 当前测试清单 | 备注 |
|---|---:|---:|---|
| KONIQ | 10,073 | 2,010 | 训练清单 7,046 张，另有 1,017 张未计入这两个清单，划验证集前需核对原始划分 |
| LIVE-WILD | 1,162 | 1,162 | LIVE Challenge / CLIVE / LIVEC |
| KADID10K | 10,125 | 2,000 | 其余 8,125 张在训练清单，纯 KonIQ 模型可另报全库结果 |
| AGIQA3K | 2,982 | 2,982 | 生成图质量 |

## 可复用的本地标注

`/data/langqingqian/flow/Data-DeQA-Score/` 下已有八库标注。第一批四库在此仅有元数据，测试 JSON 已读取，共 10,730 条。DiffBIR 中的 bid 示例目录仅 3.2 MB，不按完整 BID 计。

| 数据集 | metas 下的测试文件 | 测试张数 | JSON 要求的图片路径示例 |
|---|---|---:|---|
| CSIQ | test_csiq_866.json | 866 | CSIQ/images/dst_imgs/awgn/1600.AWGN.1.png |
| TID2013 | test_tid2013_3k.json | 3,000 | TID2013/images/distorted_images/I01_01_1.bmp |
| SPAQ | test_spaq_2k.json | 2,224 | SPAQ/images/00001.jpg |
| PIPAL | test_pipal_5k.json | 4,640 | PIPAL/images/Distortion_1/A0006_00_00.bmp |

## 待下载

文件名和十进制压缩包大小取自 [IQA-PyTorch 镜像](https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets/tree/main)。勾选前需确认图片和标注均可用。表中规模为常见全库或公开标注规模，实际评测条数以选定协议为准。

| 批次 | 数据集与来源 | 图片数 | 压缩包 | 大小 | 用途 |
|---|---|---:|---|---:|---|
| 1 | [CSIQ](https://qualinet.github.io/databases/image/categorical_image_quality_csiq_database/) | 866 | csiq.tgz | 379 MB | 经典合成失真 |
| 1 | [TID2013](https://qualinet.github.io/databases/image/tampere_image_database_tid2013/) | 3,000 | tid2013.tgz | 1.23 GB | 多类型、多强度失真 |
| 1 | [SPAQ](https://github.com/h4nwei/SPAQ) | 11,125 | spaq.tgz | 34.8 GB | 手机实拍，检验真实场景迁移 |
| 1 | [PIPAL](https://github.com/HaomingCai/PIPAL-dataset) | 23,200（公开训练部分） | pipal.tar | 5.84 GB | 超分、复原算法伪影 |
| 2 | [LIVE IQA Release 2](https://live.ece.utexas.edu/research/Quality/subjective.htm) | 779 | live.tgz | 721 MB | 传统基准，区别于 LIVE-WILD |
| 2 | [BID](https://github.com/zwx8981/UNIQUE#link-to-download-the-bid-dataset) | 586 | BID.zip | 457 MB | 真实模糊 |
| 2 | [FLIVE / LIVE-FB](https://github.com/niu-haoran/FLIVE_Database) | 39,810（整图） | flive.tgz | 5.41 GB | 社交图片，局部裁剪另计 |

第一批约 42.25 GB，第二批约 6.59 GB，合计约 48.84 GB，另留解压空间。若先做小规模验证，CSIQ 和 TID2013 合计仅 1.61 GB。若主要研究生成图泛化，另选 [AIGCIQA2023](https://github.com/wangjiarui153/AIGCIQA2023)，采用感知质量评分，将真实性、图文一致性分开报告。该库不计入合计。

## 分批下载命令

复用本地标注并下载压缩包，不解压。第一批使用 [DeQA-Score 标注](https://huggingface.co/datasets/zhiyuanyou/Data-DeQA-Score/tree/main)，本地四库目录保持不变。第二批需按原库标签另建 Jev-IQA JSON。

```bash
cd /data/langqingqian/scrst
root="$PWD/data/Data-DeQA-Score"
hf_bin="$PWD/envs/jev-iqa/bin/hf"
repo=chaofengc/IQA-PyTorch-Datasets

# 复用服务器已有标注，跳过目标目录中已有的文件
for db in CSIQ TID2013 SPAQ PIPAL; do
  mkdir -p "$root/$db/metas"
  cp -rn "/data/langqingqian/flow/Data-DeQA-Score/$db/metas/." "$root/$db/metas/"
done

# 第一批图片，可按需分开执行
"$hf_bin" download "$repo" csiq.tgz tid2013.tgz --repo-type dataset --local-dir "$root/_archives"
"$hf_bin" download "$repo" spaq.tgz pipal.tar --repo-type dataset --local-dir "$root/_archives"

# 第二批
"$hf_bin" download "$repo" live.tgz BID.zip flive.tgz --repo-type dataset --local-dir "$root/_archives"
```

解压前检查包内目录，按 JSON 的 image 字段组织图片，核对分数方向、重复记录和缺图。LIVE、CSIQ 等使用 DMOS 时统一为高分对应高质量。合成库只给模型输入失真图，若在库内划分训练和测试集，按参考图分组。保留原四库均值，另报八库结果，并注明训练库和测试划分。DeQA 多库训练结果与 KonIQ 单库迁移结果应分列。
