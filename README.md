# STAR 论文复现与毫米波感知探索

这是计算机网络课程的复现实验。从作者公开的 DISC 毫米波信道冲激响应（CIR）出发，重新训练 STAR 和基线，复现论文 VI-C 至 VI-G 的重建、识别、消融、跨房间和开销评估。扩展实验比较了同一缺失率下的突发缺失，并测试了历史窗口全部无观测时的回退方案。

## 课程材料

| 材料 | 入口 |
| --- | --- |
| 实验报告 | [PDF](report/STAR_实验报告.pdf) · [Typst 源文件](report/STAR_实验报告.typ) |
| 课堂汇报 | [PPTX](slides/STAR_研究复现与探索.pptx) · [生成脚本](slides/build-star-slides.cjs) |
| 课堂演示 | [同一条测试序列的八种谱图](results/full-zenodo/analysis/evidence/spectra-90.pdf) |
| 正式实验 | [主表与原文对照图](results/full-zenodo/analysis/paper-results.pdf) · [主结果 CSV](results/full-zenodo/analysis/paper-comparison.csv) · [消融](results/full-zenodo/analysis/evidence/ablation-90.pdf) · [跨房间](results/cross-room-full/) |
| 探索性实验 | [点状与块状缺失](results/full-zenodo/analysis/paired-robustness.pdf) · [空窗口分层](results/full-zenodo/analysis/evidence/gap-history.pdf) · [回退结果](results/full-zenodo/analysis/evidence/gap-prior-summary.csv) · [受试者留出试跑](results/exploration-pilot/实验记录.md) |
| 复现材料 | [训练与分析代码](src/) · [公开包数据清单](data/disc-zenodo/archive-inventory.csv) · [正式划分](results/full-zenodo/split.json) · [论文图源](references/paper-figures/sources.json) |

报告沿用浙江大学实验报告模板，指导老师与同组成员可通过 Typst 编译参数填写。

## 主要发现

- **90% 逐窗缺失。** STAR 的 RMSE 为 0.151、SSIM 为 0.460、micro-F1 为 0.885。IHT 的对应结果为 0.202、0.112、0.787。论文 Table IV 的 STAR 对应值为 0.121、0.536、0.773。
- **跨房间。** 固定 STAR 权重和 DISC 分类器，90% 缺失下，micro-F1 从已见房间的 0.524 降到新房间的 0.484。只用已见房间完整谱训练的分类器，在新房间的完整谱和 STAR 重建谱上分别得到 0.941 与 0.198。
- **突发缺失与回退。** 90% 缺失、16 点块下，混合掩码训练使平均 RMSE 下降 0.0093。对连续空窗使用训练集平均谱后，全量测试的 micro-F1 从 0.841 升至 0.891，SSIM 从 0.726 降至 0.646。单受试者留出试跑的 micro-F1 从 0.653 降至 0.613。

公开包有 433 条符合命名规则的序列，依照作者滑窗条件排除 1 条过短序列后，按序列划分为 345 条训练、4 条验证、83 条测试。论文记录了 416 条序列，原始清单及其划分未公开查得。原论文主表对照保留两个 CNN 口径，发布代码的卷积层保存在普通列表中，只更新全连接层。主表基于注册并训练卷积层的版本，发布版结果保存在 `results/full-zenodo/eval-paper/f1.csv`。

## 检出与复跑

仓库使用子模块固定作者代码提交 `f9d3c2f34ba3fd4d776a7beb48dbe4cc7a8cedb8`。检出后在仓库根目录初始化子模块。

```bash
git submodule update --init
```

完整复跑使用 Linux、Python 3.10、PyTorch 2.7.1。正式实验使用 CUDA 12.6 构建。准备对应 PyTorch 安装后，再安装项目依赖。完整运行需要网络和约 70 GB 可用空间。

```bash
python -m pip install -r src/requirements-full.txt
PYTHONPATH="$PWD/vendor/STAR:$PWD/src" python -m unittest discover -s src/tests -v
bash src/run_full.sh
```

流程按公开 ZIP 的字节范围获取原始样本并校验 CRC，随后预处理、训练、评估并出图。它会按需获取独立跨房间 ZIP。训练按轮保存可恢复状态，评估按原始测试序列缓存。默认写入 `runs/full-zenodo/` 与 `runs/cross-room-full/`。同一配置用相同目录可接着跑，可用 `STAR_RESULTS_ROOT` 另选输出目录。当前阶段记录在 `logs/full-pipeline.status`。

正式结果快照在 `results/`，包含数据划分、训练配置、聚合和逐序列指标、证据图与图源。原始序列、滑窗特征、模型权重、逐裁片预测、临时日志及中间数组由 `.gitignore` 排除。独立检出可以读取报告、PPT 和结果图表。重新训练或生成依赖逐窗数组的分析时，用上面的完整流程恢复所需数据。

### 重编报告和汇报

Typst 报告采用 0.14.2 编译。PPTX 生成脚本使用 Node.js 和 `pptxgenjs`，使用随仓库整理的图表和原论文图源。

```bash
typst compile report/STAR_实验报告.typ report/STAR_实验报告.pdf
npm install --no-save --no-package-lock pptxgenjs
node slides/build-star-slides.cjs
```

为报告添加元数据时，可在 `typst compile` 命令中加 `--input teacher=姓名` 和 `--input teammates=成员列表`。项目内生成的 PDF 和 PPTX 已可直接打开。

## 来源

- [STAR 原文，IEEE JSTSP 18(5)，812–827](https://doi.org/10.1109/JSTSP.2024.3408041)
- [作者代码](https://github.com/rmazzier/STAR)
- [公开 DISC uniform_7subj 压缩包](https://doi.org/10.5281/zenodo.21836653)
- [作者发布的独立跨房间 ZIP](https://drive.google.com/file/d/1ZNPg9XFOOnfPzi-IZH3hiux8WvO0YlZH/view)
