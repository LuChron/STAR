#import "template/lib.typ": *

#show: BL

#let ymd = "2026-12-02"
#let course = [计算机网络]
#let teacher = sys.inputs.at("teacher", default: "待填写")
#let exp-name = [STAR 论文复现与毫米波感知探索]
#let exp-name-short = [STAR 课程实验]
#let teammates = sys.inputs.at("teammates", default: "待填写")
#let shot(name, caption, width: 100%) = figure(
  image("assets/" + name + ".png", width: width),
  caption: caption,
)
#let result-table(columns, ..cells) = {
  set text(size: 10pt)
  table(
    columns: columns, align: (left, ..range(columns.len() - 1).map(_ => center)),
    inset: (x: 5pt, y: 5pt), stroke: 0.45pt + luma(165),
    fill: (_, y) => if y == 0 { rgb("#ebf1f7") } else { none },
    ..cells,
  )
}

#zju-cover(course: course, proj-name: exp-name, teacher: teacher, ymd: ymd)
#show: RP.with(course: course, proj-name: exp-name-short)

#set heading(numbering: none)
#show heading.where(level: 1): set text(size: 17pt, weight: "bold")
#show heading.where(level: 2): set text(size: 14pt, weight: "bold")
#show heading.where(level: 3): set text(size: 12pt, weight: "bold")
#show figure.caption: set text(size: 9.5pt)
#show raw: set text(size: 9pt)

#exp-info-chart(course: course, teacher: teacher, exp-name: exp-name, ymd: ymd)
#text(10pt)[同组成员　#teammates]

= 一、实验目的和要求

毫米波通信包可携带信道估计信息。用这些观测测量动作产生的微多普勒（μD）时，间歇的业务流量会在信道冲激响应（CIR）时间轴留下空洞。额外发送训练字段能补充感知观测，也会占用通信资源。STAR [1] 将一次迭代硬阈值更新与跨窗口注意力结合，从不完整的 CIR 重建 μD，再将谱图交给活动分类器。

本实验复现论文 VI-C 至 VI-G 的数值评估。我们对公开 DISC 原始数据重新预处理、训练和评估，比较重建误差及活动分类，复测历史窗、注意力及更新分支，分析跨房间表现与通信开销。扩展实验在同一条时间轴上生成点状和块状缺失，考察缺失的聚集程度、训练掩码和连续空窗口。

#shot("fig01-processing-chain", [从稀疏 CIR 到微多普勒重建与活动识别。引自 [1] Fig. 1。], width: 63%)

#pagebreak()
= 二、实验过程

== 2.1 稀疏重建与时间依赖

设 $h_t$ 为当前窗所见 CIR，$A_t$ 为从逆傅里叶字典抽取观测行得到的矩阵，$z_t$ 为稀疏多普勒系数。经典 IHT 以残差作梯度式更新，并用硬阈值算子 $H_K$ 保留幅值最大的 $K$ 项。其更新为
$ z^(k+1) = H_K(z^k + eta A_t^star (h_t - A_t z^k)). $
STAR 展开一次 IHT 更新，将其参数化得到 LIHT，并将当前谱向量作为查询，从最近的历史谱中提取注意力摘要。摘要通过仿射加法及逐元素乘法调节当前输出。作者最终配置使用 6 个历史窗，重建训练同时约束系数及 μD 谱，二者权重分别为 0.1 和 0.9 [1, 2]。

#shot("fig02-architecture", [STAR 的 LIHT、历史注意力及双分支更新。引自 [1] Fig. 2。], width: 83%)

== 2.2 数据准备及划分

公开 DISC 档案检得 433 条符合四类动作命名规范的 CIR 序列，涉及 7 位受试者 [3]。按 ZIP 成员的文件长度和 CRC 校验原始数据。沿用发布实现的 64 点窗口和 32 点步长。按其滑窗终止条件，`PERSON3/SITTING_3_12.mat` 仅有 64 个样本，无法生成有效窗，因此排除。其余 432 条先按路径排序，再按原始序列和划分种子 123 得到 345／4／83 条训练、验证、测试序列。四类动作为行走、跑步、坐下及手部动作。论文写明 416 条序列，当前公开档案与原文清单、固定划分之间存在差异。

完整窗口经 IHT 生成训练参考谱。训练中对跑步序列重采样，每轮处理 468 条序列，包含重复记录。模型训练 5 轮、按窗口更新 Adam，保留最后一轮权重。环境为 Python 3.10、PyTorch 2.7.1 与 CUDA 12.6 构建。经过逐窗更新等价性检查的配置使用 CUDA 图，DUST 使用 eager 路径。

#pagebreak()
== 2.3 比较口径

核心实验按发布代码逐窗生成 Bernoulli 观测掩码，并至少保留 3 个观测。本文比较 10%、30%、50%、75%、90% 名义缺失率，对齐论文时选取 50%、75%、90%。频谱误差按序列平均。四类动作 CNN 使用宽 200 列、步长 50 列的谱图裁片，测试共 736 个裁片。论文 Fig. 7 的 LaTeX 源文件使用 micro-F1 图，本报告以 micro-F1 对照，并保留宏平均、加权平均和各类别 F1。

发布 CNN 的六个卷积层保存在普通 Python 列表，未进入优化器参数列表。我们另外将卷积层放入 `ModuleList` 后训练 200 轮。两种分类头共享重建结果。下文主表使用注册卷积版本，发布版用于敏感性检查。完整 IHT 参考谱上的 micro-F1 分别为 0.981 和 0.940。

= 三、复现结果

== 3.1 高缺失率下的重建与分类

#result-table((0.85fr, 1.05fr, 0.9fr, 0.9fr, 0.9fr, 0.9fr, 0.9fr, 0.9fr),
  [*缺失*], [*方法*], [*RMSE*], [*SSIM*], [*微 F1*], [*RMSE 原文*], [*SSIM 原文*], [*微 F1 原文*],
  [50%], [STAR], [0.0564], [0.890], [0.981], [0.0545], [0.884], [0.881],
  [75%], [STAR], [0.0818], [0.741], [0.974], [0.0779], [0.745], [0.829],
  [90%], [STAR], [0.1506], [0.460], [0.885], [0.1213], [0.536], [0.773],
  [90%], [IHT], [0.2021], [0.112], [0.787], [—], [—], [—],
)
#v(3pt)
#text(9.5pt)[原文 STAR 数值来自 [1] Table IV。IHT 行给出本次实验的参考基线。]

50% 缺失时，IHT 的 RMSE 为 0.0461，低于 STAR 的 0.0564。90% 缺失时，STAR 相对 IHT 的 RMSE 降低约 25.5%，并提高 9.78 个百分点的 micro-F1。90% 缺失时的 STAR 重建弱于论文数值。注册版和发布版 CNN 的 STAR micro-F1 分别是 0.885 与 0.834。数据范围、测试划分及分类器实现均会影响对照，因此无法将与论文的 F1 差值归因给某一因素。

#shot("paper-results", [公开全量复现。虚线三点是论文 STAR 的 Table IV 数值。])

#pagebreak()
== 3.2 单条谱图、消融和通信代价

#shot("spectra-90", [同一测试序列 HANDS_1_10 的谱图。所有方法使用相同掩码和色标，实际缺失 90.1%。完整 IHT 为参考。])

#shot("ablation-90", [90% 缺失时的 STAR 消融。每项为 83 条测试序列的均值，误差条为序列间标准误。])

移除注意力后，RMSE 从 0.151 升至 0.200，SSIM 从 0.460 降至 0.324。历史窗长度从 1 增至 6 时 SSIM 从 0.376 升至 0.460，9 窗为 0.476。仅乘法版本在该条件得到 RMSE 0.120、SSIM 0.601，均优于双分支最终配置。消融采用同一固定训练种子。

最终模型有效参数为 24,640 个，FP32 参数占 98,560 B。以实测网格的 micro-F1 ≥ 0.75 估算通信开销时，STAR 与 IHT 均可选 90% 缺失点。64 样本窗取整后对应 7 次 CIR 观测。若 7 次均由附加训练提供、每次 768 个符号，则附加 5,376 符号。以 27,904 个原有符号为基数，附加符号占总数 1.89%。该值基于协议和网格近似，实际流量开销取决于天然可用的观测和业务负载。

#pagebreak()
== 3.3 跨房间重建与分类

采用发布方另行提供的 171 条真实轨迹，已见房间 106 条，新房间 65 条。固定 DISC 上训练的 STAR 权重，在相同的 90% 名义缺失条件下比较两房间。多条轨迹可能来自同一试次，重建误差条按试次均值求标准误。

#shot("cross-room", [跨房间结果。左两图比较 STAR 重建，右图比较完整 IHT 或 STAR 输入不同训练域分类器的表现。])

#result-table((1.6fr, 1.35fr, 1.4fr, 1.45fr),
  [*房间*], [*分类头训练域*], [*完整 IHT 微 F1*], [*STAR 90% 微 F1*],
  [已见], [DISC], [0.615], [0.524],
  [新房间], [DISC], [0.583], [0.484],
  [新房间], [已见房间完整谱], [0.941], [0.198],
)

STAR 的 RMSE 从已见房间的 0.1122 增到新房间的 0.1156，SSIM 从 0.524 降至 0.518。固定 DISC 分类器后，90% 缺失的 micro-F1 在新房间比已见房间低 4.04 个百分点。仅用已见房间完整谱训练的分类器在新房间完整谱输入上得到 0.941，在 STAR 稀疏重建谱上降到 0.198。完整谱训练域与重建谱测试域的联合变化值得关注。由于只比较了两种分类器训练协议，无法单独确定造成下降的原因。

= 四、进一步探索

== 4.1 相同缺失率下的突发缺失

在 CIR 原始时间轴上随机保留长度为 1、4、16 或 32 的连续块，再切成重叠窗口。相邻窗口共享的样本有一致的接收状态。固定总缺失率为 75% 或 90%，每种条件使用种子 17、52、83。混合训练的 STAR 在约一半训练序列上使用长度为 16 的块状掩码，其余使用原逐窗 Bernoulli 掩码，结构和训练轮次一致。

#pagebreak()
#shot("paired-robustness", [混合训练 STAR 相对标准 STAR 的配对指标变化。95% 区间按受试者聚类重采样，共 7 个簇。])

90% 总缺失率下，16 样本块造成约 65.5% 的窗口全空，单点掩码约为 0.10%。16 样本块下混合训练的平均 RMSE 下降 0.0093（95% 区间为 −0.0107 至 −0.0079），SSIM 提高 0.0918（0.0881 至 0.0953）。单点掩码的 RMSE 区间跨过零。75% 缺失率的单点掩码下，混合训练使 SSIM 下降约 0.0194。训练掩码的选取应考虑实际丢包的时间相关性。

== 4.2 历史也全空时的回退方案

把当前全空窗口按过去 6 个历史窗是否还有观测分组。若当前和历史均无观测，两种 STAR 的输出在所测窗口内分别完全恒定。该行为与实现的零输入传播一致。此时，训练集完整 IHT 谱的逐频点均值可作为简单回退。它只使用训练数据，且只在当前和过去 6 个窗全空时替换输出。

#shot("gap-history", [90% 缺失、16 样本块下的当前全空窗口。每个点为一条测试序列在相应分组的平均窗 RMSE。], width: 82%)

#pagebreak()
#result-table((2.15fr, 1fr, 1fr, 1fr),
  [*模型*], [*RMSE*], [*SSIM*], [*micro-F1*],
  [标准 STAR], [0.1686], [0.634], [0.277],
  [混合训练 STAR], [0.1593], [0.726], [0.841],
  [混合训练 + 长断档回退], [0.1540], [0.646], [0.891],
)
#v(3pt)
#text(9.5pt)[90% 缺失、16 样本块。83 条测试序列，每个掩码种子 736 个分类裁片，表内为三个种子的平均。]

在历史也全空的子组，混合训练谱的平均窗 RMSE 为 0.177，训练平均谱为 0.155。应用回退后，整段 RMSE 下降 0.0053，SSIM 下降 0.080，micro-F1 提高约 4.94 个百分点。分类收益未在先前留出受试者 4 的试跑中重现，该试跑中的 micro-F1 由 0.653 降到 0.613。试跑和正式实验使用不同的训练集、测试分布及拟合分类器。正式划分允许同一受试者出现在不同集合，因此完整数据的提升限于该划分。

= 五、实验结论与复跑

本次从公开原始 CIR 起步，完成了论文主表指标、消融、跨房间、参数量与通信开销量化。90% 逐窗 Bernoulli 缺失时，STAR 在本次数据划分上同时改善 IHT 的 RMSE、SSIM 与识别 F1。相同总缺失率下，丢包聚集会显著改变可用窗口比例。混合训练改善了高缺失、长块条件的重建指标，而基于训练平均谱的回退对重建误差、谱结构和下游分类产生不同影响。受试者和房间的独立影响有待控制变量并重复训练种子。实验固定原文 64 点物理窗，消融改变历史窗数。通信开销是离线估计，未在无线设备上实测。

从项目根目录运行 `bash src/run_full.sh`。全量数据清单、划分和模型检查点分别在 `data/disc-zenodo` 和 `results/full-zenodo`。主结果和逐裁片预测在 `eval-paper`，时间轴掩码结果在 `eval-exploration`。跨房间记录在 `results/cross-room-full`，图及其来源在 `results/full-zenodo/analysis`。现场演示可使用测试轨迹 HANDS_1_10 的缓存谱图，对照完整 IHT、STAR 和迭代 IHT，再换到同缺失率的块状掩码解释结果变化。

= 参考资料

#set text(size: 10pt)
[1] R. Mazzieri, J. Pegoraro, and M. Rossi. “Attention-Refined Unrolling for Sparse Sequential Micro-Doppler Reconstruction.” _IEEE Journal of Selected Topics in Signal Processing_, 18(5), 812–827, 2024. #link("https://doi.org/10.1109/JSTSP.2024.3408041")[DOI]

[2] STAR 作者参考实现。#link("https://github.com/rmazzier/STAR")[GitHub]。复现固定到 `f9d3c2f34ba3fd4d776a7beb48dbe4cc7a8cedb8`。

[3] DISC 数据发布，`uniform_7subj.zip`。#link("https://doi.org/10.5281/zenodo.21836653")[Zenodo]。#link("https://drive.google.com/file/d/1ZNPg9XFOOnfPzi-IZH3hiux8WvO0YlZH/view")[跨房间轨迹]。
