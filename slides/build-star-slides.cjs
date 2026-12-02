const pptxgen = require('pptxgenjs');
const path = require('node:path');
const fs = require('node:fs');

const root = path.resolve(process.argv[2] || path.join(__dirname, '..'));
const out = path.resolve(process.argv[3] || path.join(__dirname, 'STAR_研究复现与探索.pptx'));
const team = JSON.parse(fs.readFileSync(path.join(root, 'report', 'team.json'), 'utf8'));
const memberNames = team.map(member => member.name);
const paper = name => path.join(root, 'references', 'paper-figures', name + '.png');
const analysis = name => path.join(root, 'results', 'full-zenodo', 'analysis', name + '.png');

const pptx = new pptxgen();
pptx.layout = 'LAYOUT_WIDE';
pptx.lang = 'zh-CN';
pptx.title = 'STAR 论文复现与毫米波感知探索';
pptx.author = memberNames.join('、');
pptx.subject = '计算机网络课程研究复现';
pptx.theme = {
  headFontFace: 'Noto Sans CJK SC',
  bodyFontFace: 'Noto Sans CJK SC',
  lang: 'zh-CN',
};

const W = 13.333, H = 7.5;
const C = { navy: '102842', blue: '205E8D', light: '9FCAEC', ink: '1A2835', muted: '45586A',
  line: 'D2DDE6', paper: 'FFFFFF', pale: 'EEF4F8', teal: '167A71', rust: '964A35' };
const shapes = pptx.ShapeType;
const font = 'Noto Sans CJK SC';
let number = 0;

function label(s, value, x, y, w, h, opt = {}) {
  s.addText(value, { x, y, w, h, margin: 0, fontFace: font, fontSize: 17,
    color: C.ink, valign: 'mid', breakLine: false, ...opt });
}
function rule(s, x1, x2, y, color = C.line, width = 0.75) {
  s.addShape(shapes.line, { x: x1, w: x2 - x1, y, h: 0, line: { color, width } });
}
function visual(s, file, x, y, w, h) {
  const bytes = fs.readFileSync(file);
  const ratio = bytes.readUInt32BE(16) / bytes.readUInt32BE(20);
  const width = Math.min(w, h * ratio);
  const height = width / ratio;
  s.addImage({
    path: file, altText: path.basename(file, '.png'),
    x: x + (w - width) / 2, y: y + (h - height) / 2, w: width, h: height,
  });
}
function base(section, title, sub, source) {
  const s = pptx.addSlide();
  number += 1;
  s.background = { color: C.paper };
  label(s, section, .68, .39, 10.9, .26, { fontSize: 11, bold: true, color: C.blue, charSpacing: .8 });
  label(s, title, .68, .83, 12, .57, { fontSize: 30, color: C.navy, bold: true });
  if (sub) label(s, sub, .69, 1.54, 11.92, .42, { fontSize: 13.5, color: C.muted });
  rule(s, .69, 12.65, 7.02);
  label(s, source, .69, 7.10, 11.6, .22, { fontSize: 9, color: C.muted });
  label(s, String(number).padStart(2, '0'), 12.18, 7.09, .47, .25, {
    align: 'right', fontSize: 10, color: C.blue, bold: true });
  return s;
}
function fact(s, heading, body, x, y, w, options = {}) {
  const { color = C.blue, size = 16, height = .69 } = options;
  label(s, heading, x, y, w, .38, { fontSize: 19, bold: true, color });
  label(s, body, x, y + .48, w, height, { fontSize: size, valign: 'top', color: C.ink });
}
function notes(s, value) { s.addNotes(value); }
function table(s, matrix, x, y, widths, height, emphasis = []) {
  let rowY = y;
  matrix.forEach((row, rowIndex) => {
    const isHead = rowIndex === 0;
    const isEmphasis = emphasis.includes(rowIndex);
    const total = widths.reduce((a,b) => a+b, 0);
    if (isHead || isEmphasis) s.addShape(shapes.rect, {
      x, y: rowY, w: total, h: height, line: { transparency: 100 },
      fill: { color: isHead ? C.navy : C.pale } });
    let cellX = x;
    row.forEach((v, column) => {
      label(s, v, cellX + .13, rowY + .04, widths[column] - .26, height - .08, {
        fontSize: isHead ? 13.5 : 17, align: column === 0 ? 'left' : 'center',
        color: isHead ? C.paper : isEmphasis ? C.blue : C.ink, bold: isHead || isEmphasis,
      });
      cellX += widths[column];
    });
    if (!isHead) rule(s, x, x + total, rowY + height);
    rowY += height;
  });
}

{
  const s = pptx.addSlide(); number += 1;
  s.background = { color: C.navy };
  label(s, '浙江大学　计算机网络课程汇报', .83, .69, 10, .35,
    { fontSize: 14, color: C.light, bold: true });
  label(s, 'STAR', .78, 1.42, 7.2, 1.23,
    { fontSize: 83, color: 'FFFFFF', bold: true });
  label(s, '稀疏微多普勒重建的复现与探索', .84, 2.85, 12.0, .72,
    { fontSize: 32, color: 'FFFFFF', bold: true });
  rule(s, .85, 12.46, 4.00, '6C8CAB', .75);
  label(s, 'Attention-Refined Unrolling for Sparse Sequential\nMicro-Doppler Reconstruction', .85, 4.39, 11.50, 1.03,
    { fontSize: 20, color: 'C2D6E7' });
  label(s, memberNames.join('　'), .85, 5.62, 11.3, .45,
    { fontSize: 17, color: 'FFFFFF', bold: true });
  label(s, 'Mazzieri、Pegoraro 与 Rossi　IEEE JSTSP 2024', .85, 6.47, 11.3, .34,
    { fontSize: 13, color: C.light });
  notes(s, '约 25 秒。本报告先说明为何尽量复用通信包中的 CIR，再展示公开 DISC 全量复现。后半段讨论跨房间和突发丢包。全程约 15 分钟，含约 2 分钟的缓存谱图演示。');
}

{
  const s = base('问题与方法', '通信包到达不规则，微多普勒如何重建？',
    '毫米波通信系统利用收到的 CIR 估计人体运动。额外测量会占用通信符号。',
    '右图  Mazzieri 等，IEEE JSTSP 2024，Fig. 1，论文原图。');
  visual(s, paper('fig01-processing-chain'), 5.43, 2.13, 6.92, 4.50);
  fact(s, '观测', '从真实通信包获取信道冲激响应（CIR）。', .7, 2.25, 4.48);
  fact(s, '重建', '从各窗的稀疏观测恢复随时间变化的微多普勒谱。', .7, 3.69, 4.48);
  fact(s, '下游任务', '用同一个 CNN 读取重建谱图，预测四类人体活动。', .7, 5.14, 4.48);
  notes(s, '约 55 秒。微多普勒是运动部位引起的反射频率随时间的变化，例如行走时躯干与腿的频率分量不同。图中从不完整信道观测进入 STAR，经谱重建后才做分类。');
}

{
  const s = base('问题与方法', '一次 LIHT 更新，六个历史窗参与注意力',
    '用稀疏先验约束当前窗，用时间依赖修正当前谱。', '左图  Mazzieri 等，IEEE JSTSP 2024，Fig. 2，论文原图。');
  visual(s, paper('fig02-architecture'), .68, 2.12, 7.00, 4.26);
  fact(s, 'A   参数化硬阈值更新', '基于观测的残差更新系数，只保留幅值最大的分量。', 8.10, 2.18, 4.40, { size: 15 });
  fact(s, 'B   历史注意力', '当前谱用作查询，历史谱提供键和值。', 8.10, 3.65, 4.40, { size: 15 });
  fact(s, 'C   谱更新', '历史摘要控制加法项与逐元素乘法项。', 8.10, 5.10, 4.40, { size: 15 });
  notes(s, '约 65 秒。A_t 是逆傅里叶字典在观测时间处的子矩阵，经典 IHT 将系数沿残差梯度更新后做 Top-K。展开一次并学习参数得到 LIHT。图 B 读六个历史输出，图 C 除添加历史信号，也能调整当前频率成分的增益。训练时系数损失权重 0.1、谱损失权重 0.9。');
}

{
  const s = base('复现协议', '从公开 DISC 原始 CIR 重训并复测',
    '相同原始序列只进入一个集合。划分种子 123，模型训练种子 0。', '右图  Mazzieri 等，IEEE JSTSP 2024，Fig. 3，论文原图。');
  visual(s, paper('fig03-sliding-windows'), 6.16, 2.20, 6.19, 4.18);
  fact(s, '432 条有效序列，7 位受试者', '公开包 433 条，1 条过短。训练 345、验证 4、测试 83。', .71, 2.21, 5.19);
  fact(s, '64 点窗口，步长 32 点', '以完整 IHT 谱作参考，逐窗生成缺失掩码。', .71, 3.73, 5.19);
  fact(s, '七种方法与八种 STAR 设置', '同时保留发布版 CNN 和训练全部卷积的 CNN。', .71, 5.25, 5.19);
  notes(s, '约 65 秒。四类为行走、跑步、坐下、手部动作。论文报告 416 条，当前公开包匹配 433 条，原清单未找到。对训练集中的跑步序列重采样，使每轮实际处理 468 条。重建模型逐窗 Adam，共 5 轮。作者 CNN 的卷积层存放在普通列表，未被优化器登记，因此并行评估两种版本。');
}

{
  const s = base('核心结果', '90% 缺失时，STAR 保留了更多动作信息',
    '正式对照使用 83 条测试序列，分类基于同一批 736 个裁片。', '左图  Mazzieri 等，Fig. 7。右表  论文 Table IV 与本次公开数据结果。');
  visual(s, paper('fig07-paper-micro-f1'), .72, 2.45, 6.53, 3.78);
  table(s, [['90% 缺失', 'RMSE', 'SSIM', '微 F1'],
    ['原论文 STAR', '0.121', '0.536', '0.773'],
    ['本次 STAR', '0.151', '0.460', '0.885'],
    ['本次 IHT', '0.202', '0.112', '0.787'],
  ], 7.58, 2.47, [2.0, 1, 1, 1], .60, [2]);
  label(s, '同一 STAR 重建谱，换用发布版 CNN 后微 F1 为 0.834。', 7.59, 5.22, 4.94, .94,
    { fontSize: 16.5, color: C.muted });
  notes(s, '约 75 秒。先对照本次 STAR 与同协议 IHT。90% 时 RMSE 相对下降 25.5%，micro-F1 提高 9.78 个百分点。再对照论文，STAR 重建差于原文数值，F1 高于原文。样本清单、划分和分类头存在差别，不能把原文和本次的结果差异归因于单一变量。论文 Fig. 7 作者 LaTeX 引用的是 micro-F1 图。');
}

{
  const s = base('核心结果', '随着观测减少，STAR 的优势扩大',
    '同一名义缺失率下，各方法使用相同逐窗掩码，至少保留 3 个观测。', '本次公开全量复现。黑色虚线来自原论文 Table IV。');
  visual(s, analysis('paper-results'), .69, 2.25, 11.95, 4.02);
  label(s, '50% 缺失时 IHT 的 RMSE 更低。75% 与 90% 时，STAR 的 RMSE 均低于 IHT。',
    .72, 6.43, 11.76, .33, { fontSize: 16.5, color: C.blue, bold: true });
  notes(s, '约 55 秒。选择三个指标以区别像素误差、局部结构和下游识别。50% 时 IHT 的 RMSE 为 0.046，STAR 为 0.056。75% 时 STAR 为 0.082，IHT 约 0.101。90% 开始大幅分离。图中 OMP 的 SSIM 与 F1 排序不同，也体现指标敏感性。');
}

{
  const s = base('演示', '同一条手部动作序列的八幅谱图',
    'HANDS_1_10　名义缺失 90%，实际缺失 90.1%。各图共用归一化色标。', '正式测试缓存  PERSON1/HANDS_1_10.mat，掩码种子 0。');
  visual(s, analysis('evidence/spectra-90'), .72, 2.04, 11.87, 4.73);
  notes(s, '约 2 分钟。先看左上角完整 IHT，指出零频附近的主能量和间歇的动作频带。对照同一掩码下的 STAR、DUST、IHT 和其他基线。直接打开 results/full-zenodo/analysis/evidence/spectra-90.pdf 可放大对比。项目根目录运行 python src/analyze_results.py results/full-zenodo --published-star references/table-iv-star.csv 可从已经保存的正式缓存重新生成全套图表，不必下载或重训。');
}

{
  const s = base('方法消融', '去掉注意力后，谱结构明显受损',
    '90% Bernoulli 缺失下比较历史窗长度、注意力和更新分支。', '正式测试 n = 83。误差条为测试序列间标准误。');
  visual(s, analysis('evidence/ablation-90'), .72, 2.15, 9.03, 4.44);
  fact(s, '注意力', '移除后 SSIM 由 0.460 降至 0.324。', 10.00, 2.52, 2.45, { size: 15.5, height: .95 });
  fact(s, '更新分支', '仅乘法版本的 RMSE 为 0.120，SSIM 为 0.601。', 10.00, 4.45, 2.45, { size: 15.5, height: 1.10 });
  notes(s, '约 60 秒。观察历史从 1 到 6 时 SSIM 由 0.376 到 0.460，9 窗达到 0.476。仅乘法在这个测试条件优于最终配置。评估设置固定在同一个公开数据划分和训练种子，避免把单个消融结果解释成一般规律。');
}

{
  const s = base('跨房间复测', '重建误差接近，分类表现随训练域变化',
    '171 条真实轨迹。固定 DISC 训练的 STAR，分别评估已见房间与新房间。', '正式跨房间结果。重建误差条按试次均值求标准误。');
  visual(s, analysis('evidence/cross-room'), .70, 2.13, 11.93, 4.00);
  label(s, '新房间的完整谱分类微 F1 为 0.941（已见房间训练），输入 STAR 稀疏谱时为 0.198。',
    .74, 6.28, 11.73, .53, { fontSize: 16, color: C.blue, bold: true });
  notes(s, '约 70 秒。已见房间与新房间分别包含 106 与 65 条轨迹，重复轨迹按试次汇总。STAR 的 RMSE 分别为 0.112 与 0.116。固定 DISC 分类器时，STAR 重建谱的两房间 micro-F1 是 0.524 与 0.484。在已见房间完整谱上训练 CNN 后，主要观察新房间两个输入条件下的强烈差异。当前实验无法单独确定域差异的来源。');
}

{
  const s = base('探索一　丢包时间结构', '相同总缺失率，集中丢包留下大量空窗',
    '先在 CIR 时间轴生成共享掩码，再切成重叠窗口。保留块长度为 1、4、16、32。', '正式测试 n = 83，三掩码种子。95% 区间基于 7 位受试者的聚类重采样。');
  visual(s, analysis('paired-robustness'), .70, 2.16, 9.04, 4.30);
  fact(s, '90% 总缺失', '全空窗口从单点掩码的 0.10% 增至 16 点块的 65.5%。',
    9.86, 2.48, 2.68, { size: 15, height: 1.20 });
  fact(s, '混合掩码训练', '16 点块下，RMSE 下降 0.0093，SSIM 提高 0.0918。',
    9.86, 4.62, 2.68, { size: 15, height: 1.11 });
  notes(s, '约 80 秒。“块长”是连续保留观测的块，保留块间形成聚集缺失。测试按相同总缺失率控制预算。混合训练使约半数训练序列使用 16 点块，另一半使用作者的 Bernoulli。90% 16 点块的 RMSE 配对差区间为 −0.0107 至 −0.0079。单点掩码区间跨零，75% 单点时混合训练的 SSIM 下滑。');
}

{
  const s = base('探索二　连续空窗', '历史也全空时，STAR 输出固定谱',
    '在当前窗没有观测的情况下，按前六窗是否有观测分组。', '正式测试 n = 83。每点为各序列在分层内的平均窗 RMSE。');
  visual(s, analysis('evidence/gap-history'), .71, 2.08, 8.56, 4.62);
  fact(s, '触发条件', '当前窗及前 6 个历史窗均无观测。', 9.49, 2.48, 3.03, { size: 15.5 });
  fact(s, '训练均值回退', '用训练集完整谱的逐频点均值替换触发窗口。', 9.49, 4.37, 3.03,
    { size: 15.5, height: 1.18 });
  notes(s, '约 55 秒。标准 STAR 与混合训练 STAR 在长断档中各自的最大输出偏差均为 0。实现上，零输入下 LIHT 输出为零，且没有可用历史谱时更新退化为归一化偏置。全空子组中混合训练谱的序列平均窗 RMSE 为 0.177，训练平均谱为 0.155。');
}

{
  const s = base('探索二　回退效果', '回退降低 RMSE，SSIM 下降',
    '90% 缺失、16 点块。83 条测试序列，三个种子，每种子 736 个分类裁片。', '结果来自 gap-prior-summary.csv。表中各指标在三个测试掩码种子上取平均。');
  table(s, [['方法', 'RMSE ↓', 'SSIM ↑', 'micro-F1 ↑'],
    ['标准 STAR', '0.1686', '0.634', '0.277'],
    ['混合训练 STAR', '0.1593', '0.726', '0.841'],
    ['混合训练 + 长断档回退', '0.1540', '0.646', '0.891'],
  ], .73, 2.33, [4.45, 2.48, 2.48, 2.48], .69, [3]);
  fact(s, '全量划分', '回退后微 F1 提高 4.94 个百分点，SSIM 下降 0.080。',
    .77, 5.49, 5.57, { size: 15.5 });
  fact(s, '受试者 4 留出试跑', '回退后微 F1 从 0.653 降至 0.613。',
    7.02, 5.49, 5.57, { size: 15.5, color: C.rust });
  notes(s, '约 65 秒。全量序列划分的所有受试者在训练和测试均有记录。较早的试跑则完整留出一个受试者，使用不同训练集和拟合 CNN。两者的回退指标方向不一致，因此不能认定回退可以普遍改善识别。混合训练本身在这两个实验中均降低长块条件的 RMSE。');
}

{
  const s = base('代价与结论', '低观测预算可以工作，时序和域仍决定识别效果',
    '在公开全量实验中分别验证重建、下游分类和通信代理指标。', '开销为离线估算。参数数值来自正式模型配置。');
  table(s, [['90% 缺失点', 'STAR', '迭代 IHT'],
    ['微 F1', '0.885', '0.787'],
    ['满足 0.75 阈值所需观测', '7 次/窗', '7 次/窗'],
    ['估算附加符号占比', '1.89%', '1.89%'],
  ], .71, 2.41, [4.25, 1.55, 1.55], .61, [1]);
  fact(s, '24,640 个参数', '最终 STAR 的 FP32 权重约 96.3 KiB。', 8.49, 2.58, 3.96,
    { size: 16.0 });
  fact(s, '数据与适用范围', '公开档案与论文划分有差异。物理窗固定 64 点，通信开销未在收发机上实测。',
    8.49, 4.33, 3.96, { size: 15.5, height: 1.21 });
  label(s, '实际系统还需考虑连续丢包，以及用何种谱图训练分类器。',
    .74, 6.24, 11.7, .47, { fontSize: 17, bold: true, color: C.blue });
  notes(s, '约 55 秒。7 次来自 ceil(64 × 10%)，每次 768 个附加训练符号，基数为 27,904 个原有符号，开销为 5376/(27904+5376)。STAR 与 IHT 在此次网格都满足同一门槛，因此在这个离线口径下得到相同开销。完成的公开实验涵盖论文 VI-C 至 VI-G，跨房间与突发丢包提示感知性能受观测形态与分类域共同影响。');
}

{
  const s = base('参考资料', '论文、数据与复跑入口',
    '', '论文原图均保留出处。正式图表和数据清单在课程项目目录。');
  fact(s, 'STAR 原文', 'Mazzieri, Pegoraro & Rossi. IEEE JSTSP 18(5), 812–827, 2024.\nDOI 10.1109/JSTSP.2024.3408041',
    .73, 2.07, 11.72, { size: 16, height: .82 });
  fact(s, '作者代码与数据', 'github.com/rmazzier/STAR　·　DISC Zenodo 10.5281/zenodo.21836653',
    .73, 3.76, 11.72, { size: 16 });
  fact(s, '项目命令与正式结果', 'bash src/run_full.sh\nresults/full-zenodo/analysis/　　results/cross-room-full/',
    .73, 5.18, 11.72, { size: 16, height: .85 });
  notes(s, '参考页，通常留作答疑。数据包含公开档案及作者另行发布的跨房间轨迹。作者实现固定提交 f9d3c2f34ba3fd4d776a7beb48dbe4cc7a8cedb8。论文图 1、2、3、7 来自对应 LaTeX 源文件。');
}

pptx.writeFile({ fileName: out }).catch(error => { console.error(error); process.exitCode = 1; });
