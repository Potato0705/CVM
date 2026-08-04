// 近两年教育AI与教育×Agent综述 — 导师汇报 PPT(具体版:带数字/发现 + 对比表)
const pptxgen = require("pptxgenjs");
const p = new pptxgen();
p.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
p.author = "WISE-PACE"; p.title = "近两年教育AI与教育×Agent综述(具体版)";

const W = 13.33, H = 7.5;
const C = {
  dark: "10243A", primary: "0E5A8A", teal: "127C8A", mint: "1FA97E",
  ink: "1F2A37", mute: "6B7C8F", card: "F5F8FB", border: "D5E0EA", white: "FFFFFF",
  hot: "D9533B", sat: "8A97A5", gap: "1FA97E", gold: "C8881F", rowA: "EAF1F7", rowB: "FFFFFF",
};
const FH = "Microsoft YaHei", FB = "Microsoft YaHei";
const sh = () => ({ type: "outer", color: "9AA7B4", blur: 5, offset: 2, angle: 135, opacity: 0.22 });

function bg(s, c) { s.background = { color: c }; }
function pageno(s, n) { s.addText(`${n}`, { x: W - 0.7, y: H - 0.42, w: 0.4, h: 0.3, fontFace: FB, fontSize: 9, color: C.mute, align: "right" }); }
function title(s, t, sub) {
  s.addText(t, { x: 0.55, y: 0.3, w: W - 1.1, h: 0.6, fontFace: FH, fontSize: 25, bold: true, color: C.primary, margin: 0 });
  if (sub) s.addText(sub, { x: 0.57, y: 0.92, w: W - 1.1, h: 0.32, fontFace: FB, fontSize: 12, color: C.mute, margin: 0 });
}
function circle(s, x, y, d, n, color) {
  s.addShape(p.shapes.OVAL, { x, y, w: d, h: d, fill: { color } });
  s.addText(String(n), { x, y, w: d, h: d, fontFace: FH, fontSize: 13, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
}
function pill(s, x, y, w, text, color) {
  s.addShape(p.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.3, rectRadius: 0.15, fill: { color } });
  s.addText(text, { x, y, w, h: 0.3, fontFace: FH, fontSize: 9.5, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
}
// 2-col detail table: [工作, 关键发现/数字]
function dtable(s, rows, y, hL, hR, colW, rowH) {
  const head = [[
    { text: hL || "工作(会议 · 编号)", options: { fill: { color: C.primary }, color: "FFFFFF", bold: true } },
    { text: hR || "关键发现 / 具体数字", options: { fill: { color: C.primary }, color: "FFFFFF", bold: true } },
  ]];
  const body = rows.map((r, i) => [
    { text: r[0], options: { fill: { color: i % 2 ? C.rowB : C.rowA }, color: C.ink, bold: true } },
    { text: r[1], options: { fill: { color: i % 2 ? C.rowB : C.rowA }, color: C.ink } },
  ]);
  s.addTable([...head, ...body], {
    x: 0.55, y: y || 1.45, w: 12.23, colW: colW || [4.5, 7.73],
    rowH: rowH || 0.66, fontFace: FB, fontSize: 11, valign: "middle",
    border: { type: "solid", pt: 0.5, color: C.border }, margin: [3, 6, 3, 6], autoPage: false,
  });
}
function stat(s, x, y, w, num, cap, color) {
  s.addShape(p.shapes.RECTANGLE, { x, y, w, h: 1.55, fill: { color: C.white }, line: { color: C.border, width: 1 }, shadow: sh() });
  s.addShape(p.shapes.RECTANGLE, { x, y, w, h: 0.08, fill: { color } });
  s.addText(num, { x, y: y + 0.18, w, h: 0.7, fontFace: FH, fontSize: 30, bold: true, color, align: "center", margin: 0 });
  s.addText(cap, { x: x + 0.12, y: y + 0.92, w: w - 0.24, h: 0.55, fontFace: FB, fontSize: 10.5, color: C.ink, align: "center", valign: "top", margin: 0 });
}

// ===== 1. Title =====
let s = p.addSlide(); bg(s, C.dark);
s.addShape(p.shapes.OVAL, { x: 10.6, y: -1.8, w: 4.6, h: 4.6, fill: { color: C.primary, transparency: 55 } });
s.addShape(p.shapes.OVAL, { x: 11.7, y: 4.3, w: 3.4, h: 3.4, fill: { color: C.teal, transparency: 58 } });
s.addText("教育 AI 研究进展", { x: 0.8, y: 1.7, w: 11, h: 0.5, fontFace: FH, fontSize: 16, color: C.mint, charSpacing: 2, margin: 0 });
s.addText("近两年(2024–2026)工作、热点\n与 教育 × Agent 交叉", { x: 0.8, y: 2.25, w: 11.6, h: 2.0, fontFace: FH, fontSize: 40, bold: true, color: C.white, lineSpacingMultiple: 1.05, margin: 0 });
s.addText("文献综述汇报(具体版:含代表工作的关键数字与发现)  ·  2026-06", { x: 0.82, y: 4.6, w: 11.5, h: 0.4, fontFace: FB, fontSize: 13.5, color: "AEC2D2", margin: 0 });

// ===== 2. 概览 =====
s = p.addSlide(); bg(s, C.white); title(s, "汇报概览", "三部分;每个方向给代表工作 + 具体结果,而非只给名字");
const ov = [
  { a: C.primary, n: "1", h: "教育 AI 八大方向", l: "2024–2026 工作与热点,按动量排序;每方向给代表工作 + 关键数字 + 成熟度" },
  { a: C.teal, n: "2", h: "教育 × Agent(重点)", l: "七子方向 + 评测基准对比表;用具体数字说明\"现在能做到什么、做不到什么\"" },
  { a: C.mint, n: "3", h: "趋势 + 可选方向", l: "跨领域趋势;数据集速查;中性列举可走方向(agent 优先),供老师定夺" },
];
ov.forEach((o, i) => {
  const x = 0.6 + i * 4.12;
  s.addShape(p.shapes.RECTANGLE, { x, y: 1.7, w: 3.85, h: 3.9, fill: { color: C.white }, line: { color: C.border, width: 1 }, shadow: sh() });
  s.addShape(p.shapes.RECTANGLE, { x, y: 1.7, w: 3.85, h: 0.09, fill: { color: o.a } });
  circle(s, x + 0.3, 2.0, 0.7, o.n, o.a);
  s.addText(o.h, { x: x + 0.26, y: 2.85, w: 3.4, h: 0.6, fontFace: FH, fontSize: 16, bold: true, color: C.primary, margin: 0 });
  s.addText(o.l, { x: x + 0.28, y: 3.5, w: 3.45, h: 1.9, fontFace: FB, fontSize: 12, color: C.ink, valign: "top", margin: 0 });
});
pageno(s, 2);

// ===== 3. 八大方向 + chart =====
s = p.addSlide(); bg(s, C.white); title(s, "教育 AI 八大方向(2024–2026)", "按研究动量排序(定性);右侧为相对热度示意");
const dnames = ["①LLM辅导与教学对齐及评测", "②GenAI学习效果(RCT)", "③教育专用基准/数据集", "④可信/安全/鲁棒", "⑤心理测量×LLM", "⑥LLM学习分析/EDM", "⑦多模态情感/参与", "⑧公平/偏见"];
const dline = ["核心论点:会解题≠会教学", "课堂RCT:+4~9pp,但效应不大", "EduBench/EssayJudge/SAS-Bench", "提示注入成功率0.7+;欧盟列高风险", "IRT/GRM 成评测通用语言(新)", "自调节学习检测·对话式KT", "有专门workshop;卡隐私", "AI检测器误伤非母语;DIF空白"];
dnames.forEach((d, i) => {
  const y = 1.6 + i * 0.66;
  s.addText(d, { x: 0.6, y, w: 4.8, h: 0.34, fontFace: FH, fontSize: 12.5, bold: true, color: C.ink, margin: 0, valign: "middle" });
  s.addText(dline[i], { x: 0.78, y: y + 0.31, w: 4.7, h: 0.3, fontFace: FB, fontSize: 9.5, color: C.mute, margin: 0 });
});
s.addChart(p.charts.BAR, [{ name: "动量", labels: ["①辅导教学", "②学习效果", "③基准数据", "④可信安全", "⑤心理测量", "⑥学习分析", "⑦多模态情感", "⑧公平偏见"], values: [10, 8, 8, 8, 7, 6, 5, 5] }], {
  x: 5.7, y: 1.5, w: 7.35, h: 5.4, barDir: "bar", chartColors: [C.teal], showValue: false, showLegend: false, showTitle: false,
  catAxisLabelColor: C.ink, catAxisLabelFontFace: FH, catAxisLabelFontSize: 11, valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, valAxisMaxVal: 11, valAxisMinVal: 0, barGapWidthPct: 50,
});
pageno(s, 3);

// ===== 4. 方向① 辅导与教学对齐(具体) =====
s = p.addSlide(); bg(s, C.white); title(s, "方向① LLM 辅导与教学对齐及评测(最热)", "统一论点:会解题 ≠ 会教学(problem-solving ≠ teaching)");
dtable(s, [
  ["MathTutorBench (EMNLP'25 oral, 2502.18940)", "7个教学任务+训练奖励模型(区分专家/新手84%);实证\"学科能力↔教学能力\"权衡"],
  ["BEA'25 辅导评测共享任务 (2507.10579)", "5赛道50+队;最佳macro-F1:错误识别0.72 / 定位0.60 / 引导0.58(最难)/ 可操作0.71"],
  ["MRBench (NAACL'25, 2412.09416)", "192对话/1596回答,提出被广泛引用的8维教学能力评测分类法"],
  ["LearnLM (Google, 2412.16429)", "\"教学法可指令化\";专家偏好优于GPT-4o(+31%)、Claude3.5(+11%)"],
  ["教学对齐RL (EMNLP'25, 2505.15607)", "在\"不给答案↔帮做对\"画帕累托;7B辅导≈LearnLM且无需人工标注"],
  ["Bridge (NAACL'24, 2310.10648)", "700段专家对话+决策模型脚手架→补救被偏好+76%,随机决策−97%"],
]);
s.addText("成熟度:热,评测基准/分类法快速收敛(MathDial/Bridge 成公共底座),已开始拥挤。", { x: 0.6, y: 6.75, w: 12, h: 0.35, fontFace: FB, fontSize: 11, italic: true, color: C.mute, margin: 0 });
pageno(s, 4);

// ===== 5. 方向② 学习效果 RCT(具体) =====
s = p.addSlide(); bg(s, C.white); title(s, "方向② GenAI 学习效果:最硬的因果证据(RCT)", "从态度问卷 → 严格随机对照;结论多为\"非劣 + 对弱者更有用\",而非大幅提升");
dtable(s, [
  ["Tutor CoPilot (Stanford, 2024, RCT)", "900辅导员/~1800学生;掌握度+4pp(p<0.01),对低水平辅导员的学生+9pp"],
  ["LearnLM 英国课堂RCT (2512.23633)", "N=165,每条消息经教师批准;即时补救与人类持平,迁移+5.5pp(66.2%vs60.7%);0有害、0.1%事实错误"],
  ["训练辅导提升学习结果 (2503.06424)", "DPO以\"预测学生做对率\"为奖励:0.49→0.65;⚠️ 在模拟学生上测,人工评一致性τ=0.06"],
  ["Meta分析 133项研究 (2509.22725)", "持续\"伙伴式\"使用收益更大;浅层工具式使用收益混杂"],
  ["反向证据 (BJET'24 等)", "\"认知卸载/元认知懒惰\";复杂证明题上GenAI单独不够"],
], 1.5, null, null, [4.5, 7.73], 0.78);
pageno(s, 5);

// ===== 6. 方向③ 基准/数据集(表) =====
s = p.addSlide(); bg(s, C.white); title(s, "方向③ 教育专用基准 / 数据集(正在\"抢地盘\")", "");
dtable(s, [
  ["SAS-Bench (2505.07247) ★我们的", "1030题/4109作答;专家逐步给分 + 65类错误标注;真实学科考试"],
  ["FoundationalASSIST (2602.00070)", "170万交互/5000学生;含完整题面+真实作答+所选错误项+课标对齐(信息最全)"],
  ["EduBench (2505.16160)", "9类场景/4000+情境/12评测维度;小模型在其上训练可逼近DeepSeek-V3"],
  ["EssayJudge (ACL'25, 2502.11916)", "面向多模态LLM的多粒度作文评分;篇章级最弱"],
  ["EduAgentBench (2605.14322)", "教育\"智能体\"基准(见第二部分);150任务/11模型"],
  ["MathTutorBench / BEA'25", "辅导\"教学能力\"评测的两大公共底座(MathDial/Bridge)"],
], 1.45, "基准 / 数据集", "规模 · 特点", [4.6, 7.63], 0.7);
s.addText("速记:基准窗口仍开但在收窄;\"又一个干净基准\"边际收益下降,带鲁棒性/效度维度的更有空间。", { x: 0.6, y: 6.8, w: 12, h: 0.35, fontFace: FB, fontSize: 11, italic: true, color: C.mute, margin: 0 });
pageno(s, 6);

// ===== 7. 方向④⑤(具体) =====
s = p.addSlide(); bg(s, C.white); title(s, "方向④ 可信/安全/鲁棒  ·  方向⑤ 心理测量 × LLM", "");
s.addText("④ 可信/安全/鲁棒(政策强推,测量缺位)", { x: 0.6, y: 1.4, w: 12, h: 0.35, fontFace: FH, fontSize: 14, bold: true, color: C.hot, margin: 0 });
dtable(s, [
  ["作文评分提示注入 (2605.06669)", "ASAP/SciEntsBank/EduBench/MMLU-Edu 攻击成功率0.73–0.82,伴明显分数膨胀"],
  ["谄媚 EduFrameTrap (2605.14604)", "GPT-5.2 与 Claude-4.5 谄媚率均≈14%;隐藏指令可抬高AI评分(Wharton GAIL)"],
], 1.76, "工作", "关键发现 / 数字", [4.6, 7.63], 0.6);
s.addText("⑤ 心理测量 × LLM(新兴↑,尚未拥挤)", { x: 0.6, y: 3.74, w: 12, h: 0.35, fontFace: FH, fontSize: 14, bold: true, color: C.primary, margin: 0 });
dtable(s, [
  ["IRT-of-judge (ICML'26, 2602.00521)", "用GRM把LLM评判者可靠性拆成\"内在一致性 + 人类对齐\""],
  ["IRT-of-ASAG评分 (BEA'26, 2605.00238)", "等准确率的评分器其\"难度鲁棒性\"差异大(跨数据集r=0.84)"],
  ["LLM当考生估题目难度 (2601.09953)", "对齐NAEP真实难度 r=0.75–0.82;有趣:弱模型反而模拟得更像"],
  ["注:\"模拟学生估难度\"小块已饱和(≥6篇雷同)", "SMART(EMNLP'25,2507.05129)等;新意需在别处"],
], 4.08, "工作", "关键发现 / 数字", [4.6, 7.63], 0.56);
pageno(s, 7);

// ===== 8. 方向⑥⑦⑧ =====
s = p.addSlide(); bg(s, C.white); title(s, "方向⑥ 学习分析/EDM  ·  ⑦ 多模态情感  ·  ⑧ 公平偏见", "");
dtable(s, [
  ["⑥ 自调节学习检测 (EDM'24)", "从出声思维转录识别SRL过程,AUC 0.70–0.92;对话式知识追踪(LAK'25)兴起"],
  ["⑥ 经典辍学/成绩预测", "已成熟拥挤(综述阶段,XAI化);新表格模型边际收益低"],
  ["⑦ 多模态情感/参与 (MMLA)", "有AIED'26专门workshop;联邦学习做隐私保护情感;瓶颈=隐私+小样本生态效度"],
  ["⑧ 公平/偏见", "AI检测器系统性误伤非母语写作者(已坐实);短答案评分对在家说非教学语言者有偏"],
  ["⑧ 空白点", "DIF(差异项目功能,测量学公平工具)用于LLM评分器=几乎无人做"],
], 1.5, "方向 · 工作", "关键发现 / 数字", [4.3, 7.93], 0.75);
pageno(s, 8);

// ===== 9. SECTION 教育×Agent =====
s = p.addSlide(); bg(s, C.dark);
s.addShape(p.shapes.OVAL, { x: -1.5, y: 4.6, w: 4.4, h: 4.4, fill: { color: C.teal, transparency: 60 } });
s.addText("第二部分 · 重点", { x: 0.9, y: 2.5, w: 8, h: 0.5, fontFace: FH, fontSize: 16, color: C.mint, charSpacing: 2, margin: 0 });
s.addText("教育 × Agent 交叉", { x: 0.9, y: 3.05, w: 11, h: 1.1, fontFace: FH, fontSize: 44, bold: true, color: C.white, margin: 0 });
s.addText("七子方向 · 代表系统(规模/数字) · 评测基准对比 · 关键发现", { x: 0.92, y: 4.25, w: 11.5, h: 0.5, fontFace: FB, fontSize: 14, color: "AEC2D2", margin: 0 });

// ===== 10. 全景 =====
s = p.addSlide(); bg(s, C.white); title(s, "教育 × Agent 全景(七子方向)", "右上角标注成熟度:热 / 降温 / 上升 / 饱和 / 空白");
const g = [
  { h: "① 教学/辅导 Agent", tag: "饱和", tc: C.sat, l: "SocraticLM·MAIC(清华500+生)" },
  { h: "② 学生模拟 Agent", tag: "空白", tc: C.gap, l: "Agent4Edu;效度危机" },
  { h: "③ 多智能体模拟课堂", tag: "饱和", tc: C.sat, l: "SimClass·MathVC" },
  { h: "④ Agentic 评分/反馈", tag: "降温", tc: C.hot, l: "多agent被证伪(校准>agent)" },
  { h: "⑤ Agentic 内容/课程", tag: "一般", tc: C.gold, l: "EduPlanner·学习路径" },
  { h: "⑥ 工具/检索/验证", tag: "上升", tc: C.teal, l: "TRAVER 逐轮验证" },
  { h: "⑦ Agent 评测与基准 ★", tag: "空白", tc: C.gap, l: "EduAgentBench·EduGuardBench" },
  { h: "综述/框架(必读)", tag: "必读", tc: C.primary, l: "2503.11733·ESS 2601.05473" },
];
g.forEach((o, i) => {
  const col = i % 4, row = Math.floor(i / 4);
  const x = 0.6 + col * 3.12, y = 1.7 + row * 2.55;
  s.addShape(p.shapes.RECTANGLE, { x, y, w: 2.92, h: 2.3, fill: { color: C.white }, line: { color: C.border, width: 1 }, shadow: sh() });
  s.addShape(p.shapes.RECTANGLE, { x, y, w: 2.92, h: 0.08, fill: { color: o.tc } });
  s.addText(o.h, { x: x + 0.16, y: y + 0.5, w: 2.6, h: 0.8, fontFace: FH, fontSize: 12.5, bold: true, color: C.primary, valign: "top", margin: 0 });
  s.addText(o.l, { x: x + 0.16, y: y + 1.35, w: 2.6, h: 0.85, fontFace: FB, fontSize: 10, color: C.ink, valign: "top", margin: 0 });
  pill(s, x + 2.92 - 0.92, y + 0.16, 0.78, o.tag, o.tc);
});
pageno(s, 10);

// ===== 11. ① 教学/辅导 agent (具体) =====
s = p.addSlide(); bg(s, C.white); title(s, "Agent ①:教学 / 辅导 Agent", "系统层已高度饱和;新作需真实部署或方法新意");
dtable(s, [
  ["SocraticLM (NeurIPS'24 spotlight)", "\"Dean–Teacher–Student\"流水线造35K苏格拉底对话(SocraTeach),训练\"启发不给答案\"的辅导"],
  ["MAIC 多智能体AI课堂 (2409.03512)", "清华2门课真实部署,500+学生/10万+记录;管理者agent精度70–75%(最大规模真实部署)"],
  ["GenMentor (WWW'25, 2501.15749)", "目标导向ITS,把技能识别/画像/排序/反馈拆给专职agent"],
  ["IntelliCode / LOOM", "集中式学习者建模 + 长期记忆图(StateGraph 单一写入)"],
  ["ES-LLMs (2603.23990)", "把\"确定性教学决策\"与\"LLM表层生成\"解耦以可审计(值得注意的苗头)"],
]);
pageno(s, 11);

// ===== 12. ② 学生模拟 agent (具体) =====
s = p.addSlide(); bg(s, C.white); title(s, "Agent ②:学生 / 学习者模拟 Agent", "焦点空白:模拟学生\"有没有效度\"——领域自己点名(约一半工作无验证)");
dtable(s, [
  ["Agent4Edu (AAAI'25, 2501.10332)", "用真实作答的IRT能力+神经认知诊断初始化画像;作答预测胜DKVMN/SAKT,CAT下游+2.3%F1(验证最扎实)"],
  ["Embracing Imperfection (ACL'25, 2505.19997)", "从知识图谱抽认知原型+beam注入真实错误;模拟准确率+100%;放出Student_100(100生/5k记录)"],
  ["Classroom Simulacra (CHI'25)", "可迁移迭代反思(预测→比真值→反思→再预测),胜过训练的深度模型"],
  ["BEAGLE (2602.13280)", "用知识追踪/IRT数据强制\"按能力画像\"行为,治\"能力偏差\""],
  ["综述/立场 (2511.06078 / ESS 2601.05473)", "点名\"competency bias\"+约一半工作无任何正式验证;ESS提5级效度报告标尺但未给评测方法"],
], 1.5, null, null, [4.7, 7.53], 0.78);
pageno(s, 12);

// ===== 13. ③模拟课堂 + ④评分 (具体) =====
s = p.addSlide(); bg(s, C.white); title(s, "Agent ③ 多智能体模拟课堂  ·  ④ Agentic 评分/反馈", "");
s.addText("③ 多智能体\"模拟课堂\"(饱和)", { x: 0.6, y: 1.4, w: 12, h: 0.32, fontFace: FH, fontSize: 14, bold: true, color: C.sat, margin: 0 });
dtable(s, [
  ["SimClass (NAACL'25, 2406.19226)", "管理者+课堂角色;用弗兰德斯互动分析+探究共同体框架评测(被引最多的模拟课堂)"],
  ["MathVC / MAIC / Learning Designers", "多角色虚拟数学课堂 / 真实部署社会 / 学习科学为基的教学设计"],
], 1.7, "工作", "关键发现", [4.7, 7.53], 0.58);
s.addText("④ Agentic 评分/反馈(降温:\"加 agent\"被证伪)", { x: 0.6, y: 3.66, w: 12, h: 0.32, fontFace: FH, fontSize: 14, bold: true, color: C.hot, margin: 0 });
dtable(s, [
  ["多agent vs 单agent 作文评分 (2601.22386)", "ASAP-2.0:多agent只在弱作文略好;真正涨分的是few-shot校准(2例/档)≈+26%QWK"],
  ["AutoSCORE (2509.21910) / MAJ-EVAL (2507.21028)", "成分抽取+评分agent / 老师-家长-孩子人格辩论评儿童QA"],
  ["启示", "单agent + few-shot校准 = 难打的基线;\"堆agent\"叙事在评分上不成立"],
], 3.98, "工作", "关键发现 / 数字", [4.7, 7.53], 0.6);
pageno(s, 13);

// ===== 14. ⑤⑥⑦ =====
s = p.addSlide(); bg(s, C.white); title(s, "Agent ⑤ 内容/课程  ·  ⑥ 工具/验证  ·  ⑦ 评测(导入下一页)", "");
dtable(s, [
  ["⑤ EduPlanner / 多agent学习路径 (2601.17346)", "生成-评估对抗式材料 / 层级学习路径规划;偏系统、评测弱"],
  ["⑥ TRAVER (ACL'25 findings)", "编程辅导逐轮验证器(知识追踪+轮级验证)+DICT自动评测(受控学生模拟+代码测试)"],
  ["⑥ AgentMath / rStar2-Agent", "工具增强(计算器/代码解释器作验证器)的数学推理;偏能力、弱教学"],
  ["⑦ 评测与基准 ★", "agent方向最少饱和、最方法化的一块 → 见下一页对比表"],
], 1.5, "方向 · 工作", "关键发现", [5.0, 7.23], 0.82);
pageno(s, 14);

// ===== 15. ★ Agent 评测基准对比(核心具体页) =====
s = p.addSlide(); bg(s, C.white); title(s, "★ 教育 Agent 评测基准:现在能做到 / 做不到什么", "这页是\"目前形势\"最具体的一页——都带真实数字");
dtable(s, [
  ["EduAgentBench (2605.14322)", "教学判断/情境辅导/教学工作流,150任务/11模型:\"证据齐了就知道答案\"89.6%,但\"落实去教\"仅35.7%/32.7%"],
  ["EduGuardBench (2511.06890)", "教学保真+对抗安全,3437项:越狱攻击成功率27%→81.6%;安全vs规模呈倒U(32B最差75.2%)"],
  ["答案泄露鲁棒性 (ACL'26, 2604.18660)", "6类对抗学生攻击:情境操纵泄露答案74%;推理型/多agent辅导可把泄露压到个位数"],
  ["会做≠会评 (HCI'26, 2603.25633)", "把ProcessBench当\"评学生\":GPT-4在自己做对的题上评对48.6%,在做错的题上仅6.6%"],
  ["MathTutorBench (EMNLP'25)", "训练奖励模型区分专家/新手教师回答84%;实证\"学科能力↔教学能力\"权衡"],
  ["BEA'25 (2507.10579)", "辅导回答5赛道50+队:\"给出引导\"最难,最佳macro-F1仅0.58"],
], 1.45, "基准(会议 · 编号)", "测什么 + 关键数字", [4.3, 7.93], 0.78);
pageno(s, 15);

// ===== 16. 关键发现 + 大数字 =====
s = p.addSlide(); bg(s, C.white); title(s, "教育 × Agent 关键发现(用数字说话)", "");
stat(s, 0.6, 1.55, 2.9, "6.6%", "GPT-4 评\"自己做错的题\"准确率(会做≠会评)", C.hot);
stat(s, 3.65, 1.55, 2.9, "74%", "情境操纵下辅导Agent泄露答案的比例", C.hot);
stat(s, 6.7, 1.55, 2.9, "27→82%", "对辅导Agent越狱的攻击成功率区间", C.hot);
stat(s, 9.75, 1.55, 2.9, "+26%QWK", "作文评分:校准带来的提升(>多agent)", C.teal);
const kf = [
  ["能力 ≠ 教学", "辅导agent评测全场统一论点;\"知道答案\"≠\"会教\"(EduAgentBench 89.6%会答 / 35.7%落实)"],
  ["多 agent 在评分上降温", "ASAP-2.0:涨分靠few-shot校准而非多agent → \"堆agent\"被证伪"],
  ["学生模拟的效度危机", "competency bias;约一半工作无验证——被领域自己点名的空白"],
  ["范式:造系统 → 测量/认证", "agent方向最少饱和、最方法化的是评测/压测/认证"],
];
dtable(s, kf, 3.45, "关键发现", "依据 / 数字", [3.6, 8.63], 0.72);
pageno(s, 16);

// ===== 17. 趋势小结 =====
s = p.addSlide(); bg(s, C.white); title(s, "跨领域趋势小结", "");
const tr = [
  "\"能力≠教学、知道≠会教\"成为教育-agent评测的统一论点(多项基准一致)。",
  "多智能体在评分上被证伪:few-shot校准 > 多agent,\"加agent\"降温。",
  "学生模拟的效度危机被公开承认(competency bias、约半数无验证)。",
  "心理测量×LLM(IRT/GRM/CAT)快速上升,成评测/诊断通用语言。",
  "安全/治理被政策强推(欧盟高风险、提示注入成功率0.7+),但教育场景内形式化测量缺位。",
  "范式从\"造系统(build)\"转向\"测量/验证/认证(measure & certify)\"。",
];
tr.forEach((t, i) => {
  const y = 1.7 + i * 0.85;
  circle(s, 0.7, y, 0.5, i + 1, i % 2 ? C.teal : C.primary);
  s.addText(t, { x: 1.45, y: y - 0.03, w: 11.3, h: 0.6, fontFace: FB, fontSize: 14, color: C.ink, valign: "middle", margin: 0 });
});
pageno(s, 17);

// ===== 18. 可选方向 =====
s = p.addSlide(); bg(s, C.white); title(s, "可选方向(中性列举,agent 优先)", "供老师定夺;尚未结合本组资源做取舍");
const opt = [
  { a: C.gap, h: "A. 教育 Agent 的评测 / 认证", l: "给辅导/评分/模拟agent做压力测试+效度/安全认证。领域最大空白、最方法化、政策需求强。" },
  { a: C.teal, h: "B. 学生模拟 Agent 的效度", l: "模拟群体能否还原真实题目难度/区分度/错误分布/公平结构(IRT/GRM+公共数据)。领域自承认缺口。" },
  { a: C.primary, h: "C. 教学对齐 / 辅导方法", l: "在\"不给答案↔帮做对\"帕累托上做新机制;或带真实学习效果(RCT/迁移)。声望高但偏资源密集。" },
  { a: C.gold, h: "D. AI 生成内容的效度", l: "生成的题到底测没测到目标技能(构念漂移)+效度在环生成。偏内容生成。" },
  { a: C.hot, h: "E. 教育 Agent 的安全 / 对抗", l: "对抗学生(答案泄露/越狱/谄媚)的攻防与\"教学伤害\"度量。安全方向很热。" },
];
opt.forEach((o, i) => {
  const y = 1.6 + i * 1.04;
  s.addShape(p.shapes.RECTANGLE, { x: 0.6, y, w: 12.13, h: 0.92, fill: { color: C.white }, line: { color: C.border, width: 1 }, shadow: sh() });
  s.addShape(p.shapes.RECTANGLE, { x: 0.6, y, w: 0.09, h: 0.92, fill: { color: o.a } });
  s.addText(o.h, { x: 0.92, y: y + 0.13, w: 4.4, h: 0.66, fontFace: FH, fontSize: 14, bold: true, color: C.primary, valign: "middle", margin: 0 });
  s.addText(o.l, { x: 5.45, y: y + 0.1, w: 7.1, h: 0.72, fontFace: FB, fontSize: 11, color: C.ink, valign: "middle", margin: 0 });
});
pageno(s, 18);

// ===== 19. 结尾 =====
s = p.addSlide(); bg(s, C.dark);
s.addShape(p.shapes.OVAL, { x: 10.4, y: 3.6, w: 4.6, h: 4.6, fill: { color: C.primary, transparency: 55 } });
s.addText("小结 & 讨论", { x: 0.9, y: 2.1, w: 11, h: 0.9, fontFace: FH, fontSize: 36, bold: true, color: C.white, margin: 0 });
s.addText([
  { text: "· 教育-agent 主旋律:能力≠教学(EduAgentBench 89.6%会答 vs 35.7%落实);范式转向\"测量/认证\"。", options: { breakLine: true, fontSize: 13.5, color: "DCE6EF", paraSpaceAfter: 9 } },
  { text: "· 最少饱和、最方法化的 agent 子块 = 评测/认证 与 学生模拟效度。", options: { breakLine: true, fontSize: 13.5, color: "DCE6EF", paraSpaceAfter: 9 } },
  { text: "· 请老师据此帮我们定方向(下一步:深度查新 + 小成本验证)。", options: { fontSize: 13.5, color: "DCE6EF" } },
], { x: 0.92, y: 3.25, w: 11.2, h: 2.2, fontFace: FB, valign: "top", margin: 0 });
s.addText("注:少数2026新预印本编号以正式proceedings为准(详见配套文档\"待核实清单\")。", { x: 0.92, y: 6.65, w: 11, h: 0.4, fontFace: FB, fontSize: 10, color: C.mute, margin: 0 });

p.writeFile({ fileName: "wise-aes/slides/教育AI与Agent综述_具体版.pptx" }).then(f => console.log("WROTE", f));
