# -*- coding: utf-8 -*-
"""Build the 8-10 page submission version (md + docx + pdf).

The content is deliberately compressed: 8 figures, ~8 pages of text.
Run: python -I code/build_submission.py
"""
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

TITLE = "CAVIAR 贩毒网络的复杂系统分析"
SUBTITLE = "——关键人物、社区、鲁棒性、链路预测与时序演化"
META = "复杂系统课程大作业    姓名：________    学号：________    日期：2026 年 12 月"

# (kind, payload)
BLOCKS = [
    ("title", TITLE),
    ("subtitle", SUBTITLE),
    ("meta", META),
    ("h1", "摘要"),
    ("p", "本文用复杂网络方法分析 CAVIAR 蒙特利尔贩毒团伙网络（110 名涉案人员、295 条有向弧、11 个两月阶段）。"
          "我们依次回答六个问题：关键节点识别、社区挖掘、鲁棒性与最优抓捕、与普通社交网络的拓扑对比、链路预测、时序演化，"
          "并在此基础上做一个加深的 Q1：网络如何从“枢纽主导”走向“分区自治”。"),
    ("p", "主要结论：静态看，N1 既是最大 hub（度 60）也是最大 broker（介数 0.637），度、强度、PageRank、H-index、无权介数"
          "都能完整找回 5 名已知关键人物；但分阶段看，N1 的介数份额从 76% 降到 21%，N3 在 phase 9 还是第一 broker、phase 10 "
          "度数从 11 掉到 1，N41 在 phase 11 成为第一 broker。网络不是“抓了 N1 就垮”，而是关键位置在轮换、组织在分区。"
          "另一个重要发现是：无权拓扑有显著社区（Q=0.480，z=8.5），加权通信却没有（Q=0.391，z=−0.8），因为 34% 的跨社区边"
          "承载了 59% 的通信量；“犯罪网络低聚类”的常见说法在 CAVIAR 上也不成立（聚类 0.335，显著高于同度随机图的 0.229）。"),

    ("h1", "1  数据与方法"),
    ("p", "CAVIAR 是 1994–1996 年蒙特利尔警方与 RCMP 的联合行动，采用“扣押货物、暂不抓人”的策略：两年内 11 次扣押，"
          "直到 1996 年 4 月才收网（32 人被捕）。数据来自 4,279 段监听记录，最终纳入 110 名参与者；11 个两月阶段，"
          "边权为通话活跃度。"),
    ("p", "数据口径：full 网络 110 节点、295 条有向弧、对称化后 205 条无向边；11 个阶段的节点数 15–42、边数 26–75。"
          "必须注意：full 并不是 11 个阶段的精确并集——有 20 条边只在 full、29 条只在 phases，3 个节点只在 full；"
          "full 权重与阶段权重之和只有 101/185 完全相等。因此本文把 full 与 phases 视为两个相关但不同的视图："
          "问题 1–4 主要用 full，问题 5–6/Q1 主要用 phases，跨视图只做定性对照。"),
    ("caption", "表 1  CAVIAR 数据的两个口径"),
    ("table", ["口径", "节点", "有向弧", "无向边", "说明"], [
        ["full", "110", "295", "205", "两年累计网络"],
        ["11 个阶段并集", "107", "214", "214", "阶段网络相加（有重复）"],
        ["full ∩ phases", "—", "148", "185", "两个视图共有的部分"],
    ]),
    ("p", "注：full 与 phases 并不完全一致——20 条边只在 full、29 条只在 phases，3 个节点只在 full；full 权重与阶段权重之和只有 101/185 完全相等。因此静态与动态结果不能逐边对齐。"),
    ("p", "方法：中心性（度、强度、介数、接近度、特征向量、PageRank、K-core、H-index）；Louvain/Girvan–Newman/K-clique "
          "与同度序列零模型；随机/定向/自适应节点移除与 KPP-Neg 贪心；静态 10 折与阶段前向链路预测；逐阶段中心化、"
          "模块度零模型、社区谱系匹配与扣押事件对齐。所有随机实验固定种子；社区/零模型做多次重复。"),

    ("h1", "2  关键节点：6 个指标都能找回 5 人"),
    ("p", "在全网络上计算 11 种中心性，并以文献中的 N1（哈希什协调人）、N12（可卡因协调人）、N3（联络人）、N87（资金）、"
          "N76（运输）为参照。度、强度、度中心性、无权介数、PageRank、H-index 这 6 个指标的前 5 名恰好就是这 5 人；"
          "加权介数把 N76 换成 N37，接近度把 N87 换成 N41，加权接近度和特征向量都把 N12 换成 N85，K-core 因大量并列而失效。"),
    ("p", "关键数字：N1 度 60（占无向度总和 14.6%）、强度 2047、介数 0.637；N12 度 28、介数 0.292。N12 在特征向量里只排第 14、"
          "加权接近度第 12——因为它属于一个相对独立、密度较低的可卡因分支，特征向量更偏爱与稠密核心相连的人。"
          "这说明“哪个中心性最好”取决于问题：找头目，简单度/强度/PageRank 就够；找第二号人物，不能只用特征向量/接近度。"
          "原描述“头目度不大、靠介数藏身”在 CAVIAR 上不成立：N1 同时是度第一和介数第一。"),
    ("img", "figures/task1/key_actor_ranks.png", "图 1  5 名已知关键人物在各中心性指标下的排名（越小越靠前）"),

    ("h1", "3  社区：拓扑上有分组，通信上跨组"),
    ("p", "加权 Louvain 得到 7 个社区（Q=0.391，100 个种子中 90 次为 7 组，平均 ARI=0.957）；Girvan–Newman 得到 8 个社区"
          "（Q=0.327），两者 ARI=0.746。加权划分与已知角色高度吻合：N1/N3/N76 在 48 人社区，N12 在 23 人可卡因社区，"
          "N87 在 22 人资金社区；N76 的参与系数 0.587，是 5 位关键人物里最高的跨界者。"),
    ("p", "但零模型检验改变了结论：加权 Q=0.391，同度序列零模型均值 0.430，z=−0.78，p=0.915；无权 Q=0.480，"
          "零模型均值 0.409，z=8.49。也就是说，按“有没有联系”看社区显著，按“联系多频繁”看不显著。原因很具体："
          "无权划分下 34.1% 的边是跨社区的，但它们承载了 58.9% 的总通信量（置换检验 z=2.96，p<0.002）。"
          "团伙在结构上分成几组，但最频繁的电话恰恰打给组外——协调人/资金角色本来就要跨组。"),
    ("p", "重叠社区方面，k-clique（k=4）只得到 3 个社区，N1 同时属于 3 个、N83 和 N87 各属于 2 个，整体更像“核心—外围”"
          "而不是很多小团体互相交叠。结论：不能只报 Louvain 的 Q 值；必须分加权/无权，并做零模型，否则容易把度分布造成的"
          "假社区当成真实分组。"),
    ("img", "figures/task2/cross_community_weights.png", "图 2  跨社区边只占 34%，却承载 59% 的通信量"),

    ("h1", "4  鲁棒性与最优抓捕：5 人 vs 39 人"),
    ("p", "随机移除需要 39 人才能让最大连通分量（LCC）降到 50%，而按度/介数定向移除只需 5 人；自适应介数只需 4 人。"
          "但“抓 N1 就垮”不成立：移除 N1 后 LCC 仍有 79.1%（但连通分量从 1 个变成 22 个）；前 5 人后 LCC=39.1%；"
          "前 9 人后 LCC=8.2%。所以“解体”取决于指标：核心还在，外围碎了。"),
    ("p", "真正的 KPP-Neg 是组合优化，不是按中心性排序逐个删。贪心顺序为 N1 → N12 → N87 → N3 → N76 → N8 → N41 → …；"
          "前 5 步与度策略相同（LCC=0.391），第 6 步开始拉开：k=6 时 0.245 vs 0.318，k=7 时 0.109 vs 0.255，"
          "k=8 时 0.109 vs 0.218。也就是说，抓少数头目时启发式够用；持续清除时组合优化更有价值。"),
    ("p", "边移除的扩展很有意思：删 5% 的高权重边，LCC 仍是 100%；删 5% 的低权重边，LCC 降到 94.5%。但高权重边对"
          "跨社区效率更重要：5% 时跨社区效率 0.372 vs 低权重边 0.381，30% 时 0.349 vs 0.376。高频边是“协调热线”，"
          "不是“结构桥”——断通信和抓人要看不同指标。"),
    ("img", "figures/task3/lcc_curves.png", "图 3  随机 vs 定向 vs KPP-Neg 的 LCC 曲线"),

    ("h1", "5  拓扑对比：“低聚类”不成立"),
    ("p", "CAVIAR 密度 0.034、平均聚类 0.335、度同配 −0.362、LCC 效率 0.412、平均路径 2.655。与 Dolphins（0.259）、"
          "Les Misérables（0.573）、Karate（0.571）以及 Facebook/Email 的 110 节点样本相比，0.335 落在普通社交网络的范围内，"
          "并不是“异常低”。更关键的是同度序列零模型：观测聚类 0.335 vs 零模型 0.229（z=5.05），CAVIAR 反而显著更聚类；"
          "度同配 −0.362 vs −0.360（z=−0.21）、效率 0.412 vs 0.416（z=−0.74）、路径 2.655 vs 2.646（z=0.22）几乎完全由"
          "度序列解释。"),
    ("p", "因此“犯罪网络低聚类、更稀疏”只对一半：稀疏成立，但低聚类不成立。真正特殊的不是聚类，而是极端度异质性/中心化："
          "N1 一人度 60，度中心化 0.526，前 10% 节点占 48.8% 的度。安全—效率权衡不能仅从这些拓扑指标推断；"
          "和 Facebook 局部稠密样本比会得出“低聚类”，和随机样本比又会得出“高聚类”，不说明基线就没有意义。"),
    ("img", "figures/task4/null_zscores.png", "图 4  CAVIAR 相对同度序列零模型的偏离：聚类与无权模块度显著偏高，同配/效率/路径不显著"),

    ("h1", "6  链路预测：有信号，但离“精准挖同伙”很远"),
    ("p", "静态 10 折交叉验证中，AA/RA 的 AUC 为 0.766/0.767，AP 约 0.145；时序前向预测（用 phase t 预测 t+1 的新边）中，"
          "PA 名义最好（AUC=0.736，AP=0.202），AA/RA 为 0.717/0.716，Jaccard 只有 0.545。PA 与 AA/RA 的差异不显著"
          "（Wilcoxon p=1.0），与 Jaccard 的差异显著（p=0.012）。各阶段只有 4–14 条新边，波动很大。"),
    ("p", "一个关键事实：约 67.8% 的新边涉及 5 名已知关键人物之一（N1 单独涉及 21.3%）。所以链路预测很大程度是"
          "“关键人物下一步跟谁联系”，不是在全网络中大海捞针。边存活预测中，相邻阶段存活率 72.3%，边权（AUC=0.643）和"
          "最大度（0.649）有一定预测力；共同邻居/AA 反而低于随机（0.387/0.421），这是一个值得进一步验证的反直觉现象。"),
    ("img", "figures/task5/temporal_predictor_comparison.png", "图 5  时序新边预测的 AUC/AP 均值"),

    ("h1", "7  时序演化与 Q1：从“一星独大”到“分区自治”"),
    ("p", "逐阶段指标显示了非常强的趋势：度中心化从 0.791 降到 0.251（Spearman ρ=−0.973，置换 p=0.0001）；N1 的介数份额"
          "从 0.764 降到 0.215（ρ=−0.891，p=0.0003），phase 9 最低 0.127；介数 HHI 从 0.602 降到 0.158（ρ=−0.873）。"
          "模块度从 0.247 升到 0.665（ρ=0.791）；加权 Q 的 z 从 phase 5 的 −9.81 升到 phase 11 的 8.05，"
          "无权 Q 在 phase 3–4、7、9–11 显著。"),
    ("p", "三个事件最关键：① N3 在 phase 9 还是第一 broker（度 11、介数 0.576），phase 10 度数掉到 1（只剩 N1）、介数 0，"
          "phase 11 只剩一个邻居 N12；② N41 在 phase 9 才出现（度 1），phase 11 度 9、介数 0.554，成为第一 broker；"
          "③ phase 10 有 3 个连通分量，N12 的 9 人组与主网断开，phase 11 又重新连上（LCC=95.1%）。"),
    ("caption", "表 2  四个关键时间点（日历窗口为推断）"),
    ("table", ["阶段", "结构事件", "关键数字"], [
        ["4（≈1995-01/02）", "第一次有记录扣押；N1 谱系切换", "$2.5M；度中心化 0.785→0.668"],
        ["9（≈1995-11/12）", "N3 成为第一 broker；N1 份额最低", "N3 介数 0.576；N1 份额 0.127"],
        ["10（≈1996-01/02）", "最大扣押；N3 崩溃、N12 组断开", "$18.7M；3 个分量（31/9/2）"],
        ["11（≈1996-03/04）", "重组；N41 成为第一 broker", "N41 介数 0.554；LCC 95.1%"],
    ]),
    ("p", "深度 Q1（多层网络）进一步区分了“稳定核心”和“单阶段 broker”：把 11 个阶段做成 359 个节点-层对的 supra-graph，"
          "多层 PageRank 平均排名前 5 是 N1、N12、N87、N3、N41；但 N41 只在 3 层出现，总和排名只有第 26，"
          "63% 的得分集中在 phase 11（max_share=0.628），是典型的“晚期接位”。N1 相反：11 层全在，最大单层份额只有 12.9%，"
          "是“稳定核心”。社区谱系匹配显示 N3 的社区切换次数最高（6 次，与 N83 并列），是“边界型 broker”；N1 只切换 1 次"
          "（phase 4，第一次扣押前后）；N41 在 phase 9 进入 9 号谱系（该谱系 phase 8 已由 N87 建立，N3 也在 phase 9 短暂进入），之后不再切换。"),
    ("p", "扣押事件：公开数据没有逐次扣押的精确日历日期，但能确认 1996 年 4 月结案、32 人被捕；有记录的阶段金额为"
          "phase 4=2.5、6=1.3、7=3.5、8=0.36、9=4.3、10=18.7、11=1.3（百万美元）。按“11 个两月阶段 + 1996 年 4 月结案”"
          "推断，phase 1≈1994-07/08，…，phase 11≈1996-03/04（推断值，不是档案日期）。时间上：第一次扣押（phase 4）"
          "对应 N1 谱系切换和中心化开始下降；最大扣押（phase 10）对应 N3 崩溃、3 个分量、N12 组断开；phase 11 对应重组和"
          "N41 接位。探索性事件研究：有记录扣押阶段的 Δ度中心化 0.089 vs 无记录 0.004（p=0.067），ΔN1 份额 0.210 vs 0.039"
          "（p=0.017）；但 ΔQw z 没有同样模式（p=0.267）。样本只有 10 个阶段转换，只能说是“时间重合/提示”，不是因果。"),
    ("img", "figures/task6/centralization_trend.png", "图 6  去中心化：度中心化 0.79→0.25，N1 介数份额 76%→21%"),
    ("img", "figures/task6/key_actor_betweenness.png", "图 7  关键人物介数轨迹：N1 下降、N3 崩溃、N41 在 phase 11 崛起"),
    ("img", "figures/q1_multilayer/seizure_timeline.png", "图 8  扣押时间线：阶段金额、去中心化与模块化（日历窗口为推断）"),

    ("h1", "8  讨论与局限"),
    ("p", "哪些原结论成立：数据规模（110/205 无向边，另有 295 条有向弧）成立；定向打击远强于随机成立；网络在打击下发生"
          "结构变化成立。哪些不成立或需要限定：“头目度不大、靠介数藏身”不成立（N1 度/介数都第一）；“抓少数关键人就能"
          "让团伙解体”过强（N1 后 LCC 79%，5 人后 39%，9 人后 8%）；“犯罪网络低聚类”不成立（0.335，且高于同度零模型）；"
          "“KPP-Neg 就是按中心性逐个删”概念不对（它是组合优化）。"),
    ("p", "方法论教训：① 零模型不是可选项——Louvain 总能给出社区，加权 Q 的 z=−0.8、无权 Q 的 z=+8.5 就是最好的例子；"
          "② 加权与无权可能给出相反结论，拓扑分组≠通信分组；③ 聚合网络会骗人——full 里 N1 是永恒中心，分阶段看它的份额从"
          "76% 掉到 13%；④ 对照样本决定结论——和 Facebook 局部样本比是低聚类，和随机样本比是高聚类；⑤ 小样本要用多种检验，"
          "结论应保守。"),
    ("p", "局限：110 节点、11 阶段，统计功效有限；监听数据缺失非随机；边权语义混杂；没有可靠的社区/角色真值；"
          "full 与 phases 不完全一致；扣押精确日期不可得，日历窗口为推断；单一案例，不能直接推广。数据仅用于方法验证，"
          "不得用于现实侦查或去匿名化。"),

    ("pagebreak", None),
    ("caption", "表 3  原描述中的说法与数据证据"),
    ("table", ["说法", "证据", "判断"], [
        ["头目度不大、靠介数藏身", "N1 度 60、介数 0.637，均第一", "不成立"],
        ["抓少数关键人就能让团伙解体", "N1 后 LCC 79%；5 人 39%；9 人 8%", "过强"],
        ["犯罪网络低聚类", "聚类 0.335，高于同度零模型 0.229（z=5）", "不成立"],
        ["KPP-Neg 是按中心性逐个删", "KPP-Neg 是组合优化；前 5 步启发式接近最优", "概念需纠正"],
        ["打击下网络会适应", "度中心化 0.79→0.25；N3 崩溃、N41 接位", "成立"],
    ]),
    ("h1", "参考文献"),
    ("ref", "Morselli, C., & Petit, K. (2007). Law-enforcement disruption of a drug importation network. Global Crime, 8(2), 109–130. https://doi.org/10.1080/17440570701362208"),
    ("ref", "Morselli, C. (2009). Inside Criminal Networks. Springer. https://doi.org/10.1007/978-0-387-09526-4"),
    ("ref", "Morselli, C., & Giguère, C. (2006). Legitimate strengths in criminal networks. Crime, Law and Social Change, 45(3), 185–200. https://doi.org/10.1007/s10611-006-9034-4"),
    ("ref", "Gavião, L. O., et al. (2021). Multi-criteria decision support to criminology by graph theory and composition of probabilistic preferences. Pesquisa Operacional, 41, e249751. https://doi.org/10.1590/0101-7438.2021.041.00249751"),
    ("ref", "Masías, V. H., et al. (2016). Modeling verdict outcomes using social network measures: The Watergate and Caviar network cases. PLOS ONE, 11(1), e0147248. https://doi.org/10.1371/journal.pone.0147248"),
    ("ref", "Duxbury, S. W., & Haynie, D. L. (2019). Criminal network security: An agent-based approach to evaluating network resilience. Criminology, 57(2), 314–342. https://doi.org/10.1111/1745-9125.12203"),
    ("ref", "Anastasiadis, E. K., & Antoniou, I. E. (2024). Directed criminal networks: Temporal analysis and disruption. Information, 15(2), 84. https://doi.org/10.3390/info15020084"),
    ("ref", "Bahulkar, A., et al. (2018). Community detection with edge augmentation in criminal networks. ASONAM 2018, 1168–1175. https://doi.org/10.1109/ASONAM.2018.8508326"),
    ("ref", "Lim, M., et al. (2020). Situation-aware deep reinforcement learning link prediction model for evolving criminal networks. IEEE Access, 8, 16550–16559. https://doi.org/10.1109/ACCESS.2019.2961805"),
    ("ref", "Ficara, A., et al. (2021). Criminal networks analysis in missing data scenarios through graph distances. PLOS ONE, 16(8), e0255067. https://doi.org/10.1371/journal.pone.0255067"),
    ("ref", "Keegan, B., et al. (2010). Dark gold: Statistical properties of clandestine networks in massively multiplayer online games. IEEE SocialCom 2010, 201–208. https://doi.org/10.1109/SocialCom.2010.36"),
    ("ref", "Borgatti, S. P. (2006). Identifying sets of key players in a social network. Computational & Mathematical Organization Theory, 12(1), 21–34. https://doi.org/10.1007/s10588-006-7084-x"),
    ("ref", "Duijn, P. A. C., Kashirin, V., & Sloot, P. M. A. (2014). The relative ineffectiveness of criminal network disruption. Scientific Reports, 4, 4238. https://doi.org/10.1038/srep04238"),
]


def set_run_font(run, size=11, bold=False, color=None, east="宋体", latin="Times New Roman"):
    run.font.size = Pt(size)
    run.bold = bold
    run.font.name = latin
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east)
    if color:
        run.font.color.rgb = RGBColor(*color)


def add_para(doc, text, size=11, bold=False, first_indent=True, align=None,
             space_after=4):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.18
    if first_indent:
        pf.first_line_indent = Pt(21)  # two Chinese chars
    if align is not None:
        p.alignment = align
    r = p.add_run(text)
    set_run_font(r, size=size, bold=bold)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(8 if level == 1 else 4)
    pf.space_after = Pt(4)
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size=14 if level == 1 else 11.5, bold=True, east="黑体")
    return p


def add_image(doc, rel_path, caption):
    path = os.path.join(BASE, rel_path.replace("/", os.sep))
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(1)
    run = p.add_run()
    run.add_picture(path, width=Cm(15.2))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(6)
    r = cp.add_run(caption)
    set_run_font(r, size=9, color=(90, 90, 90))


def add_ref(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(2)
    pf.line_spacing = 1.0
    pf.left_indent = Pt(12)
    pf.first_line_indent = Pt(-12)
    r = p.add_run(text)
    set_run_font(r, size=8.5)


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text)
    set_run_font(r, size=9, bold=True, color=(70, 70, 70))


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        set_run_font(r, size=9, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            set_run_font(r, size=9)
    # small space after table
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def build_docx(path):
    doc = Document()
    sec = doc.sections[0]
    sec.page_height = Cm(29.7)
    sec.page_width = Cm(21.0)
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(2.3)
    sec.right_margin = Cm(2.3)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    for block in BLOCKS:
        kind = block[0]
        payload = block[1] if len(block) == 2 else tuple(block[1:])
        if kind == "title":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(payload)
            set_run_font(r, size=17, bold=True, east="黑体")
        elif kind == "subtitle":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(payload)
            set_run_font(r, size=11, bold=False, east="楷体")
        elif kind == "meta":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(8)
            r = p.add_run(payload)
            set_run_font(r, size=9, color=(100, 100, 100))
        elif kind == "h1":
            add_heading(doc, payload, 1)
        elif kind == "p":
            add_para(doc, payload)
        elif kind == "img":
            add_image(doc, payload[0], payload[1])
        elif kind == "caption":
            add_caption(doc, payload)
        elif kind == "table":
            add_table(doc, payload[0], payload[1])
        elif kind == "pagebreak":
            doc.add_page_break()
        elif kind == "ref":
            add_ref(doc, payload)
        else:
            raise ValueError(kind)

    doc.save(path)


def write_markdown(path):
    lines = [f"# {TITLE}\n", f"**{SUBTITLE}**\n", f"{META}\n"]
    for block in BLOCKS:
        kind = block[0]
        payload = block[1] if len(block) == 2 else tuple(block[1:])
        if kind == "title":
            continue
        elif kind == "subtitle" or kind == "meta":
            continue
        elif kind == "h1":
            lines.append(f"\n## {payload}\n")
        elif kind == "p":
            lines.append(payload + "\n")
        elif kind == "img":
            img = "../" + payload[0] if payload[0].startswith("figures/") else payload[0]
            lines.append(f"![{payload[1]}]({img})\n")
        elif kind == "ref":
            lines.append(f"- {payload}\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def to_pdf(docx_path, pdf_path):
    import win32com.client
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(os.path.abspath(docx_path))
        doc.SaveAs(os.path.abspath(pdf_path), FileFormat=17)
        doc.Close(False)
    finally:
        word.Quit()


def main():
    materials = os.path.join(BASE, "materials")
    os.makedirs(materials, exist_ok=True)
    md_path = os.path.join(materials, "提交版_8-10页.md")
    docx_path = os.path.join(materials, "提交版_CAVIAR复杂系统分析.docx")
    pdf_path = os.path.join(materials, "提交版_CAVIAR复杂系统分析.pdf")
    write_markdown(md_path)
    build_docx(docx_path)
    try:
        to_pdf(docx_path, pdf_path)
        print("PDF generated:", pdf_path)
    except Exception as e:
        print("PDF generation failed:", e)
    print("Markdown:", md_path)
    print("DOCX:", docx_path)


if __name__ == "__main__":
    main()
