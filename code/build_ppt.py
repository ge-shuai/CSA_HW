# -*- coding: utf-8 -*-
"""Build the defense/presentation PPT (16:9, ~13 slides)."""
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
RED = RGBColor(0xC4, 0x4E, 0x52)
ORANGE = RGBColor(0xF5, 0x85, 0x18)
GREEN = RGBColor(0x54, 0xA2, 0x4B)
GREY = RGBColor(0x66, 0x66, 0x66)
LIGHT = RGBColor(0xF2, 0xF5, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Microsoft YaHei"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
slide_no = 1


def set_font(run, size=16, bold=False, color=NAVY):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_text(slide, text, left, top, width, height, size=16, bold=False,
             color=NAVY, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP,
             line_spacing=1.1):
    box = slide.shapes.add_textbox(Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Pt(2); tf.margin_right = Pt(2)
    tf.margin_top = Pt(1); tf.margin_bottom = Pt(1)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = text
    set_font(r, size=size, bold=bold, color=color)
    return box


def add_bullets(slide, items, left, top, width, height, size=16,
                color=NAVY, spacing=8):
    box = slide.shapes.add_textbox(Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Pt(2); tf.margin_right = Pt(2)
    tf.margin_top = Pt(1); tf.margin_bottom = Pt(1)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(spacing)
        p.line_spacing = 1.1
        if isinstance(item, tuple):
            text, bold, col = item
        else:
            text, bold, col = item, False, color
        r = p.add_run()
        r.text = "•  " + text
        set_font(r, size=size, bold=bold, color=col)
    return box


def add_title(slide, title, subtitle=None):
    # top accent line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0,
                                  prs.slide_width, Inches(0.08))
    line.fill.solid(); line.fill.fore_color.rgb = RED
    line.line.fill.background()
    add_text(slide, title, 0.6, 0.28, 12.1, 0.75, size=26, bold=True,
             color=NAVY)
    if subtitle:
        add_text(slide, subtitle, 0.62, 0.95, 12.0, 0.45, size=14,
                 color=GREY)


def add_footer(slide, text="CAVIAR 复杂系统分析"):
    global slide_no
    slide_no += 1
    add_text(slide, text, 0.6, 7.12, 8.0, 0.25, size=9, color=GREY)
    add_text(slide, f"{slide_no}", 12.3, 7.12, 0.5, 0.25, size=9,
             color=GREY, align=PP_ALIGN.RIGHT)


def add_pic(slide, rel_path, left, top, width=None, height=None):
    path = os.path.join(BASE, rel_path.replace("/", os.sep))
    kw = {}
    if width is not None:
        kw["width"] = Inches(width)
    if height is not None:
        kw["height"] = Inches(height)
    pic = slide.shapes.add_picture(path, Inches(left), Inches(top), **kw)
    return pic


def add_kpi(slide, left, top, w, h, number, label, color):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                   Inches(left), Inches(top),
                                   Inches(w), Inches(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = LIGHT
    shape.line.color.rgb = color; shape.line.width = Pt(1.5)
    add_text(slide, number, left + 0.15, top + 0.18, w - 0.3, 0.65,
             size=28, bold=True, color=color)
    add_text(slide, label, left + 0.15, top + 0.95, w - 0.3, h - 1.0,
             size=12.5, color=GREY)


# ---------------------------------------------------------------- slide 1
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width,
                        prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0.9, 2.05, Inches(0.12),
                         Inches(1.55))
bar.fill.solid(); bar.fill.fore_color.rgb = RED; bar.line.fill.background()
add_text(s, "CAVIAR 贩毒网络的复杂系统分析", 1.25, 1.95, 11.4, 1.0,
         size=38, bold=True, color=WHITE)
add_text(s, "关键人物 · 社区 · 鲁棒性 · 链路预测 · 时序演化", 1.28, 2.95,
         11.0, 0.5, size=20, color=RGBColor(0xDD, 0xE6, 0xF0))
add_text(s, "复杂系统课程大作业   |   2026 年 12 月", 1.28, 6.35, 10.0,
         0.4, size=13, color=RGBColor(0xBB, 0xC8, 0xD8))
add_text(s, "数据：Project Caviar（Montreal, 1994–1996）", 1.28, 6.7,
         10.0, 0.35, size=12, color=RGBColor(0x9F, 0xB2, 0xC8))

# ---------------------------------------------------------------- slide 2
s = prs.slides.add_slide(BLANK)
add_title(s, "三句话看懂", "静态看谁中心、结构上怎么分组、时间上怎么变形")
add_kpi(s, 0.6, 1.55, 3.85, 2.5, "N1 双料第一",
        "度 60 · 介数 0.637；6 个指标找回 5 人；特征向量会漏掉 N12（排名 14）。", RED)
add_kpi(s, 4.75, 1.55, 3.85, 2.5, "34% → 59%",
        "跨社区边占 34%，却承载 59% 通信；无权 Q=0.480（z=8.5），加权 Q=0.391（z=−0.8）。", ORANGE)
add_kpi(s, 8.9, 1.55, 3.85, 2.5, "76% → 21%",
        "N1 介数份额从 phase 1 降到 phase 11；N3 崩溃、N41 接位、模块度 0.25→0.67。", GREEN)
add_text(s, "结论：不是“抓 N1 就垮”，而是“稳定核心 + 轮换 broker + 分区自治”。",
         0.6, 4.35, 12.1, 0.6, size=22, bold=True, color=NAVY,
         align=PP_ALIGN.CENTER)
add_text(s, "但“犯罪网络低聚类”在 CAVIAR 上不成立：聚类 0.335 显著高于同度随机图 0.229（z≈5）。",
         0.6, 5.15, 12.1, 0.5, size=15, color=GREY,
         align=PP_ALIGN.CENTER)
add_footer(s)

# ---------------------------------------------------------------- slide 3
s = prs.slides.add_slide(BLANK)
add_title(s, "数据与七个问题", "110 人、295 条有向弧、11 个两月阶段")
add_text(s, "数据口径", 0.6, 1.5, 5.4, 0.4, size=16, bold=True, color=RED)
add_bullets(s, [
    "110 名涉案人员；4,279 段监听记录",
    "295 条有向弧；对称化后 205 条无向边",
    "11 个两月阶段；阶段节点 15–42、边 26–75",
    "1994–1996；1996 年 4 月收网，32 人被捕",
], 0.6, 1.95, 5.5, 2.2, size=14)
add_text(s, "重要 caveat", 0.6, 4.15, 5.4, 0.35, size=14, bold=True, color=ORANGE)
add_bullets(s, [
    "full ≠ 11 阶段并集：20 条边只在 full，29 条只在 phases，3 个节点只在 full",
    "full 权重与阶段权重之和只有 101/185 完全相等",
    "静态（问题 1–4）与动态（问题 5–6/Q1）只做定性对照",
], 0.6, 4.55, 5.5, 2.2, size=12.5, color=GREY)
add_text(s, "本文回答", 6.5, 1.5, 6.2, 0.4, size=16, bold=True, color=RED)
add_bullets(s, [
    "1  关键节点：哪种中心性最能找到头目？",
    "2  社区：团伙分成几个小组？重叠吗？",
    "3  鲁棒性：抓谁最快打散网络？KPP-Neg",
    "4  拓扑对比：和普通社交网络有什么不同？",
    "5  链路预测：能预测还没发现的同伙吗？",
    "6  时序演化：11 个阶段怎么变？",
    "Q1  从“一星独大”到“分区自治”？",
], 6.5, 1.95, 6.2, 4.4, size=14, spacing=7)
add_footer(s)

# ---------------------------------------------------------------- slide 4
s = prs.slides.add_slide(BLANK)
add_title(s, "问题 1：关键节点", "6 个指标能完整找回 5 人；N1 是“双料中心”")
add_pic(s, "figures/task1/key_actor_ranks.png", 0.45, 1.45, width=7.5)
add_bullets(s, [
    ("度、强度、度中心性、无权介数、PageRank、H-index：前 5 名正好是 5 位关键人物", True, NAVY),
    "加权介数把 N76 换成 N37；接近度把 N87 换成 N41；K-core 因并列失效",
    "N1：度 60（占无向度总和 14.6%）、介数 0.637、强度 2047",
    ("N12 在特征向量里只排第 14：它属于较松散的可卡因分支", False, RED),
    "原描述“头目度不大、靠介数藏身”在 CAVIAR 上不成立",
], 8.1, 1.55, 4.8, 4.9, size=13.5, spacing=8)
add_footer(s)

# ---------------------------------------------------------------- slide 5
s = prs.slides.add_slide(BLANK)
add_title(s, "问题 2：社区", "拓扑上有分组，通信上跨组")
add_pic(s, "figures/task2/cross_community_weights.png", 0.45, 1.55, width=6.8)
add_bullets(s, [
    ("加权 Louvain：7 组，Q=0.391；零模型 z=−0.78（不显著）", True, NAVY),
    ("无权 Louvain：Q=0.480；零模型 z=8.49（显著）", True, RED),
    "加权划分与角色吻合：N1/N3/N76 一组，N12 一组，N87 一组",
    "34.1% 的跨社区边承载 58.9% 的通信量（置换 p<0.002）",
    "结论：结构分组 ≠ 通信分组；只报 Q 值不够，必须分加权/无权 + 零模型",
], 7.5, 1.6, 5.4, 4.8, size=13.5, spacing=9)
add_footer(s)

# ---------------------------------------------------------------- slide 6
s = prs.slides.add_slide(BLANK)
add_title(s, "问题 3：鲁棒性与最优抓捕", "定向远强于随机，但“抓 N1 就垮”不成立")
add_pic(s, "figures/task3/lcc_curves.png", 0.4, 1.45, width=6.5)
add_pic(s, "figures/task3/kpp_vs_heuristics.png", 6.95, 1.55, width=5.95)
add_bullets(s, [
    "随机 39 人 vs 定向 5 人才能让 LCC 减半；N1 后 LCC 79%，5 人 39%，9 人 8%",
    "KPP-Neg 是组合优化：前 5 步与度策略相同，第 6–8 步反超（0.245/0.109/0.109 vs 0.318/0.255/0.218）",
    "高频边不伤连通性，但伤跨社区效率：删 5% 高权重边 LCC=100%，跨社区效率 0.372 vs 弱边 0.381",
], 0.6, 5.9, 12.1, 1.1, size=12.5, spacing=6)
add_footer(s)

# ---------------------------------------------------------------- slide 7
s = prs.slides.add_slide(BLANK)
add_title(s, "问题 4：拓扑对比", "“犯罪网络低聚类”在 CAVIAR 上不成立")
add_pic(s, "figures/task4/null_zscores.png", 0.45, 1.55, width=6.9)
add_bullets(s, [
    "密度 0.034、聚类 0.335、同配 −0.362、效率 0.412、路径 2.655",
    ("同度序列零模型：聚类 0.335 vs 0.229（z=5.05）——反而更聚类", True, RED),
    "同配 −0.362 vs −0.360、效率 0.412 vs 0.416、路径 2.655 vs 2.646：几乎完全由度序列解释",
    "真正的特征：极端度异质性/中心化（N1 度 60；前 10% 节点占 48.8% 的度）",
    "和 Facebook 局部样本比是“低聚类”，和随机样本比是“高聚类”——基线决定结论",
], 7.5, 1.6, 5.4, 5.0, size=13, spacing=8)
add_footer(s)

# ---------------------------------------------------------------- slide 8
s = prs.slides.add_slide(BLANK)
add_title(s, "问题 5：链路预测", "有信号，但离“精准挖同伙”很远")
add_pic(s, "figures/task5/temporal_predictor_comparison.png", 0.45, 1.55, width=6.8)
add_bullets(s, [
    "时序新边预测：PA 0.736 / AP 0.202；AA 0.717；RA 0.716；Jaccard 0.545",
    "PA 与 AA/RA 差异不显著（Wilcoxon p=1.0）；与 Jaccard 差异显著（p=0.012）",
    ("67.8% 的新边涉及 5 名已知关键人物（N1 单独 21.3%）", True, RED),
    "边存活率 72.3%；边权 AUC=0.643、最大度 0.649；CN/AA 反而低于随机（0.387/0.421）",
    "结论：预测很大程度是“关键人物下一步跟谁联系”，不是大海捞针",
], 7.5, 1.6, 5.4, 5.0, size=13, spacing=8)
add_footer(s)

# ---------------------------------------------------------------- slide 9
s = prs.slides.add_slide(BLANK)
add_title(s, "问题 6 + Q1：时序演化", "从“一星独大”到“分区自治”")
add_pic(s, "figures/task6/centralization_trend.png", 0.4, 1.5, width=6.4)
add_pic(s, "figures/task6/key_actor_betweenness.png", 6.9, 1.5, width=6.0)
add_bullets(s, [
    "度中心化 0.79→0.25（ρ=−0.97）；N1 介数份额 76%→21%（ρ=−0.89）；Qw 0.25→0.67（ρ=0.79）",
    "N3：phase 9 第一 broker（0.576）→ phase 10 度数 11→1、介数 0；N41：phase 11 第一 broker（0.554）",
    "phase 10：3 个连通分量，N12 的 9 人组断开；phase 11 重组（LCC 95.1%）",
], 0.6, 5.85, 12.1, 1.2, size=12.5, spacing=6)
add_footer(s)

# ---------------------------------------------------------------- slide 10
s = prs.slides.add_slide(BLANK)
add_title(s, "Q1 深挖：稳定核心 vs 单阶段 broker", "多层网络（11 层）+ 社区谱系")
add_pic(s, "figures/q1_multilayer/multilayer_pagerank.png", 0.4, 1.5, width=6.4)
add_pic(s, "figures/q1_multilayer/community_lineage.png", 6.9, 1.55, width=6.0)
add_bullets(s, [
    "N1：11 层全在，max_share=0.129，层间熵 0.982 → 稳定核心",
    "N41：只出现 3 层，mean 第 5、sum 第 26、max_share=0.628 → 单阶段 broker",
    "N3：社区切换 6 次（与 N83 并列最高）→ 边界型 broker；N1 只切换 1 次（phase 4）",
], 0.6, 5.85, 12.1, 1.2, size=12.5, spacing=6)
add_footer(s)

# ---------------------------------------------------------------- slide 11
s = prs.slides.add_slide(BLANK)
add_title(s, "扣押事件对齐：时间重合，不是因果", "公开数据没有逐次扣押的精确日期；日历窗口为推断")
add_pic(s, "figures/q1_multilayer/seizure_timeline.png", 0.35, 1.45, width=6.9)
add_bullets(s, [
    "1996 年 4 月结案，32 人被捕；约 3 吨哈希什、500 公斤可卡因",
    "有记录的阶段金额：phase 4=$2.5M（第一次）、phase 10=$18.7M（最大）",
    "phase 4：N1 谱系切换、中心化开始下降",
    "phase 10：N3 崩溃、3 个分量、N12 组断开",
    "phase 11：重组、N41 成为第一 broker",
    ("事件研究：ΔN1 份额 p=0.017；但 ΔQw z 无同样模式（p=0.267）", False, RED),
    "样本只有 11 个阶段；日历窗口为推断，不能做因果断言",
], 7.35, 1.55, 5.5, 5.2, size=12.5, spacing=7)
add_footer(s)

# ---------------------------------------------------------------- slide 12
s = prs.slides.add_slide(BLANK)
add_title(s, "结论与局限", "哪些成立，哪些需要限定")
add_bullets(s, [
    ("成立：数据规模、定向打击远强于随机、打击下网络发生结构变化", True, GREEN),
    ("不成立：头目度不大（N1 双料第一）、犯罪网络低聚类（0.335 > 0.229）", True, RED),
    ("过强：抓少数关键人就能让团伙解体（N1 后 79%，5 人 39%，9 人 8%）", False, ORANGE),
    ("需纠正：KPP-Neg 不是按中心性逐个删，而是组合优化", False, ORANGE),
    "最有价值的发现：无权社区显著、加权不显著；位置轮换（N3/N41）；Q1 的“分区自治”",
], 0.6, 1.6, 12.1, 3.0, size=15, spacing=9)
add_text(s, "局限", 0.6, 4.2, 12.1, 0.35, size=15, bold=True, color=RED)
add_bullets(s, [
    "110 节点、11 阶段；统计功效有限；监听数据缺失非随机",
    "full 与 phases 不完全一致（20/29 条边、3 个节点）",
    "社区谱系匹配是启发式；扣押精确日期不可得，日历窗口为推断",
    "单一案例；仅用于方法验证，不用于现实侦查或去匿名化",
], 0.6, 4.6, 12.1, 1.8, size=13, color=GREY, spacing=6)
add_footer(s)

# ---------------------------------------------------------------- slide 13
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width,
                        prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
add_text(s, "谢谢，欢迎提问", 0.9, 2.2, 11.5, 0.9, size=40, bold=True,
         color=WHITE)
add_text(s, "代码与结果：code/run_all.py  |  报告：报告.md  |  深度 Q1：Q1_深度分析_多层网络与扣押事件.md",
         0.9, 3.4, 11.8, 0.5, size=14, color=RGBColor(0xDD, 0xE6, 0xF0))
add_text(s, "数据：Netzschleuder / UCINET CAVIAR", 0.9, 6.6, 10.0, 0.35,
         size=11, color=RGBColor(0x9F, 0xB2, 0xC8))

materials = os.path.join(BASE, "materials")
os.makedirs(materials, exist_ok=True)
out = os.path.join(materials, "PPT_CAVIAR答辩汇报.pptx")
prs.save(out)
print("saved", out)
