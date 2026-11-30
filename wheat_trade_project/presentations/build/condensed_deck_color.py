# -*- coding: utf-8 -*-
"""Condensed 9-page deck: blue template palette, black borders, sharp corners,
larger type, dense layout (little whitespace).

Each content page has four bands:
  block title -> practical meaning -> method -> charts/explanation.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.oxml.ns import qn
from lxml import etree

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent.parent
FIG = PROJ / "results" / "figures"
VIS = PROJ / "results" / "visuals"
OUT = HERE.parent / "小麦进口多元化与共同减供暴露_十页版.pptx"

SW, SH = 13.333, 7.5
WHITE = RGBColor(255, 255, 255)
BLACK = RGBColor(0, 0, 0)
NAVY = RGBColor(0x1F, 0x35, 0x64)
BLUE = RGBColor(0x2F, 0x5C, 0x9E)
MIDBLUE = RGBColor(0x6C, 0x8F, 0xC7)
LIGHTBLUE = RGBColor(0xD9, 0xE7, 0xF7)
LIGHTRED = RGBColor(0xF7, 0xDE, 0xDB)
LIGHTGREEN = RGBColor(0xDD, 0xEF, 0xE6)
LIGHTORANGE = RGBColor(0xFB, 0xE8, 0xD3)
LIGHTTEAL = RGBColor(0xD9, 0xEE, 0xF1)
PALE = RGBColor(0xF4, 0xF8, 0xFC)
RED = RGBColor(0x9C, 0x2F, 0x24)
GREEN = RGBColor(0x24, 0x5C, 0x43)
ORANGE = RGBColor(0x8A, 0x4B, 0x18)
TEAL = RGBColor(0x1F, 0x5F, 0x6B)
GRAY = RGBColor(0x55, 0x5F, 0x6D)
FONT = "微软雅黑"


def _font(run, size, bold=False, color=BLACK):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = FONT
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea"))
    ea.set("typeface", FONT)


def text(slide, x, y, w, h, value, size=13, bold=False, color=BLACK,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = anchor
    for i, line in enumerate(str(value).split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(1)
        if line_spacing:
            p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        _font(r, size, bold, color)
    return tb


def box(slide, x, y, w, h, value, size=12, bold=False, color=BLACK,
        fill=WHITE, line=BLACK, lw=1.25, align=PP_ALIGN.CENTER):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = line
    sh.line.width = Pt(lw)
    tf = sh.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(str(value).split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(0)
        r = p.add_run()
        r.text = line
        _font(r, size, bold, color)
    return sh


def arrow(slide, x1, y1, x2, y2, color=BLACK, lw=1.4):
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    conn.line.color.rgb = color
    conn.line.width = Pt(lw)
    ln = conn.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")


def hline(slide, x1, y1, x2, y2, color=BLACK, lw=0.9):
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    conn.line.color.rgb = color
    conn.line.width = Pt(lw)


def img(slide, path, x, y, w, h):
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    nw, nh = iw * s, ih * s
    slide.shapes.add_picture(
        str(path), Inches(x + (w - nw) / 2), Inches(y + (h - nh) / 2),
        Inches(nw), Inches(nh),
    )


def shell(slide, title, meaning, method):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE
    text(slide, 0.45, 0.18, 12.45, 0.54, title, 28, True, NAVY)
    hline(slide, 0.45, 0.88, 12.88, 0.88, BLACK, 1.0)
    text(slide, 0.45, 0.94, 1.05, 0.32, "实际意义", 14.2, True, BLUE)
    text(slide, 1.52, 0.92, 11.30, 0.44, meaning, 15.0, False, BLACK)
    text(slide, 0.45, 1.39, 0.80, 0.32, "方法", 14.2, True, BLUE)
    text(slide, 1.52, 1.37, 11.30, 0.44, method, 15.0, False, BLACK)
    hline(slide, 0.45, 1.90, 12.88, 1.90, LIGHTBLUE, 1.2)


def footer(slide, note):
    hline(slide, 0.45, 7.12, 12.88, 7.12, LIGHTBLUE, 0.8)
    text(slide, 0.45, 7.15, 11.7, 0.24, note, 9.8, False, GRAY)


def notes(slide, value):
    slide.notes_slide.notes_text_frame.text = value


KEYS = {"98.63%", "99.01%", "28/29", "16/56", "11.67 Mt", "3.36 Mt",
        "0.160 Mt", "94,750 t", "64,866 t", "10 / 56", "64 / 66",
        "−0.403", "+48.2pp", "28 (96.6%)", "41 (60.3%)"}


def table(slide, x, y, w, h, headers, rows, widths=None, size=11.5, header_fill=LIGHTBLUE):
    ncol = len(headers)
    nrow = len(rows) + 1
    rh = h / nrow
    if widths is None:
        widths = [w / ncol] * ncol
    for j, htxt in enumerate(headers):
        box(slide, x + sum(widths[:j]), y, widths[j], rh, htxt, size, True, NAVY, header_fill)
    for i, row in enumerate(rows):
        fill = PALE if i % 2 == 0 else WHITE
        for j, val in enumerate(row):
            key = any(k in str(val) for k in KEYS)
            box(slide, x + sum(widths[:j]), y + (i + 1) * rh, widths[j], rh, val,
                size + (0.8 if key else 0), key, RED if key else BLACK, fill)


def cover(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
    text(s, 0.65, 1.55, 12.0, 1.0, "小麦进口多元化与共同减供暴露", 38, True, NAVY)
    text(s, 0.68, 2.55, 11.9, 0.55, "2021–2023 年全球小麦贸易网络：从直接暴露到网络吸收", 18, False, BLUE)
    hline(s, 0.68, 3.25, 12.55, 3.25, BLACK, 1.0)
    text(s, 0.68, 3.42, 11.9, 0.35, "复杂系统分析课程汇报　小组成员：〔填写姓名〕", 13, False, GRAY)
    text(s, 0.68, 3.86, 11.9, 0.35, "2021–2023 · FAOSTAT · 56 个固定进口方", 13.5, True, BLUE)
    steps = [("结构：网络与份额", LIGHTBLUE, BLUE), ("冲击：减供与残余", LIGHTRED, RED), ("吸收：增长与替代", LIGHTGREEN, GREEN)]
    x, w, gap = 0.65, 3.95, 0.20
    for i, (label, fill, ink) in enumerate(steps):
        box(s, x, 5.05, w, 0.95, label, 15, True, ink, fill)
        if i:
            arrow(s, x - gap, 5.52, x, 5.52)
        x += w + gap
    text(s, 0.65, 6.30, 11.9, 0.30, "一条主线：从直接暴露到网络吸收；三色只表示语义。", 11.5, False, GRAY)
    notes(s, "封面只留题目、范围和三色语义。具体目的、意义、思想、流程在下一页的流程图里。")


def page_flow(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    shell(s,
          "实验总览：目的、意义、思想与流程",
          "采购来源更多、份额更均衡，不等于对指定供应组合更安全；要同时看结构、冲击和网络吸收。",
          "三条证据链：跨年变化、等量减供、网络吸收；一条主线：直接暴露 → 实际吸收。")
    x0, w, gap = 0.45, 3.99, 0.22
    xs = [x0 + i * (w + gap) for i in range(3)]
    # top row: strictly equal boxes
    box(s, xs[0], 2.00, w, 0.80, "实验目的\n分散度 vs 共同暴露", 12.8, True, RED, LIGHTRED)
    box(s, xs[1], 2.00, w, 0.80, "实际意义\n识别高风险进口方；判断替代够不够", 11.5, True, BLUE, LIGHTBLUE)
    box(s, xs[2], 2.00, w, 0.80, "核心思想\n直接暴露 ≠ 实际缺口；看网络吸收", 11.5, True, GREEN, LIGHTGREEN)
    for x in xs:
        arrow(s, x + w / 2, 2.80, x + w / 2, 3.00)

    # full-width data bar
    box(s, x0, 3.00, 3 * w + 2 * gap, 0.52,
        "数据与口径｜FAOSTAT 2021–2023 · 进口方申报 · 56 个固定进口方", 11.8, True, BLUE, LIGHTBLUE)
    for x in xs:
        arrow(s, x + w / 2, 3.52, x + w / 2, 3.75)

    cols = [
        ("跨年变化", LIGHTBLUE, BLUE, [
            "HHI vs 俄乌份额", "16 / 56 背离", "10 / 56 过双门槛",
        ], "希腊：HHI 0.319→0.226；俄乌 23.2%→43.8%"),
        ("等量减供", LIGHTRED, RED, [
            "出口组合匹配 ±20%", "每组减供 1,000 万吨", "28 / 29 前十零重合",
        ], "68 次中 41 次零重合；其他组合 567/1,381"),
        ("网络吸收", LIGHTGREEN, GREEN, [
            "损失 Lᵢ → 增长 Aₑ", "冲击前边 + LP 分配", "98.63% 被吸收",
        ], "0.160 Mt 残余；64/66 完全吸收"),
    ]
    for x, (head, fill, ink, items, detail) in zip(xs, cols):
        box(s, x, 3.75, w, 0.42, head, 13.5, True, ink, fill)
        y = 4.35
        for i, label in enumerate(items):
            color = RED if ("16 / 56" in label or "28 / 29" in label or "98.63%" in label) else BLACK
            box(s, x, y, w, 0.42, label, 11.2, False, color, PALE)
            if i:
                arrow(s, x + w / 2, y - 0.16, x + w / 2, y)
            y += 0.55
        box(s, x, 6.00, w, 0.52, detail, 11.2, False, RED if "希腊" in detail or "0.160" in detail else BLACK, LIGHTBLUE)
    box(s, x0, 6.70, 3 * w + 2 * gap, 0.28,
        "政策含义：保护核心、寻找替代边、盯住残余；边界：描述性核算，不是因果识别。",
        11.0, False, NAVY, PALE)
    footer(s, "流程：目的 → 数据与口径 → 三条证据链 → 吸收结构 → 政策边界；所有数字可回到结果表。")
    notes(s, "这页是整场汇报的地图：先讲目的和意义，再讲三条证据链。"
             "跨年看背离，等量减供看名单换位，网络吸收看真实增长补上了多少。")


def page_data(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    shell(s,
          "数据与网络：一张年度有向加权图",
          "贸易关系决定冲击沿哪些边传导；申报口径决定哪些边可见、哪些边缺失。",
          "FAOSTAT 2021–2023，小麦、吨、正流量、去自环；进口方申报为主口径，出口方记录补缺；固定 56 个进口方。")
    box(s, 0.45, 2.05, 7.45, 4.90, "", 10, False, BLACK, WHITE)
    img(s, VIS / "network_2023.png", 0.55, 2.12, 7.25, 4.55)
    text(s, 0.55, 6.55, 7.25, 0.25, "2023 年主要流向：前 14 进口方 / 前 14 出口国；红色=俄乌，灰色=其他。", 10.2, False, GRAY)

    box(s, 8.05, 2.05, 4.80, 2.55, "", 10, False, BLACK, WHITE)
    table(s, 8.15, 2.15, 4.60, 2.35,
          ["年份", "节点", "有向边", "密度"],
          [["2021", "166", "1,741", "6.36%"],
           ["2022", "166", "1,646", "6.01%"],
           ["2023", "164", "1,650", "6.17%"]],
          widths=[1.0, 0.95, 1.35, 1.30], size=12.2)

    box(s, 8.05, 4.75, 4.80, 2.15, "", 10, False, BLACK, WHITE)
    text(s, 8.18, 4.84, 4.55, 0.30, "口径与规模", 15, True, NAVY)
    text(s, 8.18, 5.18, 4.55, 1.62,
         "• 2023：164 节点、1,650 条边，平均入度 10.1；\n"
         "• 前 15 条边占当年记录吨数 31.9%；\n"
         "• 2022/2023 缺俄罗斯出口方记录，进口方仍记录 2,244/3,396 万吨；\n"
         "• 主口径与补缺口径都报，避免把申报差异当结构变化。\n"
         "• 所有实验使用完整年度网络；两侧申报差异不改变主结论。",
         11.8, False, BLACK)
    footer(s, "FAOSTAT Detailed Trade Matrix；密度 = M / [N(N−1)]；节点按国家或地区合并。")
    notes(s, "数据页重点：箭头方向、权重含义、进口方申报、56 个固定进口方。"
             "2022/2023 俄罗斯出口方记录缺失，是主口径选择进口方申报的直接理由。")


def page_exp1(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    shell(s,
          "跨年变化：16 / 56 的进口方分散度下降、俄乌份额上升",
          "识别“来源更多、但对指定组合更依赖”的进口方；这类进口方在共同减供下更脆弱。",
          "HHI 变化 vs 俄乌份额变化（2021→2023）；双门槛：HHI ≤ −0.02 且俄乌份额 ≥ +5pp。")
    box(s, 0.45, 2.05, 7.15, 4.90, "", 10, False, BLACK, WHITE)
    img(s, FIG / "01_importer_changes.png", 0.55, 2.12, 6.95, 4.55)
    text(s, 0.55, 6.55, 6.95, 0.25, "每个点一个进口方；左上象限=HHI 下降、俄乌份额上升。", 10.2, False, GRAY)

    box(s, 7.80, 2.05, 5.05, 2.05, "", 10, False, BLACK, WHITE)
    text(s, 7.92, 2.14, 4.80, 0.30, "总体：背离不是个例", 15, True, NAVY)
    box(s, 7.92, 2.55, 2.35, 1.30, "16 / 56\n背离", 19, True, RED, PALE)
    box(s, 10.40, 2.55, 2.30, 1.30, "10 / 56\n过双门槛", 19, True, NAVY, PALE)

    box(s, 7.80, 4.30, 5.05, 2.65, "", 10, False, BLACK, WHITE)
    text(s, 7.92, 4.39, 4.80, 0.30, "幅度最大的五个", 15, True, NAVY)
    table(s, 7.92, 4.76, 4.80, 1.95,
          ["进口方", "HHI 变化", "俄乌份额"],
          [["阿曼", "−0.060", "+48.2pp"],
           ["波兰", "−0.067", "+40.6pp"],
           ["约旦", "−0.252", "+26.1pp"],
           ["罗马尼亚", "−0.183", "+25.3pp"],
           ["巴西", "−0.403", "+21.0pp"]],
          widths=[1.55, 1.55, 1.70], size=12.0)
    footer(s, "主口径：进口方申报；补缺口径下 18 个背离、10 个过双门槛仍是同一组。")
    notes(s, "读图：左上象限。16 个背离，10 个过双门槛。表里五个是幅度最大的。"
             "注意补缺口径下背离变 18 个，但过双门槛仍是同一组 10 个。")


def page_exp2(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    shell(s,
          "等量减供：同样 1,000 万吨，高暴露名单随出口组合改变",
          "减供总量相同，换一组出口方，最受伤的进口方会变；不能用“总量”替代“组合”。",
          "出口规模匹配 ±20%；沿既有边同比例减供 1,000 万吨；比较暴露前十与减量 ≥10% 名单。")
    box(s, 0.45, 2.05, 7.25, 4.90, "", 10, False, BLACK, WHITE)
    img(s, FIG / "03_equal_shock_left.png", 0.55, 2.12, 7.05, 4.55)
    text(s, 0.55, 6.55, 7.05, 0.25, "2023 年：俄乌 vs 澳加，每组减供 1,000 万吨；纵轴统一 0%–20%。", 10.2, False, GRAY)

    box(s, 7.90, 2.05, 4.95, 2.15, "", 10, False, BLACK, WHITE)
    text(s, 8.02, 2.14, 4.70, 0.30, "同一减供量，结果换位", 15, True, NAVY)
    box(s, 8.02, 2.55, 2.20, 1.35, "埃及\n16.8% → 0.4%", 16, True, RED, PALE)
    box(s, 10.35, 2.55, 2.20, 1.35, "日本\n0.0% → 13.0%", 16, True, BLUE, PALE)

    box(s, 7.90, 4.40, 4.95, 2.55, "", 10, False, BLACK, WHITE)
    text(s, 8.02, 4.49, 4.70, 0.30, "前十名单重合程度", 15, True, NAVY)
    table(s, 8.02, 4.86, 4.70, 1.90,
          ["比较范围", "次数", "零重合"],
          [["俄乌 vs 其他", "29", "28 (96.6%)"],
           ["均接近俄乌规模", "68", "41 (60.3%)"],
           ["其他彼此相近", "1,381", "567 (41.1%)"]],
          widths=[2.10, 1.05, 1.55], size=12.0)
    footer(s, "前十按减量占原进口量比例排序；≥10% 名单对固定阈值敏感，正文主报前十排序。")
    notes(s, "左图：埃及在俄乌情景 16.8%，澳加情景 0.4%；日本反过来 0→13%。"
             "右表：29 次俄乌对照 28 次前十完全分开；其他组合之间也有 41/68。")


def page_abs_method(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    shell(s,
          "新增：从暴露到吸收，网络实际吸收了多少",
          "直接暴露回答“谁依赖俄乌”；吸收回答“冲击发生后，其他出口国的真实增长补上了多少、谁被剩下”。",
          "损失 L_i = 俄乌进口减少；增长 A_e = 其他出口国出口增加；沿冲击前边用 LP 分配，输出吸收/残余。")
    nodes = [
        ("俄乌减供", LIGHTRED, RED),
        ("进口损失 Lᵢ", LIGHTRED, RED),
        ("其他出口国增长 Aₑ", LIGHTBLUE, BLUE),
        ("冲击前贸易边", LIGHTBLUE, NAVY),
        ("LP 分配", LIGHTBLUE, BLUE),
        ("吸收 / 残余", LIGHTGREEN, GREEN),
    ]
    x0, w, gap = 0.45, 1.92, 0.14
    for i, (lab, fill, ink) in enumerate(nodes):
        x = x0 + i * (w + gap)
        box(s, x, 2.02, w, 0.72, lab, 11.8, True, ink, fill)
        if i:
            arrow(s, x - gap, 2.38, x, 2.38)

    box(s, 0.45, 2.95, 5.15, 3.75, "", 10, False, BLACK, WHITE)
    text(s, 0.60, 3.04, 4.85, 0.30, "线性规划", 15, True, NAVY)
    img(s, HERE / "lp_formula.png", 0.55, 3.40, 4.95, 1.40)
    text(s, 0.60, 4.95, 4.85, 1.10,
         "rigid：只用冲击前一年贸易边\n"
         "rewire：允许 2021–2023 历史边，τ=0.10\n"
         "100 次随机扰动；输出吸收率与残余",
         12.5, False, BLACK, line_spacing=1.3)
    text(s, 0.60, 6.05, 4.85, 0.55,
         "为什么不用“全需求重路由”：那会把现有贸易流任意改道，制造零暴露国家被重新分配伤害的假象。",
         10.6, False, GRAY)

    box(s, 5.80, 2.95, 7.05, 3.75, "", 10, False, BLACK, WHITE)
    img(s, VIS / "absorption_frame_3.png", 5.90, 3.02, 6.85, 3.30)
    text(s, 5.90, 6.37, 6.85, 0.24, "绿色=其他出口国增长吸收；红色虚线=俄乌减供；红圈=未完全吸收。", 9.8, False, GRAY)
    box(s, 0.45, 6.82, 12.40, 0.22, "11.67 Mt 损失　|　11.51 Mt 吸收（98.63%）　|　0.160 Mt 残余　|　64 / 66 完全吸收",
        12.5, True, NAVY, PALE)
    footer(s, "LP：线性规划；Aₑ、Lᵢ 均来自相邻两年真实变化；不是对未来的预测。")
    notes(s, "先说为什么不用“全需求重路由”：那会把现有贸易流任意改道。这里只分配真实出口增长、只走冲击前边。"
             "2022 年 11.67 Mt 损失，98.63% 被吸收，残余 0.160 Mt。")


def page_abs_who(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    shell(s,
          "吸收结构：法国、阿根廷、印度是主力；墨西哥、尼加拉瓜被剩下",
          "总量吸收率高不等于没有脆弱点；残余集中在没有“增长型替代边”的小进口方。",
          "吸收贡献 = 各出口国沿冲击前边流向受影响进口方的增长量；对比 2022 与 2023。")
    box(s, 0.45, 2.05, 7.55, 4.90, "", 10, False, BLACK, WHITE)
    img(s, VIS / "absorber_bars.png", 0.55, 2.12, 7.35, 4.55)
    text(s, 0.55, 6.55, 7.35, 0.25, "2022 年实际吸收贡献（千吨）；不是出口总量。", 10.2, False, GRAY)

    box(s, 8.15, 2.05, 4.70, 2.10, "", 10, False, BLACK, WHITE)
    text(s, 8.27, 2.14, 4.45, 0.30, "主要吸收国（2022）", 15, True, NAVY)
    text(s, 8.27, 2.50, 4.45, 1.50,
         "法国　2.81 Mt\n阿根廷　2.23 Mt\n印度　1.79 Mt\n巴西　1.18 Mt\n澳大利亚　0.81 Mt",
         13.5, True, GREEN)

    box(s, 8.15, 4.30, 4.70, 1.05, "", 10, False, BLACK, WHITE)
    text(s, 8.27, 4.36, 4.45, 0.30, "残余（2022，rigid）", 14.5, True, RED)
    text(s, 8.27, 4.68, 4.45, 0.55, "墨西哥 94,750 t\n尼加拉瓜 64,866 t", 12.8, True, RED)

    box(s, 8.15, 5.50, 4.70, 1.45, "", 10, False, BLACK, WHITE)
    table(s, 8.25, 5.58, 4.50, 1.28,
          ["冲击", "损失", "吸收"],
          [["2021→22", "11.67 Mt", "98.63%"],
           ["2022→23", "3.36 Mt", "99.01%"]],
          widths=[1.35, 1.55, 1.60], size=12.0)
    footer(s, "损失最大的五个进口方全部被完全吸收；风险不在“暴露最大”，而在“没有替代边”。")
    notes(s, "总吸收率 98.6%，但墨西哥和尼加拉瓜完全没被吸收。原因不是它们损失大，而是没有增长型替代边。"
             "法国、阿根廷、印度、巴西、澳大利亚是实际吸收主力。")


def page_discussion(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    shell(s,
          "讨论：能说什么，不能说什么",
          "把结论强度写清楚，比多跑一个指标更重要；情景核算不能替代因果识别。",
          "三条能说 + 三条不能说 + 下一步；所有数字都能回到结果表。")
    box(s, 0.45, 2.05, 6.10, 4.55, "", 10, False, BLACK, WHITE)
    box(s, 0.55, 2.15, 5.90, 0.55, "能说", 16, True, NAVY, LIGHTBLUE)
    text(s, 0.70, 2.95, 5.60, 2.75,
         "• 采购分散度与共同暴露可以背离：16/56。\n"
         "• 换一组出口方，高暴露名单会改变：28/29 前十零重合。\n"
         "• 真实减供下吸收 98.63%，残余集中在少数进口方。\n"
         "• 主要吸收国是法国、阿根廷、印度、巴西、澳大利亚。\n"
         "• 2023 年损失 3.36 Mt，吸收 99.01%。",
         15.2, False, BLACK, anchor=MSO_ANCHOR.TOP, line_spacing=1.5)
    box(s, 6.80, 2.05, 6.10, 4.55, "", 10, False, BLACK, WHITE)
    box(s, 6.90, 2.15, 5.90, 0.55, "不能说 / 边界", 16, True, RED, LIGHTRED)
    text(s, 7.05, 2.95, 5.60, 2.75,
         "• 直接减量 ≠ 实际缺口：替代采购、库存、价格未建模。\n"
         "• 吸收核算不是因果识别：增长也可能由价格驱动。\n"
         "• 对照年份不均：68 次中 63 次来自 2022。\n"
         "• 不能把“吸收贡献”当成出口国的政策贡献。\n"
         "• 不能把 2022 年结果外推到所有年份/商品。",
         15.2, False, RED, anchor=MSO_ANCHOR.TOP, line_spacing=1.5)

    cards_left = [
        ("跨年\n16 / 56", LIGHTBLUE, BLUE),
        ("减供\n28 / 29", LIGHTRED, RED),
        ("吸收\n98.63%", LIGHTGREEN, GREEN),
    ]
    for i, (lab, fill, ink) in enumerate(cards_left):
        box(s, 0.70 + i * 1.80, 5.45, 1.70, 0.90, lab, 15, True, ink, fill)
    cards_right = [
        ("非因果", LIGHTRED, RED),
        ("年份不均", LIGHTRED, RED),
        ("不外推", LIGHTRED, RED),
    ]
    for i, (lab, fill, ink) in enumerate(cards_right):
        box(s, 7.05 + i * 1.80, 5.45, 1.70, 0.90, lab, 15, True, ink, fill)
    box(s, 0.45, 6.78, 12.45, 0.26,
        "下一步：把吸收核算扩展到更多年份与更多商品（玉米、大豆），并把出口增长、物流能力、库存水平一起看。",
        11.5, False, NAVY, PALE)
    footer(s, "所有“下线/修复/吸收”均为静态网络上的情景核算，不代表对真实贸易的操作建议。")
    notes(s, "左边能说，右边不能说。最后一句：我们测量的是既有关系下的直接减供与网络吸收，不是完整供应链模型。")


def page_team(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    shell(s,
          "分工：四条工作线，工作量对等",
          "每条线都有独立交付，同时互相复核；不是“一个人做全部、其他人挂名”。",
          "数据 → 常规实验 → 网络吸收 → 可视化/汇报；每条线 3 项主任务 + 共同复核。")
    cards = [
        (0.45, 2.00, "数据与网络｜〔姓名〕", LIGHTBLUE, BLUE, [
            "FAOSTAT 清洗：两套边表、56 进口方",
            "数据审计：申报差异、补缺、门槛",
            "网络构建：年度图、口径与锚点",
            "交付：clean_edges / clean_nodes / 数据字典",
        ]),
        (6.55, 2.00, "常规实验｜〔姓名〕", LIGHTRED, RED, [
            "跨年指标：HHI、俄乌份额、背离",
            "等量减供：组合匹配、1,000 万吨",
            "敏感性：补缺口径、门槛、分担",
            "交付：importer_changes / scenario_*",
        ]),
        (0.45, 4.25, "网络吸收｜〔姓名〕", LIGHTGREEN, GREEN, [
            "损失/增长：Lᵢ、Aₑ、冲击前边",
            "LP 与吸收率：rigid/rewire、100 次",
            "验证：2022 实际冲击、2023 对照",
            "交付：absorption_* / summary.json",
        ]),
        (6.55, 4.25, "可视化与汇报｜〔姓名〕", LIGHTBLUE, BLUE, [
            "静态图与动态 GIF：三帧、演化",
            "10 页 PPT：版式、流程图、讲稿",
            "报告整合：图表、口径、答辩",
            "交付：GIF/PNG / 10 页 PPT / 讲稿",
        ]),
    ]
    for x, y, head, fill, ink, tasks in cards:
        box(s, x, y, 6.25, 2.08, "", 10, False, BLACK, WHITE)
        box(s, x + 0.10, y + 0.10, 6.05, 0.45, head, 15, True, ink, fill)
        body = "\n".join("• " + t for t in tasks)
        text(s, x + 0.18, y + 0.66, 5.95, 1.30, body, 12.8, False, BLACK, line_spacing=1.35)

    box(s, 0.45, 6.65, 12.40, 0.32,
        "共同：每周同步、交叉复核、数据/代码/图表三件套；答辩前两次联排。",
        12.0, False, NAVY, PALE)
    footer(s, "四条线的工作量按“数据准备—实验—验证—交付”均分；姓名在答辩前替换。")
    notes(s, "四个人不是按章节分工，而是按工作线分工：每条线都有数据、实验、验证和交付物，"
             "并且互相复核。这样任何一条线出问题，其他人都能接手。")


def page_appendix(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    shell(s,
          "附录：数据口径与复核",
          "进口方/出口方申报差异决定补缺与样本；把口径写清楚，结论才可复核。",
          "主口径=进口方申报；补缺=出口方记录；样本门槛 25/50/100 万吨三档；两套口径都报。")
    box(s, 0.45, 2.05, 6.15, 2.55, "", 10, False, BLACK, WHITE)
    text(s, 0.58, 2.13, 5.85, 0.30, "进出口两侧申报差异", 15, True, NAVY)
    table(s, 0.58, 2.48, 5.85, 2.02,
          ["年份", "双侧均申报", "吨数有差异", "出口方补齐"],
          [["2021", "1,106", "1,041", "457"],
           ["2022", "1,032", "964", "497"],
           ["2023", "1,023", "974", "487"]],
          widths=[0.95, 1.55, 1.55, 1.55], size=12.2)
    text(s, 0.58, 4.62, 5.85, 0.55,
         "俄出口方记录缺失；\n进口方仍记录 2,244 / 3,396 万吨（2022/2023）。",
         11.8, False, BLACK)

    box(s, 6.85, 2.05, 6.05, 2.55, "", 10, False, BLACK, WHITE)
    text(s, 6.98, 2.13, 5.75, 0.30, "样本门槛与跨年背离", 15, True, NAVY)
    table(s, 6.98, 2.48, 5.75, 2.02,
          ["门槛", "进口方", "主口径", "补缺", "严格"],
          [["25 万吨", "64", "18", "20", "12/12"],
           ["50 万吨", "56", "16", "18", "10/10"],
           ["100 万吨", "38", "11", "12", "6/6"]],
          widths=[1.25, 1.05, 1.10, 1.10, 1.20], size=12.0)
    text(s, 6.98, 4.62, 5.75, 0.55,
         "三种门槛下，两种申报口径识别出的“明显背离”数量一致。",
         11.8, False, BLACK)

    # reproduce flow
    steps = [("贸易边表", LIGHTBLUE, BLUE), ("跨年指标", LIGHTBLUE, BLUE), ("减供情景", LIGHTRED, RED),
             ("网络吸收", LIGHTGREEN, GREEN), ("图表/报告", LIGHTBLUE, NAVY)]
    x0, w, gap = 0.55, 2.28, 0.16
    for i, (lab, fill, ink) in enumerate(steps):
        x = x0 + i * (w + gap)
        box(s, x, 5.25, w, 0.72, lab, 12.5, True, ink, fill)
        if i:
            arrow(s, x - gap, 5.61, x, 5.61)
    text(s, 0.55, 6.18, 12.4, 0.28,
         "数据版本：FAOSTAT 2025-12-18 · 样本 SHA-256 固定 · Python 3.12；关键脚本：prepare_trade_data.py / analyze_trade.py / absorption_analysis.py。",
         10.6, False, GRAY)
    box(s, 0.55, 6.55, 12.30, 0.30,
        "复核原则：主口径与补缺口径都报；样本门槛三档都报；所有数字可回到结果表。",
        11.8, False, NAVY, PALE)
    footer(s, "关键表：importer_changes.csv、scenario_exposure.csv、absorption_2022_main.csv。")
    notes(s, "附录只回答口径：为什么用进口方申报，补缺怎么改变覆盖，样本门槛怎么影响结论。")


def main():
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    cover(prs)
    page_flow(prs)
    page_data(prs)
    page_exp1(prs)
    page_exp2(prs)
    page_abs_method(prs)
    page_abs_who(prs)
    page_discussion(prs)
    page_team(prs)
    page_appendix(prs)
    prs.save(str(OUT))
    print("saved", OUT, "slides", len(prs.slides))


if __name__ == "__main__":
    main()
