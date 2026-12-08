# -*- coding: utf-8 -*-
"""生成“结论版”PPT 式 PDF：16:9，结论先行，图表 + 图标，方法简要解读。"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Ellipse
from matplotlib.backends.backend_pdf import PdfPages

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(BASE)
FIG = os.path.join(BASE, "figures")
OUT = os.path.join(BASE, "非关键节点瓦解_结论版.pdf")

W, H = 13.333, 7.5
ASPECT = H / W

NAVY = "#1F2A44"
BLUE = "#2F6FB0"
ORANGE = "#E07B1A"
RED = "#C7413B"
GREEN = "#2E8B57"
TEAL = "#2A9D8F"
GRAY = "#6B7280"
LIGHT = "#F4F6F8"
BORDER = "#E1E5EA"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ---------------------------------------------------------------------------
# 基础绘图工具
# ---------------------------------------------------------------------------
def slide():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, fc=LIGHT, ec="none", zorder=0))
    return fig, ax


def txt(ax, x, y, s, size=12, color=NAVY, weight="normal", ha="left",
        va="top", z=10, alpha=1.0, linespacing=1.35, family=None):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight,
            ha=ha, va=va, zorder=z, alpha=alpha, linespacing=linespacing,
            fontfamily=family)


def card(ax, x, y, w, h, fc=WHITE, ec=BORDER, lw=1.0, rad=0.012, z=1):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rad}",
        fc=fc, ec=ec, lw=lw, zorder=z))


def dot(ax, x, y, r, fc, ec="none", z=5, alpha=1.0):
    ax.add_patch(Ellipse((x, y), 2 * r * ASPECT, 2 * r,
                         fc=fc, ec=ec, zorder=z, alpha=alpha))


def ring(ax, x, y, r, ec, lw=1.8, z=5):
    ax.add_patch(Ellipse((x, y), 2 * r * ASPECT, 2 * r,
                         fc="none", ec=ec, lw=lw, zorder=z))


def icon_check(ax, x, y, r=0.028, color=GREEN):
    dot(ax, x, y, r, color, z=5)
    ax.plot([x - 0.40 * r * ASPECT, x - 0.08 * r * ASPECT, x + 0.46 * r * ASPECT],
            [y - 0.02 * r, y - 0.38 * r, y + 0.36 * r],
            color=WHITE, lw=2.4, solid_capstyle="round", zorder=6)


def icon_cross(ax, x, y, r=0.028, color=RED):
    dot(ax, x, y, r, color, z=5)
    d = 0.38 * r
    ax.plot([x - d * ASPECT, x + d * ASPECT], [y - d, y + d],
            color=WHITE, lw=2.4, solid_capstyle="round", zorder=6)
    ax.plot([x - d * ASPECT, x + d * ASPECT], [y + d, y - d],
            color=WHITE, lw=2.4, solid_capstyle="round", zorder=6)


def icon_hub(ax, x, y, R=0.12, color=BLUE, alpha=1.0):
    for k in range(8):
        th = 2 * np.pi * k / 8
        xx = x + R * np.cos(th) * ASPECT
        yy = y + R * np.sin(th)
        ax.plot([x, xx], [y, yy], color="#C7CDD6", lw=1.1, alpha=alpha, zorder=3)
        dot(ax, xx, yy, 0.011, "#8A94A6", z=4, alpha=alpha)
    dot(ax, x, y, 0.024, color, z=6, alpha=alpha)


def icon_bridge(ax, x, y, color=ORANGE):
    left = [(x - 0.050, y + 0.028), (x - 0.058, y - 0.008), (x - 0.042, y - 0.036)]
    right = [(x + 0.050, y + 0.028), (x + 0.058, y - 0.008), (x + 0.042, y - 0.036)]
    for p in left + right:
        ax.plot([x, p[0]], [y, p[1]], color="#C7CDD6", lw=1.0, zorder=3)
        dot(ax, p[0], p[1], 0.010, "#8A94A6", z=4)
    dot(ax, x, y, 0.017, color, z=6)


def icon_clock(ax, x, y, r=0.028, color=NAVY):
    ring(ax, x, y, r, color, lw=2.0)
    ax.plot([x, x], [y, y + 0.58 * r], color=color, lw=2.0, zorder=6)
    ax.plot([x, x + 0.50 * r * ASPECT], [y, y], color=color, lw=2.0, zorder=6)


def icon_scale(ax, x, y, r=0.028, color=NAVY):
    ax.plot([x, x], [y - r, y + 0.80 * r], color=color, lw=2.0, zorder=6)
    ax.plot([x - r * ASPECT, x + r * ASPECT], [y + 0.72 * r, y + 0.72 * r],
            color=color, lw=2.0, zorder=6)
    for sgn in (-1, 1):
        xx = x + sgn * 0.62 * r * ASPECT
        ax.plot([xx, xx], [y + 0.72 * r, y + 0.22 * r], color=GRAY, lw=1.0, zorder=5)
        ax.plot([xx - 0.20 * r * ASPECT, xx + 0.20 * r * ASPECT],
                [y + 0.22 * r, y + 0.22 * r], color=GRAY, lw=2.0, zorder=5)


def icon_target(ax, x, y, r=0.028, color=BLUE):
    ring(ax, x, y, r, color, lw=2.0)
    ring(ax, x, y, r * 0.58, color, lw=1.6)
    dot(ax, x, y, r * 0.18, color, z=6)


def badge(ax, x, y, n, r=0.020, color=BLUE):
    dot(ax, x, y, r, color, z=5)
    txt(ax, x, y, str(n), 10, WHITE, "bold", ha="center", va="center", z=7)


def header(ax, kicker, title, subtitle=None):
    ax.add_patch(Rectangle((0.045, 0.888), 0.010, 0.050, fc=BLUE, ec="none", zorder=3))
    txt(ax, 0.068, 0.925, kicker, 10, "#8A94A6", va="center")
    txt(ax, 0.045, 0.855, title, 26, NAVY, "bold", va="top")
    if subtitle:
        txt(ax, 0.045, 0.782, subtitle, 12.5, "#5B6472", va="top")


def footer(ax, page):
    txt(ax, 0.045, 0.028, "CAVIAR 非关键节点瓦解探究 · 结论版", 8.5, "#9AA3AF", va="center")
    txt(ax, 0.955, 0.028, str(page), 8.5, "#9AA3AF", ha="right", va="center")


def add_image(fig, path, box):
    """等比放入 box=(x0,y0,w,h)，不拉伸。"""
    img = plt.imread(path)
    ih, iw = img.shape[:2]
    ar = iw / ih
    x0, y0, w, h = box
    if w * W / (h * H) > ar:
        hh = h
        ww = h * H * ar / W
    else:
        ww = w
        hh = w * W / ar / H
    ax = fig.add_axes([x0 + (w - ww) / 2, y0 + (h - hh) / 2, ww, hh])
    ax.imshow(img)
    ax.axis("off")


# ---------------------------------------------------------------------------
# 各页
# ---------------------------------------------------------------------------
def s01_cover(pdf):
    fig, ax = slide()
    # 右侧网络图标
    icon_hub(ax, 0.815, 0.58, R=0.20, color=BLUE, alpha=0.95)
    for k in range(8):
        th = 2 * np.pi * k / 8
        xx = 0.815 + 0.20 * np.cos(th) * ASPECT
        yy = 0.58 + 0.20 * np.sin(th)
        dot(ax, xx, yy, 0.012, "#8A94A6")
    txt(ax, 0.815, 0.32, "N1：度 60，连接全部 8 个社区", 9.5, "#8A94A6", ha="center", va="top")

    ax.add_patch(Rectangle((0.045, 0.885), 0.012, 0.050, fc=BLUE, ec="none", zorder=3))
    txt(ax, 0.07, 0.910, "复杂系统课程 · CAVIAR 贩毒网络", 11, "#6B7280", va="center")
    txt(ax, 0.045, 0.80, "抓捕“不那么关键”的节点，\n能否瓦解犯罪网络？", 34, NAVY, "bold",
        va="top", linespacing=1.30)
    txt(ax, 0.045, 0.52, "结论版：先看答案，再看方法", 17, "#5B6472", va="top")

    chips = [
        (0.045, "严格替代：不行", RED),
        (0.255, "混合替代：可行", GREEN),
        (0.455, "最优做法：擒王 + 断桥", BLUE),
    ]
    for x, label, color in chips:
        w = 0.19 if len(label) <= 8 else 0.26
        ax.add_patch(FancyBboxPatch((x, 0.33), w, 0.070,
                                    boxstyle="round,pad=0,rounding_size=0.010",
                                    fc=color, ec="none", zorder=4))
        txt(ax, x + w / 2, 0.365, label, 11, WHITE, "bold", ha="center", va="center", z=6)

    txt(ax, 0.045, 0.14, "基于 CAVIAR 110 节点、205 条边、11 个两月阶段", 10, "#8A94A6", va="center")
    txt(ax, 0.045, 0.095, "2026-12-08", 10, "#8A94A6", va="center")
    pdf.savefig(fig)
    plt.close(fig)


def s02_conclusion(pdf):
    fig, ax = slide()
    header(ax, "CONCLUSION", "先看结论：一句话回答老师",
           "只抓非关键不行；但用 1–2 个桥节点替代 1–2 个头目，可行。")
    cards = [
        (0.040, RED, "严格只抓非关键", "38 人", "才把最大连通块压到 50%",
         "抓关键人物只要 5 人\n→ 7.6 倍代价", "cross"),
        (0.355, GREEN, "3 关键 + 2 非关键", "42.7%", "5 人，接近抓满 5 关键的 39.1%",
         "N82、N13 补位\n少抓 2 个头目", "check"),
        (0.670, BLUE, "4 关键 + N8", "37.3%", "5 人，反而优于 5 关键的 39.1%",
         "N8 替代 N87\n效果不降反升", "target"),
    ]
    for x, color, title, big, desc, small, ic in cards:
        y, w, h = 0.20, 0.290, 0.50
        card(ax, x, y, w, h)
        ax.add_patch(Rectangle((x + 0.02, y + h - 0.012), w - 0.04, 0.010,
                               fc=color, ec="none", zorder=3))
        if ic == "cross":
            icon_cross(ax, x + 0.045, y + h - 0.075, 0.026, color)
        elif ic == "check":
            icon_check(ax, x + 0.045, y + h - 0.075, 0.026, color)
        else:
            icon_target(ax, x + 0.045, y + h - 0.075, 0.026, color)
        txt(ax, x + 0.082, y + h - 0.060, title, 11.5, NAVY, "bold", va="center")
        txt(ax, x + 0.040, y + 0.285, big, 31, color, "bold", va="top",
            family=["DejaVu Sans", "SimHei"])
        txt(ax, x + 0.040, y + 0.185, desc, 10.5, "#4B5563", va="top")
        txt(ax, x + 0.040, y + 0.070, small, 9.3, "#8A94A6", va="top")

    ax.add_patch(FancyBboxPatch((0.045, 0.075), 0.91, 0.070,
                                boxstyle="round,pad=0,rounding_size=0.010",
                                fc="#EAF2F8", ec="none", zorder=3))
    txt(ax, 0.50, 0.110,
        "关键不是“完全不抓头目”，而是“少抓 1–2 个头目，用 1–2 个跨社区桥节点补位”。",
        13.5, NAVY, "bold", ha="center", va="center")
    footer(ax, 2)
    pdf.savefig(fig)
    plt.close(fig)


def s03_method(pdf):
    fig, ax = slide()
    header(ax, "METHOD", "怎么做：四步，一句话解释",
           "方法不复杂，关键是每一步都在回答“如果不能全抓，最少抓谁”。")
    rows = [
        ("定义关键人物", "11 种“谁更重要”的算法投票，前 5 名恰好是 5 名已知人物。"),
        ("约束贪心", "每一步抓“最能拆散网络”的人，但不许碰关键人物。"),
        ("混合矩阵", "把“能抓 0–5 个头目”的 32 种组合都算一遍。"),
        ("模拟退火 + 对照", "计算机反复试组合找等人数最优；再用随机重连网络和 11 个阶段做对照。"),
    ]
    ys = [0.640, 0.505, 0.370, 0.235]
    for i, ((title, desc), y) in enumerate(zip(rows, ys), 1):
        badge(ax, 0.075, y, i, 0.018, BLUE)
        txt(ax, 0.105, y + 0.012, title, 13.5, NAVY, "bold", va="center")
        txt(ax, 0.105, y - 0.028, desc, 10.3, "#5B6472", va="top")

    card(ax, 0.635, 0.160, 0.325, 0.560)
    txt(ax, 0.660, 0.690, "指标怎么读", 13, NAVY, "bold", va="top")
    metrics = [
        ("最大连通块比例", "还能互相联系的最大一群人占多少。"),
        ("碎片化", "网络被切成多少块。"),
        ("保护代价", "不抓头目要多花几倍人数。"),
        ("成本盈亏平衡", "中层便宜到什么程度，混合策略才划算。"),
    ]
    yy = 0.625
    for name, desc in metrics:
        ax.add_patch(Rectangle((0.660, yy - 0.006), 0.008, 0.008, fc=BLUE, ec="none", zorder=4))
        txt(ax, 0.678, yy, name, 10.5, NAVY, "bold", va="top")
        txt(ax, 0.678, yy - 0.030, desc, 9.3, "#6B7280", va="top")
        yy -= 0.105

    txt(ax, 0.045, 0.105,
        "所有数字来自 110 节点、205 条边的 CAVIAR 网络；代码、结果、图都可复现。",
        9.5, "#8A94A6", va="center")
    footer(ax, 3)
    pdf.savefig(fig)
    plt.close(fig)


def s04_result1(pdf):
    fig, ax = slide()
    header(ax, "RESULT 1", "只抓非关键，行不通",
           "关键人物不在，网络的最大连通块降不下来。")
    add_image(fig, os.path.join(FIG, "fig01_lcc_curves.png"),
              (0.025, 0.095, 0.560, 0.635))
    rows = [
        ("50%", "38 人", "抓关键人物：5 人", RED),
        ("20%", "71 人", "抓关键人物：7 人", ORANGE),
        ("10%", "82 人", "抓关键人物：12 人", BLUE),
    ]
    yy = 0.640
    for pct, num, cmp_, color in rows:
        txt(ax, 0.625, yy, pct, 12, "#8A94A6", "bold", va="center")
        txt(ax, 0.690, yy, num, 24, color, "bold", va="center",
            family=["DejaVu Sans", "SimHei"])
        txt(ax, 0.690, yy - 0.055, cmp_, 9.8, "#6B7280", va="top")
        yy -= 0.135
    txt(ax, 0.625, 0.265,
        "换 4 种策略也一样：\n最好的也要 37 人，随机要 52 人。\n\n"
        "原因：N1 是度 60、连接 8 个社区、\n承载 58% 通信量的“总枢纽”。\n他不倒，网络散不了。",
        10.2, NAVY, va="top", linespacing=1.45)
    icon_hub(ax, 0.905, 0.155, R=0.045, color=RED, alpha=0.95)
    footer(ax, 4)
    pdf.savefig(fig)
    plt.close(fig)


def s05_result2(pdf):
    fig, ax = slide()
    header(ax, "RESULT 2", "混合替代，可行",
           "少抓 1–2 个头目，用 1–2 个跨社区桥节点补上。")
    add_image(fig, os.path.join(FIG, "fig03_mixed_substitution.png"),
              (0.025, 0.095, 0.560, 0.635))
    rows = [
        ("3 关键 + 2 非关键", "42.7%", "5 人；与 5 关键的 39.1% 几乎一样", GREEN),
        ("4 关键 + N8", "37.3%", "5 人；反而更好", BLUE),
        ("2 关键 + 4 非关键", "49.1%", "6 人；更激进的替代", ORANGE),
    ]
    yy = 0.610
    for title, num, desc, color in rows:
        dot(ax, 0.630, yy - 0.010, 0.012, color)
        txt(ax, 0.655, yy, title, 13.5, NAVY, "bold", va="top")
        txt(ax, 0.655, yy - 0.040, num, 22, color, "bold", va="top",
            family=["DejaVu Sans", "SimHei"])
        txt(ax, 0.655, yy - 0.090, desc, 9.5, "#6B7280", va="top")
        yy -= 0.165
    txt(ax, 0.625, 0.135,
        "不是“少抓人”，而是“换人抓”：\n把 1–2 个关键人物换成 1–2 个桥节点，\n效果不降反升。",
        11, NAVY, va="top", linespacing=1.45)
    icon_bridge(ax, 0.905, 0.150, color=ORANGE)
    footer(ax, 5)
    pdf.savefig(fig)
    plt.close(fig)


def s06_result3(pdf):
    fig, ax = slide()
    header(ax, "RESULT 3", "谁值得抓？不是度高的人",
           "上层被抓后，真正卡住网络的是“跨社区桥”。")
    add_image(fig, os.path.join(FIG, "fig05_conditional_impact.png"),
              (0.025, 0.095, 0.560, 0.635))
    rows = [
        ("N8", "全局排名 12、度 8；上层被抓后最能拆网（0.10）", BLUE),
        ("N78", "度 3 的“隐藏桥”；上层被抓后损伤 0.045", TEAL),
        ("N82 / N89 / N14 / N37 / N41", "关键路口（割点）或跨社区桥；0.027–0.036", ORANGE),
    ]
    yy = 0.620
    for name, desc, color in rows:
        dot(ax, 0.630, yy - 0.010, 0.012, color)
        txt(ax, 0.655, yy, name, 14.5, NAVY, "bold", va="top")
        txt(ax, 0.655, yy - 0.040, desc, 9.5, "#6B7280", va="top")
        yy -= 0.140
    txt(ax, 0.625, 0.205,
        "共同点：连接多个社区，\n而不是自己认识很多人。\n\n"
        "传统的度 / 介数排名\n会漏掉他们。",
        10.2, NAVY, va="top", linespacing=1.45)
    icon_bridge(ax, 0.905, 0.150, color=ORANGE)
    footer(ax, 6)
    pdf.savefig(fig)
    plt.close(fig)


def s07_result4(pdf):
    fig, ax = slide()
    header(ax, "RESULT 4", "时机很重要",
           "网络越分散，中层抓捕越管用。")
    add_image(fig, os.path.join(FIG, "fig06_temporal.png"),
              (0.025, 0.095, 0.560, 0.635))
    rows = [
        ("早期", "不抓头目的代价 5–12 倍", RED),
        ("P10", "3 人就能把 LCC 压到 50%", ORANGE),
        ("P11", "1 人；N41 单独移除，LCC 95.1% → 46.3%", GREEN),
    ]
    yy = 0.620
    for name, desc, color in rows:
        dot(ax, 0.630, yy - 0.010, 0.012, color)
        txt(ax, 0.655, yy, name, 16, NAVY, "bold", va="top")
        txt(ax, 0.655, yy - 0.045, desc, 9.5, "#6B7280", va="top")
        yy -= 0.145
    txt(ax, 0.625, 0.205,
        "同一个 N41，全局排名只有 13；\n在 P11 却是第一桥。",
        10.5, NAVY, va="top", linespacing=1.45)
    icon_clock(ax, 0.905, 0.155, 0.028, NAVY)
    footer(ax, 7)
    pdf.savefig(fig)
    plt.close(fig)


def s08_result5(pdf):
    fig, ax = slide()
    header(ax, "RESULT 5", "成本上划不划算",
           "不是拍脑袋，而是算“在什么成本比下更便宜”。")
    add_image(fig, os.path.join(FIG, "fig07_breakeven.png"),
              (0.025, 0.095, 0.560, 0.635))
    rows = [
        ("43%", "中层成本低于头目的 43%\n→ 2 关键 + 4 非关键最便宜", GREEN),
        ("70%", "低于 70%\n→ 3 关键 + 2 非关键比 4 关键便宜", BLUE),
        ("≈0", "纯非关键：只有几乎零成本时\n才划算", GRAY),
    ]
    yy = 0.620
    for num, desc, color in rows:
        txt(ax, 0.625, yy, num, 21, color, "bold", va="top",
            family=["DejaVu Sans", "SimHei"])
        txt(ax, 0.715, yy + 0.010, desc, 9.3, "#5B6472", va="top")
        yy -= 0.160
    txt(ax, 0.625, 0.145,
        "中层抓捕越便宜，\n越值得用“擒王 + 断桥”。",
        11, NAVY, va="top", linespacing=1.45)
    icon_scale(ax, 0.905, 0.155, 0.028, NAVY)
    footer(ax, 8)
    pdf.savefig(fig)
    plt.close(fig)


def s09_summary(pdf):
    fig, ax = slide()
    header(ax, "SUMMARY", "总结：四句话", "把结论带走。")
    items = [
        ("只抓非关键：不行", "50% 要 38 人，20% 要 71 人。", RED),
        ("替代 1–2 个头目：可行", "3 关键 + 2 非关键 42.7%；4 关键 + N8 37.3%。", GREEN),
        ("抓谁：跨社区桥", "N8、N13、N14、N37、N41、N82、N89。", BLUE),
        ("何时：越到后期越可行", "P10 3 人；P11 1 人。", ORANGE),
    ]
    pos = [(0.045, 0.485), (0.505, 0.485), (0.045, 0.255), (0.505, 0.255)]
    for (title, desc, color), (x, y) in zip(items, pos):
        card(ax, x, y, 0.450, 0.195)
        ax.add_patch(Rectangle((x + 0.02, y + 0.025), 0.010, 0.145, fc=color, ec="none", zorder=3))
        txt(ax, x + 0.045, y + 0.150, title, 13.5, NAVY, "bold", va="top")
        txt(ax, x + 0.045, y + 0.095, desc, 9.8, "#5B6472", va="top")

    ax.add_patch(FancyBboxPatch((0.045, 0.120), 0.910, 0.080,
                                boxstyle="round,pad=0,rounding_size=0.010",
                                fc="#EAF2F8", ec="none", zorder=3))
    txt(ax, 0.500, 0.160,
        "擒贼先擒王仍然最省人；但“擒王 + 断桥”能用更少的头目、更低的成本，达到接近的效果。",
        12.2, NAVY, "bold", ha="center", va="center")
    txt(ax, 0.045, 0.085,
        "结构指标 + 成本代理 + 小样本：结论用于方法验证，不用于现实侦查或去匿名化。",
        8.8, "#8A94A6", va="center")
    footer(ax, 9)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    with PdfPages(OUT) as pdf:
        pdf.infodict()["Title"] = "抓捕不那么关键的节点，能否瓦解犯罪网络？（结论版）"
        pdf.infodict()["Subject"] = "CAVIAR 非关键节点瓦解探究"
        pdf.infodict()["Creator"] = "Matplotlib PdfPages"
        s01_cover(pdf)
        s02_conclusion(pdf)
        s03_method(pdf)
        s04_result1(pdf)
        s05_result2(pdf)
        s06_result3(pdf)
        s07_result4(pdf)
        s08_result5(pdf)
        s09_summary(pdf)
    print("saved", OUT)


if __name__ == "__main__":
    main()
