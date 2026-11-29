"""Render the course-report figures from the analysis tables."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path as Curve
from matplotlib.ticker import PercentFormatter

from analyze_trade import ANCHOR, PROJECT


INK = "#172B3B"
MUTED = "#536775"
BLUE = "#28698D"
RED = "#B64938"
GRID = "#DDE4E9"
TABLES = PROJECT / "results" / "tables"


def configure_style():
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    candidates = ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei", "WenQuanYi Zen Hei")
    font = next((name for name in candidates if name in fonts), None)
    if font is None:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC before rendering.")
    plt.rcParams.update(
        {
            "font.family": font,
            "font.size": 11,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GRID,
            "axes.unicode_minus": False,
        }
    )


def finish(figure, output, name, caption):
    figure.text(0.08, 0.032, caption, color=MUTED, fontsize=9)
    figure.savefig(output / name, dpi=200, facecolor="white")
    plt.close(figure)


def plot_changes(output):
    rows = pd.read_csv(TABLES / "importer_changes.csv").query("reporting == 'importer'")
    divergence = rows["diverged"]
    x = rows["hhi_change"]
    y = rows["russia_ukraine_share_change"] * 100
    fig, ax = plt.subplots(figsize=(9, 5.6))
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.16, top=0.78)
    fig.text(0.08, 0.93, "采购更分散，对俄乌共同减供的暴露仍可能上升", fontsize=20, weight="bold")
    fig.text(0.08, 0.855, f"2021–2023 年，{len(rows)} 个进口方中有 {int(divergence.sum())} 个出现这种背离", color=MUTED)
    x_min, x_max = x.min() - 0.05, x.max() + 0.05
    y_min, y_max = y.min() - 4, y.max() + 9
    ax.set(xlim=(x_min, x_max), ylim=(y_min, y_max))
    ax.fill_betweenx([0, y_max], x_min, 0, color="#FAECE8", zorder=0)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.grid(color=GRID, alpha=0.65, zorder=0)
    ax.scatter(x[~divergence], y[~divergence], c="#8A9EA9", s=33, alpha=0.8, zorder=3)
    ax.scatter(x[divergence], y[divergence], c=RED, s=44, edgecolors="white", linewidths=0.6, zorder=4)
    greece = rows.index[rows["importer"].eq("Greece")][0]
    ax.annotate(
        "希腊", (x[greece], y[greece]), xytext=(8, 15), textcoords="offset points",
        arrowprops={"arrowstyle": "-", "color": RED}, color=RED, fontsize=11,
    )
    ax.text(x_min + 0.02, y_max - 4, "集中度下降 · 俄乌份额上升", color=RED, fontsize=10)
    ax.set_xlabel("进口集中度变化（HHI）")
    ax.set_ylabel("俄乌合计进口份额变化（百分点）")
    finish(fig, output, "01_importer_changes.png", "来源 FAOSTAT 双边小麦贸易量，采用进口方申报。每个点代表一个进口方。")


def plot_greece(output):
    edges = pd.read_csv(PROJECT / "data" / "processed" / "trade_edges_importer.csv")
    greek_edges = edges.loc[edges["importer"].eq("Greece")]
    sources = greek_edges.pivot(index="year", columns="exporter", values="trade_tonnes").fillna(0)
    shares = sources.div(sources.sum(axis=1), axis=0)[["Bulgaria", "Russian Federation", "Ukraine"]]
    shares["Other"] = 1 - shares.sum(axis=1)
    metrics = pd.read_csv(TABLES / "importer_metrics.csv").query("reporting == 'importer' and importer == 'Greece'")
    fig, ax = plt.subplots(figsize=(8.7, 5.5))
    fig.subplots_adjust(left=0.12, right=0.955, bottom=0.19, top=0.76)
    fig.text(0.08, 0.93, "希腊的小麦采购结构怎么变了", fontsize=20, weight="bold")
    pair_shares = metrics["russia_ukraine_share"]
    fig.text(
        0.08, 0.855,
        f"对最大供应商的依赖下降，俄乌合计份额从 {pair_shares.iloc[0]:.0%} 升至 {pair_shares.iloc[-1]:.0%}",
        color=MUTED,
    )
    bottom = np.zeros(len(shares))
    colors = (BLUE, "#773B30", "#C65438", "#DCE7EE")
    for column, label, color in zip(shares, ("保加利亚", "俄罗斯", "乌克兰", "其他"), colors):
        values = shares[column].to_numpy()
        ax.bar(np.arange(len(shares)), values, bottom=bottom, label=label, width=0.52, color=color)
        for x, part in enumerate(values):
            if part >= 0.07:
                ax.text(
                    x, bottom[x] + part / 2, f"{part:.1%}", ha="center", va="center",
                    color=INK if column == "Other" else "white", fontsize=10,
                )
        bottom += values
    ax.set(ylim=(0, 1), ylabel="各来源占小麦进口的比例")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xticks(range(len(shares)), [f"{row.year}\nHHI {row.hhi:.3f}" for row in metrics.itertuples()])
    ax.legend(ncols=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.005), borderaxespad=0)
    finish(fig, output, "02_greece_suppliers.png", "来源 FAOSTAT 双边小麦贸易量，采用希腊申报。")


def plot_scenarios(output):
    scenarios = pd.read_csv(TABLES / "scenario_exposure.csv")
    selected = scenarios.query("reporting == 'importer' and year == 2023")
    countries = {"Egypt": "埃及", "Greece": "希腊", "Japan": "日本", "Indonesia": "印度尼西亚"}
    comparisons = pd.read_csv(TABLES / "scenario_comparisons.csv").query("reporting == 'importer'")

    fig, (example, overview) = plt.subplots(1, 2, figsize=(13.4, 5.9), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.19, top=0.72, wspace=0.45)
    fig.text(0.08, 0.93, "同样减供 1,000 万吨，受影响最重的进口方会变", fontsize=22, weight="bold")
    fig.text(0.08, 0.855, "2023 年情景示例，以及 2021–2023 年可比情景的名单重合程度", color=MUTED)

    example.set_title("四个进口方的直接进口减量", loc="left", weight="bold", pad=16)
    order = list(countries)
    indices = np.arange(len(order))
    for pair, label, color, offset in [(ANCHOR, "俄乌减供", RED, -0.17), ((10, 33), "澳加减供", BLUE, 0.17)]:
        group = selected.loc[selected["exporter_1"].eq(pair[0]) & selected["exporter_2"].eq(pair[1])]
        losses = group.set_index("importer").loc[order, "direct_import_loss_share"]
        bars = example.barh(indices + offset, losses, height=0.32, color=color, label=label)
        example.bar_label(bars, labels=[f"{value:.1%}" for value in losses], padding=4, fontsize=9)
    example.set(yticks=indices, yticklabels=countries.values(), xlim=(0, 0.21))
    example.set_xticks(np.arange(0, 0.21, 0.05))
    example.invert_yaxis()
    example.xaxis.set_major_formatter(PercentFormatter(1))
    example.legend(ncols=2, loc="upper left", bbox_to_anchor=(0, -0.14), frameon=False)
    example.grid(axis="x", color=GRID)
    example.set_axisbelow(True)

    overview.set_title("两情景的受影响前十名单重合数", loc="left", weight="bold", pad=16)
    anchor = comparisons["comparison"].eq("russia_ukraine")
    groups = [
        ("俄乌与其他组合", comparisons.loc[anchor]),
        ("其他组合\n均接近俄乌规模", comparisons.loc[~anchor & comparisons["both_in_anchor_band"]]),
        ("其他组合\n彼此规模相近", comparisons.loc[~anchor]),
    ]
    for y, (_, rows) in enumerate(groups):
        overlap = rows["shared_top_ten"]
        left = 0
        for part, color, text_color in [
            (overlap.eq(0).mean(), BLUE, "white"),
            (overlap.eq(1).mean(), "#7C9BAB", "white"),
            (overlap.ge(2).mean(), "#DCE7EE", INK),
        ]:
            overview.barh(y, part, left=left, height=0.52, color=color)
            if part >= 0.12:
                overview.text(left + part / 2, y, f"{part:.0%}", ha="center", va="center", color=text_color, fontsize=10)
            left += part
    overview.set(
        yticks=range(len(groups)),
        yticklabels=[f"{label}（{len(rows):,} 次）" for label, rows in groups],
        xlim=(0, 1),
    )
    overview.invert_yaxis()
    overview.xaxis.set_major_formatter(PercentFormatter(1))
    overview.legend(
        [plt.Rectangle((0, 0), 1, 1, color=color) for color in (BLUE, "#7C9BAB", "#DCE7EE")],
        ["0 个", "1 个", "至少 2 个"], ncols=3, loc="upper left", bbox_to_anchor=(0, -0.14), frameon=False,
    )
    finish(fig, output, "03_equal_shock.png", "来源 FAOSTAT 进口方申报。右图中间一组是最下一组的子集。所有结果为情景下的直接进口减量。")


def plot_largest_trade_edges(output):
    flows = pd.read_csv(TABLES / "largest_2023_trade_edges.csv")
    exporter_names = {
        "Russian Federation": "俄罗斯", "Ukraine": "乌克兰", "Kazakhstan": "哈萨克斯坦",
        "France": "法国", "United States of America": "美国", "Australia": "澳大利亚",
        "Canada": "加拿大",
    }
    importer_names = {
        "Egypt": "埃及", "Kazakhstan": "哈萨克斯坦", "Türkiye": "土耳其", "Spain": "西班牙",
        "Uzbekistan": "乌兹别克斯坦", "Morocco": "摩洛哥", "Mexico": "墨西哥",
        "Republic of Korea": "韩国", "Philippines": "菲律宾", "Viet Nam": "越南",
        "China, mainland": "中国大陆", "Indonesia": "印度尼西亚",
    }
    left = dict(zip(exporter_names, np.linspace(0.86, 0.145, len(exporter_names))))
    right = dict(zip(importer_names, np.linspace(0.87, 0.13, len(importer_names))))
    colors = {
        "Russian Federation": "#AC4536", "Ukraine": "#AC4536",
        "Australia": "#2F538F", "Canada": "#2F538F",
    }
    other = "#748897"
    figure = plt.figure(figsize=(8.7, 4.72), facecolor="white")
    ax = figure.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for row in flows.sort_values("trade_tonnes").itertuples(index=False):
        start, end = left[row.exporter], right[row.importer]
        path = Curve(
            [(0.192, start), (0.45, start), (0.58, end), (0.835, end)],
            [Curve.MOVETO, Curve.CURVE4, Curve.CURVE4, Curve.CURVE4],
        )
        ax.add_patch(
            FancyArrowPatch(
                path=path, arrowstyle="-|>,head_length=3,head_width=1.6",
                linewidth=0.53 * row.trade_tonnes / 1_000_000,
                color=colors.get(row.exporter, other), alpha=0.64,
            )
        )
    for name, y in left.items():
        ax.add_patch(Rectangle((0.184, y - 0.021), 0.009, 0.042, color=colors.get(name, other), zorder=3))
        ax.text(0.163, y, exporter_names[name], va="center", ha="right", color="#192D3D", fontsize=12)
    for name, y in right.items():
        ax.add_patch(Rectangle((0.837, y - 0.017), 0.009, 0.034, color="#9CB0C0", zorder=3))
        ax.text(0.861, y, importer_names[name], va="center", ha="left", color="#192D3D", fontsize=11.5)
    ax.text(0.13, 0.96, "出口方", ha="center", va="center", color="#165E89", fontsize=14, weight="bold")
    ax.text(0.90, 0.96, "进口方", ha="center", va="center", color="#165E89", fontsize=14, weight="bold")
    figure.savefig(output / "04_trade_network_2023.png", dpi=240)
    plt.close(figure)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "results" / "figures")
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    configure_style()
    plot_changes(output)
    plot_greece(output)
    plot_scenarios(output)
    plot_largest_trade_edges(output)
