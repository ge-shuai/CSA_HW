"""Step 5: render the pre-experiment figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, PercentFormatter
from scipy import stats

from common import ROOT, matrix_for, load_edges

TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
EDGES = load_edges()

INK = "#172B3B"
MUTED = "#536775"
BLUE = "#28698D"
RED = "#B64938"
ORANGE = "#C56A3D"
TEAL = "#3C7A6B"
GOLD = "#A8842C"
GRID = "#DDE4E9"
LIGHT = "#EEF3F6"


def configure_style() -> None:
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC")
    font = next((name for name in candidates if name in fonts), None)
    if font is None:
        raise RuntimeError("No Chinese font found.")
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


def shade_coverage(ax) -> None:
    ax.axvspan(2013.5, 2014.5, color=LIGHT, zorder=0)
    ax.axvspan(2023.5, 2024.5, color=LIGHT, zorder=0)


def finish(fig, name: str, caption: str) -> None:
    fig.text(0.07, 0.025, caption, color=MUTED, fontsize=9)
    fig.savefig(FIGURES / name, dpi=210, facecolor="white")
    plt.close(fig)


def fig_scale() -> None:
    df = pd.read_csv(TABLES / "annual_structure.csv").query("threshold_tonnes == 0")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9))
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.17, top=0.77, wspace=0.28)
    fig.text(0.07, 0.93, "网络规模：2014 年覆盖跃升，2024 年再次收缩", fontsize=20, weight="bold")
    fig.text(0.07, 0.875, "进口方申报口径，全部正向小麦贸易边", color=MUTED)
    for ax in (ax1, ax2):
        shade_coverage(ax)
        ax.grid(color=GRID, alpha=0.7)
        ax.set_axisbelow(True)
    ax1.plot(df["year"], df["n_edges"], color=BLUE, linewidth=2.2, label="有向边数")
    ax1.set_ylabel("有向边数", color=BLUE)
    ax1.tick_params(axis="y", colors=BLUE)
    ax1b = ax1.twinx()
    ax1b.plot(df["year"], df["n_nodes"], color=ORANGE, linewidth=1.8, linestyle="--", label="节点数")
    ax1b.set_ylabel("节点数", color=ORANGE)
    ax1b.tick_params(axis="y", colors=ORANGE)
    ax1b.spines["top"].set_visible(False)
    ax1.set_title("连边与节点", loc="left", weight="bold", pad=10)
    ax1.text(2014.1, df["n_edges"].min() * 1.01, "2014\n覆盖跃升", color=MUTED, fontsize=9, va="bottom")
    ax1.text(2023.1, df["n_edges"].min() * 1.01, "2024\n口径收缩", color=MUTED, fontsize=9, va="bottom", ha="right")
    ax2.plot(df["year"], df["total_tonnes"] / 1e6, color=TEAL, linewidth=2.2)
    ax2.set_title("记录贸易量", loc="left", weight="bold", pad=10)
    ax2.set_ylabel("百万吨")
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax2.text(2014.1, df["total_tonnes"].min() / 1e6 * 1.01, "2014\n覆盖跃升", color=MUTED, fontsize=9, va="bottom")
    ax2.text(2023.1, df["total_tonnes"].min() / 1e6 * 1.01, "2024\n口径收缩", color=MUTED, fontsize=9, va="bottom", ha="right")
    finish(fig, "01_network_scale.png", "来源 FAOSTAT 双边小麦贸易量，进口方申报。阴影为 2014 与 2024 两个口径变化年份。")


def fig_exporters() -> None:
    wide = EDGES.pivot_table(index="year", columns="exporter", values="trade_tonnes", aggfunc="sum").fillna(0)
    focus = [
        ("Russian Federation", "俄罗斯", RED),
        ("Ukraine", "乌克兰", ORANGE),
        ("United States of America", "美国", BLUE),
        ("Canada", "加拿大", "#6E8FA5"),
        ("Australia", "澳大利亚", TEAL),
        ("France", "法国", GOLD),
        ("Argentina", "阿根廷", "#7B6C9E"),
    ]
    fig, ax = plt.subplots(figsize=(12.0, 5.6))
    fig.subplots_adjust(left=0.075, right=0.97, bottom=0.23, top=0.77)
    fig.text(0.07, 0.93, "主要出口国的小麦出口量：冲击来源在不同年份切换", fontsize=20, weight="bold")
    fig.text(0.07, 0.875, "进口方申报口径；单位百万吨", color=MUTED)
    ax.grid(color=GRID, alpha=0.7)
    ax.set_axisbelow(True)
    for col, label, color in focus:
        if col not in wide:
            continue
        series = wide[col] / 1e6
        ax.plot(series.index, series.values, color=color, linewidth=2.0, label=label)
    events = [(2010.6, "俄禁令"), (2012.0, "美干旱"), (2014.0, "乌克兰危机"),
              (2018.0, "澳美干旱"), (2021.0, "俄出口税"), (2022.0, "俄乌战争"), (2023.0, "黑海协议中止")]
    for x, label in events:
        ax.axvline(x, color=MUTED, linewidth=0.8, linestyle=":", alpha=0.7)
        ax.text(x, ax.get_ylim()[1] * 0.98, label, rotation=90, fontsize=8.5,
                color=MUTED, va="top", ha="right")
    ax.set_xlim(2009.7, 2024.6)
    ax.set_ylim(0, 39)
    ax.set_ylabel("百万吨")
    ax.legend(ncols=4, loc="upper left", bbox_to_anchor=(0, -0.12), frameon=False)
    finish(fig, "02_exporter_volumes.png", "来源 FAOSTAT 双边小麦贸易量，进口方申报。事件线为近似年份，仅作时间参照。")


def fig_shock_timeline() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "shock_candidates.csv")
    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    fig.subplots_adjust(left=0.075, right=0.94, bottom=0.30, top=0.77)
    fig.text(0.07, 0.93, "年度冲击扫描：量、边和进口损失并不同步", fontsize=20, weight="bold")
    fig.text(0.07, 0.875, "每个点对应一次年度转换；进口损失份额高不等于总贸易下降", color=MUTED)
    ax.grid(color=GRID, alpha=0.7)
    ax.set_axisbelow(True)
    x = df["year_to"]
    ax.bar(x, df["import_loss_share"] * 100, width=0.55, color="#D9E5EC", label="进口方损失份额")
    ax.plot(x, df["dropped_edge_volume_share"] * 100, color=RED, marker="o", linewidth=1.8,
            label="消失边承载的贸易份额")
    ax.plot(x, df["export_decline_share"] * 100, color=BLUE, marker="s", linewidth=1.5,
            label="出口下降份额")
    ax.set_ylabel("占上年贸易量（%）")
    ax.set_ylim(0, max(df["import_loss_share"].max(), df["export_decline_share"].max()) * 110)
    ax.legend(ncols=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.01))
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{a}→{b}" for a, b in zip(df["year_from"], df["year_to"])],
        rotation=45, ha="right", fontsize=9,
    )
    finish(fig, "03_shock_timeline.png", "来源 FAOSTAT 进口方申报。进口方损失份额为各国进口降幅中正部之和除以上年总贸易量。")


def fig_stress() -> None:
    df = pd.read_csv(TABLES / "stress_series.csv")
    df = df.query("threshold_tonnes == 0 and surge == 1.10")
    fig, ax = plt.subplots(figsize=(11.2, 5.3))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.15, top=0.80)
    fig.text(0.075, 0.93, "同一类冲击的损失率：对俄乌上升，对一般冲击没有改善", fontsize=20, weight="bold")
    fig.text(0.075, 0.865, "沿既有贸易边重分配，替代出口方可增产 10%；损失率为未补足部分占被移除供应的比例", color=MUTED)
    ax.grid(color=GRID, alpha=0.7)
    ax.set_axisbelow(True)
    styles = {"ru_ua": ("俄乌合计", RED, "-"), "top20pct": ("前 20% 出口方", BLUE, "-"),
              "largest": ("最大出口方", TEAL, "--")}
    for key, (label, color, ls) in styles.items():
        sub = df.loc[df["stress"].eq(key)].sort_values("year")
        ax.plot(sub["year"], sub["rigid_flow_damage_rate"] * 100, color=color, linewidth=2.2,
                linestyle=ls, marker="o", markersize=4, label=label)
        res = stats.linregress(sub["year"], sub["rigid_flow_damage_rate"])
        ax.plot(sub["year"], (res.intercept + res.slope * sub["year"]) * 100, color=color,
                linewidth=1.0, linestyle=":", alpha=0.8)
    ax.set_ylabel("损失率（%）")
    ax.set_ylim(0, 90)
    ax.legend(ncols=3, frameon=False, loc="upper left")
    ax.axvspan(2013.5, 2014.5, color=LIGHT, zorder=0)
    ax.text(2014.1, 5, "2014 覆盖跃升", color=MUTED, fontsize=9, rotation=90, va="bottom")
    finish(fig, "04_stress_damage.png", "来源 FAOSTAT 进口方申报。虚线为 2011–2023 年线性趋势；俄乌损失率斜率为 +4.6 个百分点/年（p<0.001）。")


def fig_structure() -> None:
    df = pd.read_csv(TABLES / "annual_structure.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.4))
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.18, top=0.71, wspace=0.28)
    fig.text(0.07, 0.94, "表面上的分散化来自小额边；有意义的结构反而更集中", fontsize=20, weight="bold")
    fig.text(0.07, 0.895, "全部边 vs 只保留每年 ≥1,000 吨或 ≥10,000 吨的边", color=MUTED)
    colors = {0: (BLUE, "全部边", "-"), 1000: (ORANGE, "≥1,000 吨", "-"), 10000: (TEAL, "≥10,000 吨", "--")}
    for ax in (ax1, ax2):
        shade_coverage(ax)
        ax.grid(color=GRID, alpha=0.7)
        ax.set_axisbelow(True)
    for threshold, (color, label, ls) in colors.items():
        sub = df.loc[df["threshold_tonnes"].eq(threshold)].sort_values("year")
        ax1.plot(sub["year"], sub["weighted_hhi"], color=color, linewidth=2.0, linestyle=ls, label=label)
        ax2.plot(sub["year"], sub["weighted_supplier_count"], color=color, linewidth=2.0, linestyle=ls, label=label)
    ax1.set_title("进口方加权 HHI（越高越集中）", loc="left", weight="bold", pad=8)
    ax2.set_title("进口方加权供应商数", loc="left", weight="bold", pad=8)
    ax1.set_ylabel("HHI")
    ax2.set_ylabel("个数")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.858),
               ncols=3, frameon=False, fontsize=9.5)
    finish(fig, "05_structure.png", "来源 FAOSTAT 进口方申报。2014 年后，≥1,000 吨边的供应商数下降、HHI 上升。")


def fig_event_absorption() -> None:
    df = pd.read_csv(TABLES / "event_damage.csv")
    df = df.sort_values("year_to").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11.6, 5.5))
    fig.subplots_adjust(left=0.075, right=0.93, bottom=0.22, top=0.77)
    fig.text(0.07, 0.93, "已实现损失的吸收率长期很高，2022 年仍达 98.6%", fontsize=20, weight="bold")
    fig.text(0.07, 0.875, "用其他出口国的真实出口增长，沿冲击前贸易边补足来源国损失", color=MUTED)
    labels = [f"{r.year_from}→{r.year_to}" for r in df.itertuples()]
    colors = [RED if r.comparable_trend else "#B9C6CE" for r in df.itertuples()]
    bars = ax.bar(np.arange(len(df)), df["gross_loss_tonnes"] / 1e6, color=colors, width=0.62)
    ax.bar_label(bars, labels=[f"{v/1e6:.1f} Mt" for v in df["gross_loss_tonnes"]], padding=3, fontsize=8.5)
    ax.set_ylabel("来源国损失（百万吨）")
    ax.set_xticks(np.arange(len(df)), labels, rotation=45, ha="right")
    ax2 = ax.twinx()
    ax2.plot(np.arange(len(df)), df["absorption_rate"] * 100, color=INK, marker="o", linewidth=1.8)
    ax2.set_ylabel("吸收率（%）")
    ax2.set_ylim(0, 105)
    ax2.spines["top"].set_visible(False)
    ax.grid(axis="y", color=GRID, alpha=0.7)
    ax.set_axisbelow(True)
    finish(fig, "06_event_absorption.png",
           "来源 FAOSTAT 进口方申报。吸收率 = 沿既有边补足的损失 / 来源国总损失。灰色柱为不可比事件（缺少冲击前一年或 2024 口径变化）。")


def fig_mechanism() -> None:
    dest = pd.read_csv(TABLES / "ru_ua_destinations.csv")
    groups = pd.read_csv(TABLES / "importer_response_groups.csv").query("transition == '2021_2023'")
    growth = pd.read_csv(TABLES / "event_growth_concentration.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), gridspec_kw={"width_ratios": [1.05, 1]})
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.18, top=0.76, wspace=0.32)
    fig.text(0.07, 0.93, "俄乌出口更集中于少数进口方，暴露国也没有分散", fontsize=20, weight="bold")
    fig.text(0.07, 0.875, "左：俄乌出口的目的地集中度；右：2021→2023 年不同暴露组的 HHI 变化", color=MUTED)
    ax1.plot(dest["year"], dest["destination_hhi"], color=RED, linewidth=2.0, marker="o", markersize=4, label="目的地 HHI")
    ax1.plot(dest["year"], dest["top5_share"], color=BLUE, linewidth=1.8, linestyle="--", label="前五目的地份额")
    ax1.set_ylabel("HHI / 份额")
    ax1.set_ylim(0, 0.8)
    ax1.grid(color=GRID, alpha=0.7)
    ax1.legend(frameon=False, loc="upper left")
    ax1.set_title("俄乌出口目的地", loc="left", weight="bold", pad=8)
    ax1.axvspan(2021.5, 2022.5, color=LIGHT, zorder=0)

    order = ["exposed_ge5pct", "middle_1to5pct", "low_lt1pct"]
    names = {"exposed_ge5pct": "暴露 ≥5%", "middle_1to5pct": "1–5%", "low_lt1pct": "低暴露 <1%"}
    grouped = groups.set_index("group").reindex(order)
    vals = grouped["mean_hhi_change"] * 100
    colors = [RED, GOLD, BLUE]
    ax2.barh(np.arange(len(order)), vals.values, color=colors, height=0.55)
    for i, value in enumerate(vals.values):
        ax2.text(value + (0.25 if value >= 0 else -0.25), i, f"{value:+.1f} pp",
                 va="center", ha="left" if value >= 0 else "right", fontsize=10)
    ax2.axvline(0, color=MUTED, linewidth=1)
    ax2.set_yticks(
        np.arange(len(order)),
        [f"{names[o]}（n={int(grouped.loc[o, 'n_importers'])}）" for o in order],
    )
    ax2.invert_yaxis()
    ax2.set_xlim(-11.5, 6)
    ax2.set_xlabel("HHI 变化（百分点）")
    ax2.grid(axis="x", color=GRID, alpha=0.7)
    ax2.set_axisbelow(True)
    ax2.set_title("2021→2023 进口集中度变化", loc="left", weight="bold", pad=8)
    finish(fig, "07_mechanism.png", "来源 FAOSTAT 进口方申报。左图 HHI 越高表示俄乌出口越集中于少数目的地；右图按 2021 年俄乌份额分组。")


def fig_network_2022() -> None:
    m = matrix_for(EDGES, 2022)
    top_exp = m.sum(axis=1).nlargest(9).index
    top_imp = m.sum(axis=0).nlargest(20).index
    sub = m.loc[top_exp, top_imp]
    names = EDGES.drop_duplicates("exporter_code").set_index("exporter_code")["exporter"]
    imp_names = EDGES.drop_duplicates("importer_code").set_index("importer_code")["importer"]
    cn = {"Russian Federation": "俄罗斯", "Ukraine": "乌克兰", "United States of America": "美国",
          "Canada": "加拿大", "France": "法国", "Australia": "澳大利亚", "Argentina": "阿根廷",
          "Germany": "德国", "Kazakhstan": "哈萨克斯坦", "Türkiye": "土耳其", "Egypt": "埃及",
          "Indonesia": "印度尼西亚", "China, mainland": "中国大陆", "Japan": "日本", "Brazil": "巴西",
          "Mexico": "墨西哥", "Spain": "西班牙", "Italy": "意大利", "Morocco": "摩洛哥",
          "Republic of Korea": "韩国", "Philippines": "菲律宾", "Viet Nam": "越南",
          "Pakistan": "巴基斯坦", "Bangladesh": "孟加拉国", "Iran (Islamic Republic of)": "伊朗",
          "Saudi Arabia": "沙特阿拉伯", "Algeria": "阿尔及利亚", "Nigeria": "尼日利亚",
          "South Africa": "南非", "Thailand": "泰国", "Netherlands": "荷兰",
          "Netherlands (Kingdom of the)": "荷兰", "Belgium": "比利时", "Uzbekistan": "乌兹别克斯坦",
          "Poland": "波兰", "Romania": "罗马尼亚", "Bulgaria": "保加利亚", "United Kingdom of Great Britain and Northern Ireland": "英国"}
    fig, ax = plt.subplots(figsize=(9.0, 6.8))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.90)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.15, 1.0, "出口方", ha="center", va="bottom", weight="bold", color=BLUE)
    ax.text(0.85, 1.0, "进口方", ha="center", va="bottom", weight="bold", color=BLUE)
    fig.text(0.02, 0.955, "2022 年小麦贸易网络（前 9 个出口方 × 前 20 个进口方）", fontsize=15, weight="bold")
    y_exp = dict(zip(top_exp, np.linspace(0.90, 0.08, len(top_exp))))
    y_imp = dict(zip(top_imp, np.linspace(0.94, 0.04, len(top_imp))))
    all_w = sub.to_numpy().max()
    for i, e in enumerate(top_exp):
        for j, imp in enumerate(top_imp):
            w = sub.loc[e, imp]
            if w <= 0:
                continue
            color = RED if e in (185, 230) else "#8FA7B7"
            ax.plot([0.24, 0.76], [y_exp[e], y_imp[imp]], color=color,
                    alpha=0.35 if e not in (185, 230) else 0.55,
                    linewidth=0.4 + 4.0 * (w / all_w) ** 0.6, solid_capstyle="round")
    for e in top_exp:
        ax.scatter([0.235], [y_exp[e]], s=45, color=RED if e in (185, 230) else BLUE, zorder=5)
        ax.text(0.225, y_exp[e], cn.get(names[e], names[e]), ha="right", va="center", fontsize=9.5)
    for imp in top_imp:
        ax.scatter([0.765], [y_imp[imp]], s=35, color="#6E8494", zorder=5)
        ax.text(0.775, y_imp[imp], cn.get(imp_names[imp], imp_names[imp]), ha="left", va="center", fontsize=8.8)
    ax.text(0.24, 0.02, "红色边：俄罗斯与乌克兰出口；线宽：贸易量", color=MUTED, fontsize=9)
    finish(fig, "08_network_2022.png", "来源 FAOSTAT 双边小麦贸易量，进口方申报。图为 2022 年前 9 个出口方与前 20 个进口方之间的边。")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    configure_style()
    fig_scale()
    fig_exporters()
    fig_shock_timeline()
    fig_stress()
    fig_structure()
    fig_event_absorption()
    fig_mechanism()
    fig_network_2022()
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
