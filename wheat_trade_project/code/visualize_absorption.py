"""Dynamic visualizations for the wheat-trade absorption story.

Outputs (results/visuals/):
  absorption_3frames.gif      2022 shock: pre-shock -> loss -> absorption
  absorption_3panel.png       static three-panel version
  network_evolution.gif       2021 -> 2022 -> 2023 trade network
  absorption_race.gif         top importers: loss -> absorbed/residual
  absorber_bars.gif           top exporters: absorption contribution grows in
  absorber_bars.png           static final frame
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

PROJECT = Path(__file__).resolve().parent.parent
RES = PROJECT / "results"
ABS = RES / "absorption"
OUT = RES / "visuals"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#111111"
GRAY = "#8A8A8A"
LIGHT = "#D9D9D9"
RED = "#B23A2E"
BLUE = "#1F4E79"
GREEN = "#2E6B4F"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei"],
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.9,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def load_names():
    d = pd.read_csv(PROJECT / "data" / "processed" / "trade_edges_importer.csv")
    return {**dict(zip(d.exporter_code, d.exporter)), **dict(zip(d.importer_code, d.importer))}


def load_year(year):
    d = pd.read_csv(PROJECT / "data" / "processed" / "trade_edges_importer.csv")
    d = d[d.year.eq(year)]
    return (
        d.pivot_table(index="exporter_code", columns="importer_code",
                      values="trade_tonnes", aggfunc="sum", fill_value=0.0),
        d,
    )


NAMES = load_names()


def short(name: str, n: int = 14) -> str:
    return name if len(name) <= n else name[: n - 1] + "…"


def bip_layout(importers, exporters, m):
    """Fixed bipartite layout: exporters left, importers right."""
    imp_order = list(importers)
    exp_order = list(exporters)
    y_imp = np.linspace(0.95, 0.05, len(imp_order)) if len(imp_order) > 1 else [0.5]
    y_exp = np.linspace(0.95, 0.05, len(exp_order)) if len(exp_order) > 1 else [0.5]
    pos = {}
    for i, y in zip(imp_order, y_imp):
        pos[("i", i)] = (1.0, y)
    for e, y in zip(exp_order, y_exp):
        pos[("e", e)] = (0.0, y)
    return pos


def draw_bip(ax, m, pos, frame, loss, absorbed, residual, imp_set, exp_set, title):
    ax.clear()
    ax.set_xlim(-0.18, 1.18)
    ax.set_ylim(-0.03, 1.03)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=10)

    # pre-shock edges (light)
    for (e, i), w in m.stack().items():
        if e in exp_set and i in imp_set and w > 0:
            x1, y1 = pos[("e", e)]
            x2, y2 = pos[("i", i)]
            ax.plot([x1, x2], [y1, y2], color=LIGHT, lw=0.45, zorder=1)

    ru = [c for c in (185, 230) if c in exp_set]
    if frame >= 1:
        # RU-UA edges red / dashed after shock
        for e in ru:
            if e not in m.index:
                continue
            for i in imp_set:
                if i in m.columns and m.loc[e, i] > 0:
                    x1, y1 = pos[("e", e)]
                    x2, y2 = pos[("i", i)]
                    ax.plot([x1, x2], [y1, y2], color=RED,
                            lw=1.8 if frame == 0 else 1.1,
                            ls="-" if frame == 0 else (0, (3, 2)), zorder=3)
    if frame >= 2:
        # absorption flows green
        edges = pd.read_csv(ABS / "edges_2021_2022_rigid.csv")
        edges = edges[edges.flow_tonnes > 0]
        for _, r in edges.iterrows():
            e, i = int(r.exporter_code), int(r.importer_code)
            if e in exp_set and i in imp_set:
                x1, y1 = pos[("e", e)]
                x2, y2 = pos[("i", i)]
                ax.plot([x1, x2], [y1, y2], color=GREEN,
                        lw=0.5 + 2.2 * r.flow_tonnes / max(edges.flow_tonnes.max(), 1),
                        alpha=0.65, zorder=4)

    # nodes
    for e in exp_set:
        x, y = pos[("e", e)]
        ax.scatter([x], [y], s=60, facecolor="white", edgecolor=INK, linewidth=1.0, zorder=5)
        ax.text(x - 0.02, y, short(NAMES.get(e, str(e)), 18), ha="right", va="center", fontsize=8)
    for i in imp_set:
        x, y = pos[("i", i)]
        resid = residual.get(i, 0.0)
        edge = RED if resid > 1 else INK
        lw = 2.2 if resid > 1 else 1.0
        ax.scatter([x], [y], s=70, facecolor="white", edgecolor=edge, linewidth=lw, zorder=5)
        ax.text(x + 0.02, y, short(NAMES.get(i, str(i)), 18), ha="left", va="center", fontsize=8)
        if frame >= 1 and loss.get(i, 0) > 0:
            ax.text(x + 0.20, y, f"损失 {loss[i]/1e3:,.0f} kt",
                    ha="left", va="center", fontsize=7.5, color=RED)
        if frame >= 2 and resid > 1:
            ax.text(x + 0.20, y - 0.025, f"残余 {resid/1e3:,.0f} kt",
                    ha="left", va="center", fontsize=7.5, color=RED)

    # legend
    handles = [
        Line2D([0], [0], color=LIGHT, lw=1.0, label="冲击前贸易边"),
        Line2D([0], [0], color=RED, lw=1.2, label="俄乌 → 进口方"),
        Line2D([0], [0], color=GREEN, lw=1.6, label="其他出口国增长吸收"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=RED, markeredgewidth=2.0, markersize=8, label="未完全吸收"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.08),
              ncol=4, frameon=False, fontsize=7.5, handlelength=1.8)


def absorption_animation():
    b = pd.read_csv(ABS / "absorption_2022_main.csv")
    b = b[b.loss_tonnes > 0].sort_values("loss_tonnes", ascending=False)
    top_imp = list(b.head(12).importer_code)
    # always include residual importers
    residual = dict(zip(b.importer_code, b.residual_tonnes))
    for i, r in residual.items():
        if r > 1 and i not in top_imp:
            top_imp.append(i)
    edges = pd.read_csv(ABS / "edges_2021_2022_rigid.csv")
    top_exp = list(edges.groupby("exporter_code").flow_tonnes.sum().sort_values(ascending=False).head(10).index)
    for c in (185, 230):
        if c not in top_exp:
            top_exp.append(c)
    imp_set = set(top_imp)
    exp_set = set(top_exp)
    m21, _ = load_year(2021)
    pos = bip_layout(top_imp, top_exp, m21)
    loss = dict(zip(b.importer_code, b.loss_tonnes))
    absorbed = dict(zip(b.importer_code, b.absorbed_tonnes))
    residual = dict(zip(b.importer_code, b.residual_tonnes))

    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.10, top=0.90)
    titles = [
        "2021：俄乌是这些进口方的主要小麦来源",
        "2022：俄乌进口减少 11.67 Mt；红边变虚线",
        "网络吸收 11.51 Mt（98.63%）；墨西哥、尼加拉瓜残余",
    ]
    frames = []
    for k in range(3):
        draw_bip(ax, m21, pos, k, loss, absorbed, residual, imp_set, exp_set, titles[k])
        fig.canvas.draw()
        frames.append(np.array(fig.canvas.buffer_rgba()))
        fig.savefig(OUT / f"absorption_frame_{k+1}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # reassemble from PNGs to keep a clean GIF
    from PIL import Image
    imgs = [Image.open(OUT / f"absorption_frame_{k+1}.png").convert("P", palette=Image.ADAPTIVE) for k in range(3)]
    imgs[0].save(OUT / "absorption_3frames.gif", save_all=True, append_images=imgs[1:],
                 duration=[2200, 2200, 3200], loop=0)


def absorption_3panel():
    from PIL import Image
    imgs = [Image.open(OUT / f"absorption_frame_{k+1}.png") for k in range(3)]
    w = max(im.width for im in imgs)
    h = sum(im.height for im in imgs)
    canvas = Image.new("RGB", (w, h), "white")
    y = 0
    for im in imgs:
        canvas.paste(im, (0, y))
        y += im.height
    canvas.save(OUT / "absorption_3panel.png")


def network_evolution():
    mats = {y: load_year(y)[0] for y in (2021, 2022, 2023)}
    m23 = mats[2023]
    top_i = list(m23.sum(axis=0).sort_values(ascending=False).head(14).index)
    top_e = list(m23.sum(axis=1).sort_values(ascending=False).head(14).index)
    for c in (185, 230):
        if c not in top_e:
            top_e.append(c)
    pos = bip_layout(top_i, top_e, m23)
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.08, top=0.90)
    frames = []
    for year in (2021, 2022, 2023):
        m = mats[year]
        ax.clear()
        ax.set_xlim(-0.18, 1.18); ax.set_ylim(-0.03, 1.03); ax.axis("off")
        ax.set_title(f"{year} 年小麦贸易网络（前 14 进口方 / 前 14 出口国；边宽=吨数）",
                     loc="left", fontsize=13, weight="bold", pad=10)
        for e in top_e:
            for i in top_i:
                if e in m.index and i in m.columns and m.loc[e, i] > 0:
                    x1, y1 = pos[("e", e)]; x2, y2 = pos[("i", i)]
                    w = m.loc[e, i]
                    color = RED if e in (185, 230) else GRAY
                    ax.plot([x1, x2], [y1, y2], color=color, lw=0.25 + 3.0 * w / max(m.values.max(), 1),
                            alpha=0.35 if color == GRAY else 0.75, zorder=1)
        for e in top_e:
            x, y = pos[("e", e)]
            ax.scatter([x], [y], s=55, facecolor="white", edgecolor=INK, linewidth=1.0, zorder=3)
            ax.text(x - 0.02, y, short(NAMES.get(e, str(e)), 18), ha="right", va="center", fontsize=8)
        for i in top_i:
            x, y = pos[("i", i)]
            ax.scatter([x], [y], s=60, facecolor="white", edgecolor=INK, linewidth=1.0, zorder=3)
            ax.text(x + 0.02, y, short(NAMES.get(i, str(i)), 18), ha="left", va="center", fontsize=8)
        ax.text(0.0, -0.02, "出口国", fontsize=9, color=GRAY)
        ax.text(1.0, -0.02, "进口方", fontsize=9, color=GRAY, ha="right")
        fig.canvas.draw()
        frames.append(np.array(fig.canvas.buffer_rgba()))
        fig.savefig(OUT / f"network_{year}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    from PIL import Image
    imgs = [Image.open(OUT / f"network_{y}.png").convert("P", palette=Image.ADAPTIVE) for y in (2021, 2022, 2023)]
    imgs[0].save(OUT / "network_evolution.gif", save_all=True, append_images=imgs[1:],
                 duration=[2600, 2600, 3200], loop=0)


def absorption_race():
    b = pd.read_csv(ABS / "absorption_2022_main.csv")
    b = b[b.loss_tonnes > 0].sort_values("loss_tonnes", ascending=False).head(14).iloc[::-1]
    labels = [short(NAMES.get(i, str(i)), 18) for i in b.importer_code]
    loss = b.loss_tonnes.to_numpy() / 1e3
    absorbed = b.absorbed_tonnes.to_numpy() / 1e3
    residual = b.residual_tonnes.to_numpy() / 1e3

    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    fig.subplots_adjust(left=0.26, right=0.97, bottom=0.10, top=0.88)
    n_frames = 30
    frames = []
    for t in range(n_frames):
        alpha = t / (n_frames - 1)
        ax.clear()
        ax.set_xlim(0, max(loss.max(), 1) * 1.08)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("千吨", fontsize=9)
        ax.set_title("2021→2022 俄乌进口损失：被吸收 vs 残余",
                     loc="left", fontsize=13, weight="bold", pad=10)
        ax.barh(range(len(labels)), absorbed * alpha, color=GREEN, alpha=0.85,
                edgecolor=INK, linewidth=0.6, height=0.62, label="被网络吸收")
        ax.barh(range(len(labels)), residual * alpha, left=absorbed * alpha,
                color=RED, alpha=0.85, edgecolor=INK, linewidth=0.6, height=0.62, label="残余")
        ax.grid(axis="x", color=LIGHT, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", frameon=False, fontsize=8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.canvas.draw()
        frames.append(np.array(fig.canvas.buffer_rgba()))
    plt.close(fig)
    from PIL import Image
    imgs = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE) for f in frames]
    imgs[0].save(OUT / "absorption_race.gif", save_all=True, append_images=imgs[1:],
                 duration=90, loop=0)


def absorber_bars():
    edges = pd.read_csv(ABS / "edges_2021_2022_rigid.csv")
    g = edges.groupby("exporter_code", as_index=False).flow_tonnes.sum().sort_values("flow_tonnes", ascending=False).head(12)
    g["name"] = g.exporter_code.map(NAMES)
    g = g.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    fig.subplots_adjust(left=0.28, right=0.97, bottom=0.12, top=0.88)
    ax.barh(range(len(g)), g.flow_tonnes / 1e3, color=GREEN, alpha=0.85,
            edgecolor=INK, linewidth=0.7, height=0.62)
    ax.set_yticks(range(len(g))); ax.set_yticklabels([short(x, 20) for x in g.name], fontsize=8.5)
    ax.set_xlabel("吸收量（千吨）", fontsize=9)
    ax.set_title("2022 年实际吸收贡献最大的出口国", loc="left", fontsize=13, weight="bold", pad=10)
    ax.grid(axis="x", color=LIGHT, linewidth=0.6); ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for y, v in enumerate(g.flow_tonnes / 1e3):
        ax.text(v + 20, y, f"{v:,.0f}", va="center", fontsize=8)
    fig.savefig(OUT / "absorber_bars.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    absorption_animation()
    absorption_3panel()
    network_evolution()
    absorption_race()
    absorber_bars()
    print("visuals written to", OUT)
