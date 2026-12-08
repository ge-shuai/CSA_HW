# -*- coding: utf-8 -*-
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import common as C

DATA = os.path.join(ROOT, "data", "caviar")
OUT = os.path.join(ROOT, "report", "figs")
os.makedirs(OUT, exist_ok=True)

KEY5 = [1, 3, 12, 76, 87]
BRIDGE = [37, 41, 89, 82, 81, 96, 103]
COL = {"red": "#E45756", "orange": "#F58518"}

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 240,
    "axes.grid": False,
    "font.size": 11, "axes.titlesize": 12,
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

cav = C.load_caviar(DATA)
G = cav["full"]
n = G.number_of_nodes()
pos = nx.spring_layout(G, seed=42, weight="weight", k=0.35)

panels = [
    ([], "原始网络"),
    ([1, 3, 12, 76], "移除 Top-4 关键人物"),
    ([37, 41, 89, 82, 81, 96, 103], "移除 7 个非关键桥节点"),
    ([1, 12, 13, 82, 87], "混合：3 关键 + 2 非关键"),
]
fig, axes = plt.subplots(2, 2, figsize=(11.2, 10.4))
cmap = plt.get_cmap("tab20")
for ax, (removed, title) in zip(axes.ravel(), panels):
    H = G.copy()
    H.remove_nodes_from([v for v in removed if H.has_node(v)])
    comps = sorted(nx.connected_components(H), key=len, reverse=True)
    lcc = (len(comps[0]) / n) if comps else 0.0
    nx.draw_networkx_edges(H, pos, ax=ax, alpha=0.13, width=0.55, edge_color="#999999")
    rem = [v for v in removed if v in G]
    if rem:
        nx.draw_networkx_nodes(G, pos, nodelist=rem, ax=ax, node_size=70,
                               node_color="#BBBBBB", node_shape="x", linewidths=2.0)
    for i, c in enumerate(comps):
        nx.draw_networkx_nodes(H, pos, nodelist=list(c), ax=ax,
                               node_size=55, node_color=[cmap(i % 20)],
                               alpha=0.92, linewidths=0)
    if not removed:
        nx.draw_networkx_nodes(G, pos, nodelist=KEY5, ax=ax, node_size=190,
                               node_color=COL["red"], node_shape="s",
                               edgecolors="white", linewidths=1.2)
        nx.draw_networkx_nodes(G, pos, nodelist=BRIDGE, ax=ax,
                               node_size=120, node_color=COL["orange"],
                               edgecolors="black", linewidths=0.9)
        handles = [
            Line2D([0], [0], marker="s", color="w", markerfacecolor=COL["red"],
                   markersize=10, label="关键人物（T1）"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=COL["orange"],
                   markeredgecolor="black", markersize=9, label="非关键桥节点（T2）")]
        ax.legend(handles=handles, loc="lower left", fontsize=9, frameon=False)
    ax.set_title(f"{title}\nLCC={lcc:.1%}，连通分量 {len(comps)} 个", fontsize=12, pad=8)
    ax.axis("off")

fig.suptitle("同一布局下的四种状态：抓关键人物 vs 抓非关键桥节点 vs 混合", fontsize=14, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(OUT, "states_2x2.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved", os.path.join(OUT, "states_2x2.png"))
