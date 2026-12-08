# -*- coding: utf-8 -*-
"""生成非关键节点瓦解探究的全部图（读取 results/*.csv）。"""
import os
import sys

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(BASE)
sys.path.insert(0, os.path.join(ROOT, "code"))
import common as C  # noqa: E402

DATA = os.path.join(ROOT, "data", "caviar")
OUT = os.path.join(BASE, "results")
FIG = os.path.join(BASE, "figures")
C.ensure_dir(FIG)

KEY5 = [1, 3, 12, 76, 87]
TIER2 = {82, 37, 83, 14, 85, 89, 8, 41, 9, 86}

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 220,
    "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "legend.frameon": False,
})
COL = {
    "black": "#222222", "blue": "#4C78A8", "orange": "#F58518",
    "green": "#54A24B", "red": "#E45756", "teal": "#72B7B2",
    "purple": "#B279A2", "grey": "#8C8C8C", "yellow": "#EDC948",
}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------------------
# Fig 1: LCC 曲线
# ---------------------------------------------------------------------------
def fig01():
    cv = pd.read_csv(os.path.join(OUT, "curves_main.csv"))
    sm = pd.read_csv(os.path.join(OUT, "strategy_metrics.csv")).set_index("strategy")
    fig, ax = plt.subplots(figsize=(9, 6))
    xmax = 50
    for name, lab, color, ls, lw in [
            ("greedy_all", "全网 KPP-Neg（关键人物可抓）", COL["black"], "-", 2.4),
            ("greedy_nonkey", "非关键池内 KPP-Neg（关键人物不可抓）", COL["blue"], "-", 2.4),
            ("greedy_nonkey_strict", "严格非关键池（Top-10 以外）", COL["teal"], "--", 1.8),
            ("random_nonkey", "随机抓非关键节点", COL["orange"], ":", 1.8),
            ("random_all", "随机抓任意节点", COL["grey"], ":", 1.6)]:
        sub = cv[(cv.strategy == name) & (cv.removed <= xmax)].sort_values("removed")
        ax.plot(sub.removed, sub.lcc, color=color, ls=ls, lw=lw, label=lab)
    ax.axhline(0.5, color=COL["red"], lw=1, ls="--", alpha=0.7)
    ax.text(1.2, 0.515, "LCC = 50%（功能性瓦解阈值）", color=COL["red"], fontsize=8)
    k_all = sm.loc["greedy_all", "k50"]
    k_nk = sm.loc["greedy_nonkey", "k50"]
    ax.axvline(k_all, color=COL["black"], lw=0.8, ls=":")
    ax.axvline(k_nk, color=COL["blue"], lw=0.8, ls=":")
    ax.annotate(f"{int(k_all)} 人", xy=(k_all, 0.12), xytext=(k_all + 1.2, 0.22),
                color=COL["black"], fontsize=9,
                arrowprops=dict(arrowstyle="->", color=COL["black"], lw=0.8))
    ax.annotate(f"{int(k_nk)} 人", xy=(k_nk, 0.12), xytext=(k_nk - 12, 0.30),
                color=COL["blue"], fontsize=9,
                arrowprops=dict(arrowstyle="->", color=COL["blue"], lw=0.8))
    ax.set_xlabel("抓捕/移除节点数 k")
    ax.set_ylabel("最大连通分量比例 LCC")
    ax.set_title("关键人物豁免的代价：非关键池内瓦解需要多 7–8 倍的人数")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right", fontsize=8.5)
    save(fig, "fig01_lcc_curves.png")


# ---------------------------------------------------------------------------
# Fig 2: 不同策略族的 k*
# ---------------------------------------------------------------------------
def fig02():
    sm = pd.read_csv(os.path.join(OUT, "strategy_metrics.csv")).set_index("strategy")
    names = ["greedy_all", "greedy_nonkey", "corehd_nonkey", "ci2_nonkey",
             "artic_nonkey", "degree_nonkey", "broker_nonkey", "random_nonkey"]
    labels = ["全网贪心", "非关键贪心", "非关键 CoreHD", "非关键 CI-2",
              "割点优先", "非关键度序", "桥接优先", "随机非关键"]
    metrics = [("k50", "LCC≤50%", COL["blue"]),
               ("k20", "LCC≤20%", COL["orange"]),
               ("k10", "LCC≤10%", COL["green"])]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    xx = np.arange(len(names))
    w = 0.26
    for j, (col, lab, color) in enumerate(metrics):
        vals = [sm.loc[n, col] if n in sm.index else np.nan for n in names]
        vals_plot = [v if pd.notna(v) else 0 for v in vals]
        bars = ax.bar(xx + (j - 1) * w, vals_plot, width=w, label=lab, color=color)
        for b, v in zip(bars, vals):
            if pd.isna(v):
                ax.text(b.get_x() + b.get_width() / 2, 2, "未达", ha="center",
                        va="bottom", fontsize=7, color=COL["grey"], rotation=90)
            elif v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{int(v)}",
                        ha="center", va="bottom", fontsize=7)
    ax.set_xticks(xx)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("达到阈值所需抓捕人数 k*")
    ax.set_title("不同非关键策略族：没有任何一种能把 k* 降到“几个人”")
    ax.axhline(5, color=COL["black"], lw=0.8, ls=":", alpha=0.6)
    ax.text(len(names) - 0.4, 6, "全网最优 ≈ 5 人", fontsize=8, ha="right")
    ax.legend()
    ax.set_ylim(0, 102)
    save(fig, "fig02_k_thresholds.png")


# ---------------------------------------------------------------------------
# Fig 3: 混合策略 / 替代效应
# ---------------------------------------------------------------------------
def fig03():
    mix = pd.read_csv(os.path.join(OUT, "mixed_summary.csv"))
    sa = pd.read_csv(os.path.join(OUT, "sa_constrained.csv"))
    sm = pd.read_csv(os.path.join(OUT, "strategy_metrics.csv")).set_index("strategy")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    ax = axes[0]
    ms = list(range(6))
    k50 = [mix[mix.m == m].k50.min() if len(mix[mix.m == m].dropna(subset=["k50"])) else np.nan
           for m in ms]
    k20 = [sm.loc["greedy_nonkey", "k20"] if m == 0 else
           (mix[mix.m == m].k20.min()
            if len(mix[mix.m == m].dropna(subset=["k20"])) else np.nan)
           for m in ms]
    ax.plot(ms, k50, marker="o", color=COL["blue"], lw=2, label="LCC≤50%")
    ax.plot(ms, k20, marker="s", color=COL["orange"], lw=2, label="LCC≤20%")
    for m, v in zip(ms, k50):
        if pd.notna(v):
            ax.text(m, v + 1.2, f"{int(v)}", ha="center", fontsize=8)
    for m, v in zip(ms, k20):
        if pd.notna(v):
            ax.text(m, v + 1.2, f"{int(v)}", ha="center", fontsize=8)
    ax.set_xlabel("可抓捕的关键人物数量 m")
    ax.set_ylabel("最少总抓捕人数")
    ax.set_title("每多抓 1 名关键人物，可少抓多少非关键节点")
    ax.set_xticks(ms)
    ax.legend()

    ax = axes[1]
    sub = sa[sa.k == 5].sort_values("m_key")
    colors = [COL["grey"], COL["orange"], COL["green"], COL["teal"],
              COL["blue"], COL["red"]]
    bars = ax.bar(sub.m_key, sub.lcc, color=colors, width=0.62)
    for b, (_, r) in zip(bars, sub.iterrows()):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008,
                f"{r.lcc:.3f}", ha="center", fontsize=8)
    ax.axhline(0.5, color=COL["red"], ls="--", lw=1)
    ax.text(4.6, 0.512, "50%", color=COL["red"], fontsize=8, ha="right")
    ax.set_xlabel("集合中关键人物数量 m（k=5 固定）")
    ax.set_ylabel("移除后 LCC")
    ax.set_title("等人数替代：4 关键 + 1 非关键 优于 5 关键")
    ax.set_ylim(0, 1.0)
    save(fig, "fig03_mixed_substitution.png")


# ---------------------------------------------------------------------------
# Fig 4: 网络状态对比
# ---------------------------------------------------------------------------
def fig04():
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
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.6))
    cmap = plt.get_cmap("tab20")
    bridge = [37, 41, 89, 82, 81, 96, 103]
    for ax, (removed, title) in zip(axes, panels):
        H = G.copy()
        H.remove_nodes_from([v for v in removed if H.has_node(v)])
        comps = sorted(nx.connected_components(H), key=len, reverse=True)
        lcc = (len(comps[0]) / n) if comps else 0.0
        nx.draw_networkx_edges(H, pos, ax=ax, alpha=0.12, width=0.5,
                               edge_color="#999999")
        rem = [v for v in removed if v in G]
        if rem:
            nx.draw_networkx_nodes(G, pos, nodelist=rem, ax=ax, node_size=45,
                                   node_color="#BBBBBB", node_shape="x",
                                   linewidths=1.6)
        for i, c in enumerate(comps):
            nx.draw_networkx_nodes(H, pos, nodelist=list(c), ax=ax,
                                   node_size=38, node_color=[cmap(i % 20)],
                                   alpha=0.9, linewidths=0)
        if not removed:
            nx.draw_networkx_nodes(G, pos, nodelist=KEY5, ax=ax, node_size=130,
                                   node_color=COL["red"], node_shape="s",
                                   edgecolors="white", linewidths=1.0)
            nx.draw_networkx_nodes(G, pos, nodelist=bridge, ax=ax,
                                   node_size=80, node_color=COL["orange"],
                                   edgecolors="black", linewidths=0.8)
            handles = [
                Line2D([0], [0], marker="s", color="w",
                       markerfacecolor=COL["red"], markersize=9,
                       label="关键人物（T1）"),
                Line2D([0], [0], marker="o", color="w",
                       markerfacecolor=COL["orange"], markeredgecolor="black",
                       markersize=8, label="非关键桥节点（T2）")]
            ax.legend(handles=handles, loc="lower left", fontsize=8)
        ax.set_title(f"{title}\nLCC={lcc:.1%}，连通分量 {len(comps)} 个", fontsize=10)
        ax.axis("off")
    fig.suptitle("同一布局下的四种状态：抓关键人物 vs 抓非关键桥节点 vs 混合", fontsize=12, y=1.02)
    save(fig, "fig04_network_states.png")


# ---------------------------------------------------------------------------
# Fig 5: 全局排名 vs 条件边际损伤
# ---------------------------------------------------------------------------
def fig05():
    imp = pd.read_csv(os.path.join(OUT, "node_impact.csv"))
    d = imp[~imp.is_key_actor].dropna(subset=["conditional_lcc_drop"]).copy()
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    for tier, color, lab in [("T2", COL["orange"], "共识排名 6–15"),
                             ("T3", COL["blue"], "共识排名 16+")]:
        s = d[d.tier == tier]
        ax.scatter(s.consensus_rank, s.conditional_lcc_drop,
                   s=18 + 5 * s.degree, c=color, alpha=0.75,
                   edgecolors=np.where(s.is_articulation, "black", "none"),
                   linewidths=np.where(s.is_articulation, 1.1, 0), label=lab)
    for v, off in {8: (6, 5), 78: (6, 5), 79: (6, 5), 88: (6, 4),
                   41: (6, 4), 2: (6, 4)}.items():
        r = d[d.node == v]
        if len(r):
            r = r.iloc[0]
            ax.annotate(r.label, (r.consensus_rank, r.conditional_lcc_drop),
                        xytext=off, textcoords="offset points", fontsize=8)
    ax.annotate("N82 / N89 / N14 / N37 ≈ 0.036",
                xy=(8.5, 0.036), xytext=(22, 0.055), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.8, color="grey"))
    ax.set_xlabel("共识中心性排名（越小越“关键”）")
    ax.set_ylabel("条件边际损伤 ΔLCC\n（Top-4 关键人物已移除后，单独再抓该节点）")
    ax.set_title("传统中心性排名靠后的节点，在“上层已清除”后可能最有价值")
    ax.legend(loc="upper left", fontsize=9, handletextpad=1.2, borderpad=0.8)
    save(fig, "fig05_conditional_impact.png")


# ---------------------------------------------------------------------------
# Fig 6: 时序
# ---------------------------------------------------------------------------
def fig06():
    ph = pd.read_csv(os.path.join(OUT, "phase_dismantling.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    ax.plot(ph.phase_idx, ph.premium_50, marker="o", color=COL["blue"], lw=2,
            label="保护代价 π = k*(非关键) / k*(全网)")
    ax.axhline(1, color=COL["grey"], ls=":", lw=1)
    ax.set_xlabel("阶段（每两个月一阶段）")
    ax.set_ylabel("LCC≤50% 的保护代价 π", color=COL["blue"])
    ax.tick_params(axis="y", labelcolor=COL["blue"])
    ax2 = ax.twinx()
    ax2.plot(ph.phase_idx, ph.degree_centralization, marker="s", ls="--",
             color=COL["orange"], lw=1.6, label="度中心化")
    ax2.set_ylabel("度中心化", color=COL["orange"])
    ax2.tick_params(axis="y", labelcolor=COL["orange"])
    ax2.grid(False)
    ax.set_title("网络越去中心化，非关键瓦解的相对代价越低")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    ax = axes[1]
    ax.scatter(ph.degree_centralization, ph.premium_50, s=55,
               c=ph.phase_idx, cmap="viridis", edgecolors="black", linewidths=0.5)
    for _, r in ph.iterrows():
        ax.annotate(f"P{int(r.phase_idx)}", (r.degree_centralization, r.premium_50),
                    xytext=(4, 3), textcoords="offset points", fontsize=7)
    rho = ph[["degree_centralization", "premium_50"]].corr(method="spearman").iloc[0, 1]
    ax.set_xlabel("度中心化")
    ax.set_ylabel("保护代价 π")
    ax.set_title(f"阶段层面：Spearman ρ = {rho:.2f}")
    cbar = fig.colorbar(ax.collections[0], ax=ax, pad=0.02)
    cbar.set_label("阶段")
    save(fig, "fig06_temporal.png")


# ---------------------------------------------------------------------------
# Fig 7: 盈亏平衡
# ---------------------------------------------------------------------------
def fig07():
    cand = pd.read_csv(os.path.join(OUT, "breakeven_candidates.csv"))
    c50 = cand[cand.target == 50].copy()
    c50 = c50.sort_values("k").drop_duplicates(
        subset=["n_T1", "n_T2", "n_T3"]).reset_index(drop=True)
    c50["label"] = (c50.n_T1.astype(int).astype(str) + "T1+"
                    + c50.n_T2.astype(int).astype(str) + "T2+"
                    + c50.n_T3.astype(int).astype(str) + "T3")
    labels = list(c50.label)
    r2s = np.linspace(0, 1, 81)
    r3s = np.linspace(0, 1, 81)
    cost = (c50.n_T1.values[None, None, :]
            + c50.n_T2.values[None, None, :] * r2s[None, :, None]
            + c50.n_T3.values[None, None, :] * r3s[:, None, None])
    winner = np.argmin(cost, axis=2)          # (r3, r2)
    mask = r3s[:, None] > r2s[None, :] + 1e-9
    z = np.ma.array(winner, mask=mask)
    cmap = plt.get_cmap("tab10", max(len(labels), 2))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0),
                             gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    ax.pcolormesh(r2s, r3s, z, cmap=cmap, shading="auto", vmin=-0.5,
                  vmax=len(labels) - 0.5)
    for i, lab in enumerate(labels):
        rr, cc = np.where((winner == i) & (~mask))
        if len(rr):
            ax.text(r2s[int(round(cc.mean()))], r3s[int(round(rr.mean()))], lab, ha="center", va="center",
                    fontsize=8, bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.5))
    ax.set_xlabel("Tier-2 相对成本 r2 = c(T2)/c(T1)")
    ax.set_ylabel("Tier-3 相对成本 r3 = c(T3)/c(T1)")
    ax.set_title("达到 LCC≤50% 时，哪种策略最便宜？\n（c(T1)=1；r3≤r2）")

    ax = axes[1]
    r2grid = np.linspace(0, 1, 200)
    r3 = 0.3
    for lab, color in [("4T1+0T2+0T3", COL["black"]),
                       ("3T1+1T2+1T3", COL["green"]),
                       ("2T1+4T2+0T3", COL["blue"]),
                       ("0T1+10T2+28T3", COL["grey"])]:
        sub = c50[c50.label == lab]
        if not len(sub):
            continue
        r = sub.iloc[0]
        c = r.n_T1 + r.n_T2 * r2grid + r.n_T3 * r3
        ax.plot(r2grid, c, lw=2.2, color=color,
                label=f"{lab}（k={int(r.k)}）")
    ax.set_xlabel("Tier-2 相对成本 r2")
    ax.set_ylabel("总抓捕成本（c(T1)=1，r3=0.3）")
    ax.set_title("盈亏平衡：Tier-2 成本低于关键人物的 ~43% 时，\n2 关键 + 4 非关键 最便宜")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 1)
    save(fig, "fig07_breakeven.png")


# ---------------------------------------------------------------------------
# Fig 8: 零模型
# ---------------------------------------------------------------------------
def fig08():
    nul = pd.read_csv(os.path.join(OUT, "null_model.csv"))
    sm = pd.read_csv(os.path.join(OUT, "strategy_metrics.csv")).set_index("strategy")
    caviar_prem = sm.loc["greedy_nonkey", "k50"] / sm.loc["greedy_all", "k50"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    ax.hist(nul.premium_50.dropna(), bins=10, color=COL["grey"], alpha=0.7,
            edgecolor="white")
    ax.axvline(caviar_prem, color=COL["red"], lw=2.2,
               label=f"CAVIAR = {caviar_prem:.1f}")
    ax.axvline(nul.premium_50.mean(), color=COL["black"], lw=1.4, ls="--",
               label=f"零模型均值 = {nul.premium_50.mean():.1f}")
    ax.set_xlabel("保护代价 π = k*(非关键) / k*(全网)")
    ax.set_ylabel("零模型样本数")
    ax.set_title(f"度保持零模型：CAVIAR 并不异常\n(均值 {nul.premium_50.mean():.2f} ± {nul.premium_50.std():.2f})")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.hist(nul.lcc5_nonkey.dropna(), bins=10, color=COL["blue"], alpha=0.7,
            edgecolor="white")
    ax.axvline(sm.loc["greedy_nonkey", "lcc_at_5"], color=COL["red"], lw=2.2,
               label=f"CAVIAR = {sm.loc['greedy_nonkey', 'lcc_at_5']:.3f}")
    ax.axvline(nul.lcc5_nonkey.mean(), color=COL["black"], lw=1.4, ls="--",
               label=f"零模型均值 = {nul.lcc5_nonkey.mean():.3f}")
    ax.set_xlabel("移除最优 5 个非关键节点后的 LCC")
    ax.set_ylabel("零模型样本数")
    ax.set_title("零模型下“5 个非关键节点”同样无法瓦解")
    ax.legend(fontsize=8)
    save(fig, "fig08_null_model.png")


# ---------------------------------------------------------------------------
# Fig 9: 角色图
# ---------------------------------------------------------------------------
def fig09():
    imp = pd.read_csv(os.path.join(OUT, "node_impact.csv"))
    fig, ax = plt.subplots(figsize=(9, 5.8))
    for tier, color, lab in [("T1", COL["red"], "关键人物 T1"),
                             ("T2", COL["orange"], "T2：共识 6–15"),
                             ("T3", COL["blue"], "T3：共识 16+")]:
        s = imp[imp.tier == tier]
        ax.scatter(s.degree, s.participation, s=30 + 3 * s.fragmentation * 100,
                   c=color, alpha=0.75,
                   edgecolors=np.where(s.is_articulation, "black", "none"),
                   linewidths=np.where(s.is_articulation, 1.0, 0), label=lab)
    offsets = {8: (6, 5), 13: (-22, 5), 14: (-24, -12), 82: (6, -12),
               89: (6, 5), 83: (6, -12), 41: (6, 4), 37: (6, 4),
               81: (6, 4), 103: (-8, 9), 107: (4, -15), 78: (4, -27)}
    for v, off in offsets.items():
        r = imp[imp.node == v]
        if len(r):
            r = r.iloc[0]
            ax.annotate(r.label, (r.degree, r.participation), xytext=off,
                        textcoords="offset points", fontsize=8)
    ax.set_xlabel("度 k")
    ax.set_ylabel("社区参与系数 P")
    ax.set_title("非关键目标的结构画像：低度但跨社区桥接/割点\n（黑边 = 割点；点大小 = 单点移除后的碎片化）")
    ax.legend(loc="lower right", fontsize=8, markerscale=0.35)
    save(fig, "fig09_roles.png")


if __name__ == "__main__":
    fig01()
    fig02()
    fig03()
    fig04()
    fig05()
    fig06()
    fig07()
    fig08()
    fig09()
    print("All figures done ->", FIG)
