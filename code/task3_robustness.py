# -*- coding: utf-8 -*-
"""Task 3: robustness and optimal arrest strategies.

- Random vs targeted node removal (degree, strength, betweenness, ...).
- Static vs adaptive targeting.
- True KPP-Neg: greedy optimization of fragmentation vs centrality heuristics.
- Extension: edge removal (heavy-first vs weak-first vs edge-betweenness).
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
import common as C

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "caviar")
OUT = os.path.join(BASE, "results", "task3")
FIG = os.path.join(BASE, "figures", "task3")
C.ensure_dir(OUT)
C.ensure_dir(FIG)

STRATEGIES = {
    "degree": "度",
    "strength": "强度",
    "betweenness": "介数",
    "betweenness_w": "加权介数",
    "closeness": "接近度",
    "eigenvector": "特征向量",
    "pagerank": "PageRank",
    "kcore": "K-core",
    "h_index": "H-index",
}
ADAPTIVE = {"degree_adaptive": "自适应度", "betweenness_adaptive": "自适应介数"}


def k_to(curve, threshold):
    idx = np.where(curve <= threshold)[0]
    return int(idx[0] + 1) if len(idx) else None


def auc_lcc(curve):
    # area under LCC curve, normalized to [0,1]; lower = more damage
    x = np.linspace(0, 1, len(curve))
    return float(np.trapz(curve, x))


def main():
    cav = C.load_caviar(DATA)
    G = cav["full"]
    n = G.number_of_nodes()
    m = G.number_of_edges()

    # ---- random ----
    rnd = C.random_trace(G, n_reps=200, with_efficiency=False)
    rnd.to_csv(os.path.join(OUT, "random_trace.csv"), index=False, encoding="utf-8-sig")

    # ---- deterministic static strategies ----
    traces = {}
    orders = {}
    for key, label in STRATEGIES.items():
        order = C.static_order(G, key)
        orders[key] = order
        traces[key] = C.removal_trace(G, order, with_efficiency=True)
    for key, label in ADAPTIVE.items():
        kind = key.replace("_adaptive", "")
        order = C.adaptive_order(G, kind, k=n)
        orders[key] = order
        traces[key] = C.removal_trace(G, order, with_efficiency=True)

    # ---- greedy KPP-Neg (true optimization) ----
    kpp_order, kpp_trace = C.greedy_kpp_neg(G, k=15, objective="lcc")
    orders["kpp_greedy"] = kpp_order
    # trace on the full order only up to 15; extend by degree for plotting
    kpp_curve = kpp_trace
    traces["kpp_greedy"] = pd.DataFrame({
        "removed": np.arange(1, len(kpp_order) + 1),
        "node": kpp_order,
        "lcc": kpp_trace,
        "components": np.nan,
        "fragmentation": np.nan,
        "efficiency": np.nan,
    })

    all_rows = []
    for key, tr in traces.items():
        for _, row in tr.iterrows():
            all_rows.append({"strategy": key, "removed": int(row.removed),
                             "lcc": float(row.lcc),
                             "components": row.components,
                             "efficiency": row.efficiency})
    for _, row in rnd.iterrows():
        all_rows.append({"strategy": "random", "removed": int(row.removed),
                         "lcc": float(row.lcc_mean), "components": np.nan,
                         "efficiency": np.nan})
    pd.DataFrame(all_rows).to_csv(os.path.join(OUT, "removal_curves.csv"),
                                  index=False, encoding="utf-8-sig")

    # ---- summary table ----
    rows = []
    for key, tr in traces.items():
        lcc = tr.lcc.values
        rows.append({
            "strategy": key,
            "lcc_at_1": float(lcc[0]),
            "lcc_at_3": float(lcc[2]) if len(lcc) >= 3 else None,
            "lcc_at_5": float(lcc[4]) if len(lcc) >= 5 else None,
            "lcc_at_10pct": float(lcc[int(round(0.10 * n)) - 1]),
            "k_to_lcc50": k_to(lcc, 0.5),
            "k_to_lcc20": k_to(lcc, 0.2),
            "k_to_lcc10": k_to(lcc, 0.1),
            "auc_lcc": auc_lcc(lcc),
            "eff_at_1": float(tr.efficiency.values[0]) if "efficiency" in tr and pd.notna(tr.efficiency.iloc[0]) else None,
            "eff_at_5": float(tr.efficiency.values[4]) if len(tr) >= 5 and pd.notna(tr.efficiency.iloc[4]) else None,
        })
    # random summary
    rlcc = rnd.lcc_mean.values
    rows.append({
        "strategy": "random",
        "lcc_at_1": float(rlcc[0]),
        "lcc_at_3": float(rlcc[2]),
        "lcc_at_5": float(rlcc[4]),
        "lcc_at_10pct": float(rlcc[int(round(0.10 * n)) - 1]),
        "k_to_lcc50": k_to(rlcc, 0.5),
        "k_to_lcc20": k_to(rlcc, 0.2),
        "k_to_lcc10": k_to(rlcc, 0.1),
        "auc_lcc": auc_lcc(rlcc),
        "eff_at_1": None, "eff_at_5": None,
    })
    sdf = pd.DataFrame(rows)
    # KPP trace only covers 15 removals, so its AUC is not comparable to the
    # full 110-step curves. Keep the row but mark AUC as missing.
    sdf.loc[sdf.strategy == "kpp_greedy", "auc_lcc"] = np.nan
    sdf = sdf.sort_values("auc_lcc", na_position="last")
    sdf.to_csv(os.path.join(OUT, "strategy_summary.csv"), index=False, encoding="utf-8-sig")

    # ---- KPP vs heuristics ----
    kpp_rows = []
    for k in range(1, 16):
        kpp_rows.append({"k": k, "strategy": "kpp_greedy", "lcc": kpp_curve[k - 1]})
    for key in ["degree", "betweenness", "betweenness_adaptive", "pagerank"]:
        tr = traces[key]
        for k in range(1, 16):
            kpp_rows.append({"k": k, "strategy": key,
                             "lcc": float(tr.lcc.values[k - 1])})
    kdf = pd.DataFrame(kpp_rows)
    kdf.to_csv(os.path.join(OUT, "kpp_vs_heuristics.csv"), index=False,
               encoding="utf-8-sig")

    # ---- marginal contribution decomposition ----
    deg_tr = traces["degree"]
    drops = np.diff(np.concatenate([[1.0], deg_tr.lcc.values]))
    marg = pd.DataFrame({
        "removed": np.arange(1, len(drops) + 1),
        "node": deg_tr.node.values,
        "lcc_after": deg_tr.lcc.values,
        "lcc_drop": drops,
    })
    marg.to_csv(os.path.join(OUT, "marginal_degree.csv"), index=False,
                encoding="utf-8-sig")

    # ---- edge removal extension ----
    edge_rows = []
    edge_strategies = {
        "heavy_first": sorted(G.edges(data=True), key=lambda x: -x[2]["weight"]),
        "weak_first": sorted(G.edges(data=True), key=lambda x: x[2]["weight"]),
        "edge_betweenness": [(u, v) for (u, v), _ in sorted(
            nx.edge_betweenness_centrality(G).items(), key=lambda kv: -kv[1])],
    }
    rng = np.random.default_rng(42)
    edge_list = list(G.edges)
    for name, order in edge_strategies.items():
        H = G.copy()
        curve = []
        for u, v, *_ in order:
            if H.has_edge(u, v):
                H.remove_edge(u, v)
            curve.append(C.lcc_fraction(H, n))
        edge_rows.append({"strategy": name, "removed_frac":
                          np.arange(1, len(curve) + 1) / m,
                          "lcc": curve})
    # random edge removal
    rnd_curves = []
    for rep in range(100):
        H = G.copy()
        order = edge_list[:]
        np.random.default_rng(rep).shuffle(order)
        curve = []
        for u, v in order:
            if H.has_edge(u, v):
                H.remove_edge(u, v)
            curve.append(C.lcc_fraction(H, n))
        rnd_curves.append(curve)
    rnd_curves = np.array(rnd_curves)
    edge_rows.append({"strategy": "random",
                      "removed_frac": np.arange(1, m + 1) / m,
                      "lcc": rnd_curves.mean(axis=0)})
    edf = pd.concat([pd.DataFrame({
        "strategy": r["strategy"],
        "removed": np.arange(1, len(r["lcc"]) + 1),
        "removed_frac": r["removed_frac"],
        "lcc": r["lcc"]}) for r in edge_rows], ignore_index=True)
    edf.to_csv(os.path.join(OUT, "edge_removal_curves.csv"), index=False,
               encoding="utf-8-sig")

    # ---- edge removal: efficiency, not just connectivity ----
    pu = nx.community.louvain_communities(G, weight=None, seed=42)
    pu = sorted(pu, key=len, reverse=True)
    cmap_u = {v: i for i, c in enumerate(pu) for v in c}

    def cross_efficiency(H):
        tot, cnt = 0.0, 0
        nodes_h = list(H.nodes)
        for i, u in enumerate(nodes_h):
            for v in nodes_h[i + 1:]:
                if cmap_u.get(u) != cmap_u.get(v):
                    try:
                        d = nx.shortest_path_length(H, u, v)
                    except nx.NetworkXNoPath:
                        continue
                    tot += 1.0 / d
                    cnt += 1
        return tot / cnt if cnt else np.nan

    eff_rows = []
    for frac in [0.05, 0.10, 0.20, 0.30]:
        k = int(round(frac * m))
        for name, order in edge_strategies.items():
            H = G.copy()
            for u, v, *_ in order[:k]:
                if H.has_edge(u, v):
                    H.remove_edge(u, v)
            eff_rows.append({"strategy": name, "removed_frac": frac,
                             "lcc": C.lcc_fraction(H, n),
                             "efficiency": nx.global_efficiency(H),
                             "cross_efficiency": cross_efficiency(H)})
        # random edge removal: average over 30 draws
        rnd_eff, rnd_lcc, rnd_cross = [], [], []
        for rep in range(30):
            H = G.copy()
            order = edge_list[:]
            np.random.default_rng(1000 + rep).shuffle(order)
            for u, v in order[:k]:
                if H.has_edge(u, v):
                    H.remove_edge(u, v)
            rnd_eff.append(nx.global_efficiency(H))
            rnd_lcc.append(C.lcc_fraction(H, n))
            rnd_cross.append(cross_efficiency(H))
        eff_rows.append({"strategy": "random", "removed_frac": frac,
                         "lcc": float(np.mean(rnd_lcc)),
                         "efficiency": float(np.mean(rnd_eff)),
                         "cross_efficiency": float(np.nanmean(rnd_cross))})
    edf_eff = pd.DataFrame(eff_rows)
    edf_eff.to_csv(os.path.join(OUT, "edge_removal_efficiency.csv"),
                   index=False, encoding="utf-8-sig")

    # ---- summary json ----
    summary = {
        "n_nodes": n, "n_edges": m,
        "random": {"k_to_lcc50": k_to(rlcc, 0.5),
                   "k_to_lcc20": k_to(rlcc, 0.2),
                   "lcc_at_5pct": float(rlcc[int(round(0.05 * n)) - 1]),
                   "lcc_at_10pct": float(rlcc[int(round(0.10 * n)) - 1])},
        "degree": {"k_to_lcc50": k_to(deg_tr.lcc.values, 0.5),
                   "lcc_at_1": float(deg_tr.lcc.values[0]),
                   "lcc_at_5": float(deg_tr.lcc.values[4]),
                   "lcc_at_9": float(deg_tr.lcc.values[8])},
        "kpp_greedy_order": [int(v) for v in kpp_order],
        "kpp_lcc_trace": [float(x) for x in kpp_curve],
        "kpp_vs_degree_at_k": {
            str(k): {"kpp": float(kpp_curve[k - 1]),
                     "degree": float(deg_tr.lcc.values[k - 1])}
            for k in [1, 3, 5, 6, 8, 10, 15]},
        "adaptive_betweenness": {
            "k_to_lcc50": k_to(traces["betweenness_adaptive"].lcc.values, 0.5),
            "k_to_lcc20": k_to(traces["betweenness_adaptive"].lcc.values, 0.2)},
        "edge_removal": {
            "heavy_first_lcc_at_5pct": float(edf[(edf.strategy == "heavy_first") &
                                                 (edf.removed == int(round(0.05 * m)))].lcc.iloc[0]),
            "weak_first_lcc_at_5pct": float(edf[(edf.strategy == "weak_first") &
                                                (edf.removed == int(round(0.05 * m)))].lcc.iloc[0]),
            "edge_btw_lcc_at_5pct": float(edf[(edf.strategy == "edge_betweenness") &
                                              (edf.removed == int(round(0.05 * m)))].lcc.iloc[0]),
            "random_lcc_at_5pct": float(edf[(edf.strategy == "random") &
                                            (edf.removed == int(round(0.05 * m)))].lcc.iloc[0]),
            "efficiency_at_5pct": edf_eff[edf_eff.removed_frac == 0.05][
                ["strategy", "efficiency", "cross_efficiency"]].to_dict(orient="records"),
        },
    }
    C.save_json(summary, os.path.join(OUT, "summary.json"))

    # ---- figures ----
    # LCC curves
    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(1, n + 1) / n
    ax.fill_between(x, rnd.lcc_p05, rnd.lcc_p95, color="grey", alpha=0.18,
                    label="随机（5%–95% 分位）")
    ax.plot(x, rnd.lcc_mean, color="grey", lw=2.2, label="随机（均值）")
    show = ["degree", "strength", "betweenness", "betweenness_w", "pagerank",
            "eigenvector", "h_index", "betweenness_adaptive"]
    colors = plt.get_cmap("tab10")
    for i, key in enumerate(show):
        tr = traces[key]
        ax.plot(np.arange(1, len(tr) + 1) / n, tr.lcc.values,
                lw=1.6, color=colors(i % 10), label=STRATEGIES.get(key, ADAPTIVE.get(key, key)))
    ax.plot(np.arange(1, len(kpp_curve) + 1) / n, kpp_curve, lw=2.4,
            color="black", ls="--", label="KPP-Neg 贪心")
    ax.set_xlabel("移除节点比例")
    ax.set_ylabel("最大连通分量 LCC 比例")
    ax.set_title("节点移除：随机 vs 定向 vs KPP-Neg")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "lcc_curves.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Efficiency curves
    fig, ax = plt.subplots(figsize=(9, 6))
    for i, key in enumerate(show):
        tr = traces[key]
        ax.plot(np.arange(1, len(tr) + 1) / n, tr.efficiency.values,
                lw=1.6, color=colors(i % 10), label=STRATEGIES.get(key, ADAPTIVE.get(key, key)))
    ax.set_xlabel("移除节点比例")
    ax.set_ylabel("全局效率")
    ax.set_title("节点移除：网络效率的下降")
    ax.set_xlim(0, 0.6)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "efficiency_curves.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # k to threshold bar
    fig, ax = plt.subplots(figsize=(9, 5))
    sub = sdf[sdf.strategy != "kcore"].copy()
    labels = [STRATEGIES.get(s, ADAPTIVE.get(s, s)) for s in sub.strategy]
    xx = np.arange(len(sub))
    ax.bar(xx - 0.2, sub.k_to_lcc50, width=0.4, label="LCC 降到 50%", color="#4C78A8")
    ax.bar(xx + 0.2, sub.k_to_lcc20, width=0.4, label="LCC 降到 20%", color="#F58518")
    ax.set_xticks(xx)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("需要移除的节点数")
    ax.set_title("不同策略需要抓多少人，才能使 LCC 降到 50% / 20%")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "k_to_threshold.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # KPP vs heuristics
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, lab, color in [("kpp_greedy", "KPP-Neg 贪心", "black"),
                            ("degree", "度", "#4C78A8"),
                            ("betweenness", "介数", "#F58518"),
                            ("betweenness_adaptive", "自适应介数", "#54A24B"),
                            ("pagerank", "PageRank", "#B279A2")]:
        sub = kdf[kdf.strategy == key]
        ax.plot(sub.k, sub.lcc, marker="o", ms=4, lw=1.8, label=lab, color=color)
    ax.set_xlabel("移除节点数 k")
    ax.set_ylabel("移除后 LCC 比例")
    ax.set_title("KPP-Neg 贪心 vs 中心性启发式：前 5 名接近，之后拉开差距")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "kpp_vs_heuristics.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # Marginal loss
    fig, ax = plt.subplots(figsize=(8, 5))
    top = marg.head(12)
    ax.bar(top.removed, top.lcc_drop, color="#4C78A8")
    for _, row in top.iterrows():
        ax.text(row.removed, row.lcc_drop + 0.005, f"N{int(row.node)}",
                ha="center", va="bottom", fontsize=8, rotation=0)
    ax.set_xlabel("按度排序的移除顺序")
    ax.set_ylabel("LCC 的下降量")
    ax.set_title("每次抓捕的边际效果：N1 一人贡献最大")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "marginal_loss.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # Network after removal
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    pos = nx.spring_layout(G, seed=42, weight="weight", k=0.35)
    for ax, remove, title in [
        (axes[0], [1], "移除 N1 后"),
        (axes[1], [1, 12, 3, 87, 76], "移除 top-5 后")]:
        H = G.copy()
        H.remove_nodes_from(remove)
        comps = sorted(nx.connected_components(H), key=len, reverse=True)
        cmap = plt.get_cmap("tab20")
        nx.draw_networkx_edges(H, pos, ax=ax, alpha=0.15, width=0.5)
        for i, c in enumerate(comps):
            if len(c) <= 1:
                continue
            nx.draw_networkx_nodes(H, pos, nodelist=list(c), ax=ax,
                                   node_size=30, node_color=[cmap(i % 20)],
                                   alpha=0.85)
        ax.set_title(f"{title}：{len(comps)} 个连通分量")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "network_after_removal.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # Edge removal
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, lab, color in [("heavy_first", "先删高权重边", "#C44E52"),
                            ("weak_first", "先删低权重边", "#4C78A8"),
                            ("edge_betweenness", "先删高边介数", "#54A24B"),
                            ("random", "随机删边", "grey")]:
        sub = edf[edf.strategy == key]
        ax.plot(sub.removed_frac, sub.lcc, lw=1.8, label=lab, color=color)
    ax.set_xlabel("删除边比例")
    ax.set_ylabel("LCC 比例")
    ax.set_title("边移除：删高权重边几乎不伤连通性，弱边/桥边更关键")
    ax.set_xlim(0, 0.5)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "edge_removal.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # Edge removal: efficiency vs connectivity
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for key, lab, color in [("heavy_first", "先删高权重边", "#C44E52"),
                            ("weak_first", "先删低权重边", "#4C78A8"),
                            ("edge_betweenness", "先删高边介数", "#54A24B"),
                            ("random", "随机删边", "grey")]:
        sub = edf_eff[edf_eff.strategy == key]
        axes[0].plot(sub.removed_frac, sub.efficiency, marker="o", lw=1.8,
                     label=lab, color=color)
        axes[1].plot(sub.removed_frac, sub.cross_efficiency, marker="o", lw=1.8,
                     label=lab, color=color)
    axes[0].set_xlabel("删除边比例")
    axes[0].set_ylabel("全局效率")
    axes[0].set_title("删高权重边：连通性损失小，全局效率下降也较慢")
    axes[1].set_xlabel("删除边比例")
    axes[1].set_ylabel("跨社区效率")
    axes[1].set_title("删高权重边：跨社区效率下降更快")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "edge_removal_efficiency.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    print("Task 3 done.")
    print(sdf.to_string(index=False))
    print("\nKPP order:", [(f"N{v}", round(kpp_curve[i], 3))
                           for i, v in enumerate(kpp_order)])
    print("Edge removal:", summary["edge_removal"])


if __name__ == "__main__":
    main()
