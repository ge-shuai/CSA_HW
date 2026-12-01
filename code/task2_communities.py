# -*- coding: utf-8 -*-
"""Task 2: community detection and overlapping communities.

Questions:
- Louvain vs Girvan-Newman: do they agree?
- Are the communities statistically meaningful, or just a by-product of
  degree heterogeneity? (degree-preserving null model)
- Do any actors belong to multiple communities?
"""
import os
import sys
import json
import collections
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

sys.path.insert(0, os.path.dirname(__file__))
import common as C

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "caviar")
OUT = os.path.join(BASE, "results", "task2")
FIG = os.path.join(BASE, "figures", "task2")
C.ensure_dir(OUT)
C.ensure_dir(FIG)


def participation_coefficient(G, partition, node):
    k = G.degree(node)
    if k == 0:
        return 0.0
    comm_of = {}
    for i, c in enumerate(partition):
        for v in c:
            comm_of[v] = i
    counts = collections.Counter(comm_of[n] for n in G.neighbors(node))
    return 1.0 - sum((cnt / k) ** 2 for cnt in counts.values())


def within_module_z(G, partition, node):
    comm_of = {}
    for i, c in enumerate(partition):
        for v in c:
            comm_of[v] = i
    members = [v for v in G.nodes if comm_of[v] == comm_of[node]]
    degs = [G.degree(v) for v in members]
    if len(degs) < 3 or np.std(degs) == 0:
        return 0.0
    return (G.degree(node) - np.mean(degs)) / np.std(degs)


def main():
    cav = C.load_caviar(DATA)
    G = cav["full"]
    nodes = sorted(G.nodes)

    # ---- Louvain multi-seed ----
    parts, qs, ks = [], [], []
    for s in range(100):
        p = C.louvain_partition(G, seed=s)
        parts.append(p)
        qs.append(C.modularity_of(G, p))
        ks.append(len(p))
    best_idx = int(np.argmax(qs))
    best = parts[best_idx]
    best = sorted(best, key=len, reverse=True)
    q_obs = qs[best_idx]

    # stability: pairwise ARI of 100 partitions
    aris = []
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            a = C.partition_labels(parts[i], nodes)
            b = C.partition_labels(parts[j], nodes)
            aris.append(adjusted_rand_score(a, b))
    stability = {
        "n_seeds": 100,
        "best_seed": int(best_idx),
        "community_count_distribution": dict(collections.Counter(ks)),
        "Q_mean": float(np.mean(qs)),
        "Q_sd": float(np.std(qs)),
        "Q_min": float(np.min(qs)),
        "Q_max": float(np.max(qs)),
        "pairwise_ARI_mean": float(np.mean(aris)),
        "pairwise_ARI_min": float(np.min(aris)),
        "pairwise_ARI_max": float(np.max(aris)),
    }

    # ---- GN ----
    gn, q_gn = C.gn_partition(G, max_communities=12)
    gn = sorted(gn, key=len, reverse=True)
    a = C.partition_labels(best, nodes)
    b = C.partition_labels(gn, nodes)
    agree = {
        "ARI": float(adjusted_rand_score(a, b)),
        "NMI": float(normalized_mutual_info_score(a, b)),
        "louvain_Q": float(q_obs),
        "gn_Q": float(q_gn),
        "louvain_k": len(best),
        "gn_k": len(gn),
    }

    # ---- Null modularity (three nulls) ----
    q_unw = nx.community.modularity(G, C.louvain_partition(G, seed=42), weight=None)
    null_a = C.null_modularity(G, n_reps=200, seed=42)  # rewire + shuffle weights
    null_b, null_c = [], []
    for r in range(200):
        H = G.copy()
        try:
            nx.double_edge_swap(H, nswap=5 * H.number_of_edges(),
                                max_tries=100 * max(1, 5 * H.number_of_edges()), seed=r)
        except Exception:
            pass
        p = C.louvain_partition(H, seed=r)
        null_b.append(C.modularity_of(H, p))
        # configuration model, unweighted
        degs = [d for _, d in G.degree()]
        Hc = nx.configuration_model(degs, seed=r)
        Hc = nx.Graph(Hc)
        Hc.remove_edges_from(nx.selfloop_edges(Hc))
        pc = C.louvain_partition(Hc, seed=r, weight=None)
        null_c.append(nx.community.modularity(Hc, pc, weight=None))
    null_a, null_b, null_c = map(np.array, (null_a, null_b, null_c))
    null_summary = {
        "observed_weighted_Q": float(q_obs),
        "observed_unweighted_Q": float(q_unw),
        "null_rewire_shuffle_weights": {
            "mean": float(null_a.mean()), "sd": float(null_a.std()),
            "z": float((q_obs - null_a.mean()) / null_a.std()),
            "p_ge_obs": float((null_a >= q_obs).mean())},
        "null_rewire_keep_weights": {
            "mean": float(null_b.mean()), "sd": float(null_b.std()),
            "z": float((q_obs - null_b.mean()) / null_b.std()),
            "p_ge_obs": float((null_b >= q_obs).mean())},
        "null_configuration_unweighted": {
            "mean": float(null_c.mean()), "sd": float(null_c.std()),
            "z": float((q_unw - null_c.mean()) / null_c.std()),
            "p_ge_obs": float((null_c >= q_unw).mean())},
    }

    # ---- Unweighted topology vs weighted communication ----
    # The unweighted partition asks "who is connected to whom"; the weighted
    # partition asks "where does communication volume sit". They can disagree.
    pu_list, qu = [], []
    for s in range(100):
        p = nx.community.louvain_communities(G, weight=None, seed=s)
        pu_list.append(p)
        qu.append(nx.community.modularity(G, p, weight=None))
    best_u_idx = int(np.argmax(qu))
    best_u = sorted(pu_list[best_u_idx], key=len, reverse=True)
    q_u = qu[best_u_idx]
    null_u = []
    for r in range(100):
        H = C.rewire_degree_preserving(G, seed=r, weight_shuffle=False)
        p = nx.community.louvain_communities(H, weight=None, seed=r)
        null_u.append(nx.community.modularity(H, p, weight=None))
    null_u = np.array(null_u)

    def comm_map(part):
        return {v: i for i, c in enumerate(part) for v in c}

    cm_u = comm_map(best_u)
    cm_w = comm_map(best)
    total_w = sum(d["weight"] for _, _, d in G.edges(data=True))
    cross_u = [(u, v, d["weight"]) for u, v, d in G.edges(data=True)
               if cm_u[u] != cm_u[v]]
    cross_w = [(u, v, d["weight"]) for u, v, d in G.edges(data=True)
               if cm_w[u] != cm_w[v]]
    cross_count_share_u = len(cross_u) / G.number_of_edges()
    cross_weight_share_u = sum(w for _, _, w in cross_u) / total_w
    cross_weight_share_w = sum(w for _, _, w in cross_w) / total_w

    # permutation test: is cross-community communication heavier than chance?
    weights = np.array([d["weight"] for _, _, d in G.edges(data=True)])
    mask_u = np.array([cm_u[u] != cm_u[v] for u, v, _ in G.edges(data=True)])
    rng = np.random.default_rng(42)
    perm = []
    for _ in range(2000):
        w = rng.permutation(weights)
        perm.append(w[mask_u].sum() / w.sum())
    perm = np.array(perm)
    weight_vs_topology = {
        "unweighted_louvain": {
            "k": len(best_u), "Q": float(q_u),
            "sizes": [len(c) for c in best_u],
            "key_actor_community": {f"N{v}": int(cm_u[v]) for v in C.KEY_ACTOR_IDS},
            "null_Q_mean": float(null_u.mean()), "null_Q_sd": float(null_u.std()),
            "z": float((q_u - null_u.mean()) / null_u.std()),
            "p_ge_obs": float((null_u >= q_u).mean()),
        },
        "weighted_louvain": {
            "k": len(best), "Q": float(q_obs),
            "key_actor_community": {f"N{v}": int(cm_w[v]) for v in C.KEY_ACTOR_IDS},
        },
        "cross_community": {
            "unweighted_partition": {
                "cross_edge_count_share": float(cross_count_share_u),
                "cross_weight_share": float(cross_weight_share_u),
                "perm_weight_share_mean": float(perm.mean()),
                "perm_weight_share_sd": float(perm.std()),
                "z": float((cross_weight_share_u - perm.mean()) / perm.std()),
                "p_ge_obs": float((perm >= cross_weight_share_u).mean()),
            },
            "weighted_partition": {
                "cross_edge_count_share": len(cross_w) / G.number_of_edges(),
                "cross_weight_share": float(cross_weight_share_w),
            },
        },
    }
    C.save_json(weight_vs_topology, os.path.join(OUT, "weight_vs_topology.json"))

    # ---- Community table ----
    comm_of = {}
    for i, c in enumerate(best):
        for v in c:
            comm_of[v] = i
    rows = []
    for v in nodes:
        rows.append({"node": v, "label": f"N{v}", "community": comm_of[v],
                     "degree": G.degree(v),
                     "participation": participation_coefficient(G, best, v),
                     "within_z": within_module_z(G, best, v),
                     "is_key_actor": v in C.KEY_ACTOR_IDS})
    cdf = pd.DataFrame(rows)
    cdf.sort_values(["community", "degree"], ascending=[True, False]).to_csv(
        os.path.join(OUT, "louvain_membership.csv"), index=False, encoding="utf-8-sig")

    comm_rows = []
    for i, c in enumerate(best):
        sub = G.subgraph(c)
        comm_rows.append({
            "community": i, "size": len(c),
            "internal_edges": sub.number_of_edges(),
            "density": nx.density(sub) if len(c) > 1 else 0,
            "key_actors": [f"N{v}" for v in sorted(c) if v in C.KEY_ACTOR_IDS],
            "top_degree": [f"N{v}" for v in sorted(c, key=lambda x: -G.degree(x))[:5]],
        })
    pd.DataFrame(comm_rows).to_csv(os.path.join(OUT, "louvain_communities.csv"),
                                   index=False, encoding="utf-8-sig")

    # ---- Overlapping communities: clique percolation ----
    clique_rows = []
    for k in [3, 4, 5]:
        try:
            cc = list(nx.community.k_clique_communities(G, k))
        except Exception:
            cc = []
        mem = collections.Counter()
        for c in cc:
            for v in c:
                mem[v] += 1
        clique_rows.append({
            "k": k, "n_communities": len(cc),
            "sizes": sorted([len(c) for c in cc], reverse=True),
            "n_overlap_nodes": sum(1 for v in mem if mem[v] > 1),
            "max_membership": max(mem.values()) if mem else 0,
            "overlap_nodes": {f"N{v}": mem[v] for v in mem if mem[v] > 1},
            "communities": [[int(v) for v in sorted(c)] for c in cc],
        })
    with open(os.path.join(OUT, "clique_percolation.json"), "w",
              encoding="utf-8") as f:
        json.dump(clique_rows, f, ensure_ascii=False, indent=2)

    # ---- Summary ----
    key_comm = {f"N{v}": int(comm_of[v]) for v in C.KEY_ACTOR_IDS}
    summary = {
        "stability": stability,
        "null_modularity": null_summary,
        "louvain_vs_gn": agree,
        "communities": comm_rows,
        "key_actor_community": key_comm,
        "top_participation": cdf.nlargest(10, "participation")[
            ["label", "community", "degree", "participation", "within_z"]].to_dict(orient="records"),
        "weight_vs_topology": weight_vs_topology,
    }
    C.save_json(summary, os.path.join(OUT, "summary.json"))

    # ---- Figures ----
    pos = nx.spring_layout(G, seed=42, weight="weight", k=0.35)
    fig, ax = plt.subplots(figsize=(9, 8))
    cmap = plt.get_cmap("tab10")
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.18, width=0.5)
    for i, c in enumerate(best):
        nx.draw_networkx_nodes(G, pos, nodelist=list(c), ax=ax,
                               node_size=[60 + 14 * G.degree(v) for v in c],
                               node_color=[cmap(i % 10)], alpha=0.88,
                               edgecolors="white", linewidths=0.5)
    nx.draw_networkx_labels(G, pos,
                            labels={v: f"N{v}" for v in C.KEY_ACTOR_IDS},
                            ax=ax, font_size=10, font_color="#8B1A1A",
                            font_weight="bold")
    ax.set_title("Louvain 社区划分：N1/N3、N12、N87 分属不同组，N76 跨界")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "louvain_network.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(null_a, bins=25, alpha=0.65, label="零模型：同度序列 + 重连")
    ax.axvline(q_obs, color="#C44E52", lw=2.2, label=f"观测 Q={q_obs:.3f}")
    ax.set_xlabel("Louvain 模块度 Q")
    ax.set_ylabel("频数")
    ax.set_title("观测模块度与零模型分布：full 网络并不比随机图更模块化")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "null_modularity.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(cdf.degree, cdf.participation, s=28, c="#4C78A8", alpha=0.75)
    for v in C.KEY_ACTOR_IDS:
        row = cdf[cdf.node == v].iloc[0]
        ax.annotate(f"N{v}", (row.degree, row.participation),
                    textcoords="offset points", xytext=(5, 3), fontsize=9,
                    color="#8B1A1A")
    ax.set_xlabel("度")
    ax.set_ylabel("参与系数 P（跨社区连接程度）")
    ax.set_title("参与系数与度数：N76 是唯一高参与的关键人物")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "participation.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    ax.scatter(cdf.participation, cdf.within_z, s=28, c="#4C78A8", alpha=0.75)
    for v in C.KEY_ACTOR_IDS:
        row = cdf[cdf.node == v].iloc[0]
        ax.annotate(f"N{v}", (row.participation, row.within_z),
                    textcoords="offset points", xytext=(5, 3), fontsize=9,
                    color="#8B1A1A")
    ax.axhline(2.5, color="grey", ls="--", lw=0.8)
    ax.axvline(0.62, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("参与系数 P（跨社区连接程度）")
    ax.set_ylabel("社区内度 z-score（社区内 hub 程度）")
    ax.set_title("Guimerà–Amaral 角色图：N1/N3/N12/N87 是社区内 hub，N76 偏 connector")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "role_scatter.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # Figure: topology vs communication weight across community boundaries
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    labels = ["跨社区边(占边数)", "跨社区通信量(占权重)", "置换零模型(权重占比)"]
    vals = [cross_count_share_u, cross_weight_share_u, perm.mean()]
    errs = [0, 0, perm.std()]
    colors = ["#4C78A8", "#C44E52", "#9E9E9E"]
    ax.bar(range(3), vals, yerr=errs, capsize=4, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.015, f"{v:.1%}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("比例")
    ax.set_title("拓扑上的社区边界 vs 通信量的社区边界：重通信跨组流动")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "cross_community_weights.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    print("Task 2 done.")
    print("Louvain: k=%d, Q=%.3f; seed stability k distribution=%s, ARI=%.3f"
          % (len(best), q_obs, stability["community_count_distribution"],
             stability["pairwise_ARI_mean"]))
    print("GN: k=%d, Q=%.3f; ARI(Louvain,GN)=%.3f"
          % (len(gn), q_gn, agree["ARI"]))
    print("Null Q: mean=%.3f, z=%.2f, p=%.3f"
          % (null_a.mean(), null_summary["null_rewire_shuffle_weights"]["z"],
             null_summary["null_rewire_shuffle_weights"]["p_ge_obs"]))
    print("Key actor communities:", key_comm)
    print("Top participation:", cdf.nlargest(8, "participation")[
        ["label", "participation", "degree"]].to_string(index=False))


if __name__ == "__main__":
    main()
