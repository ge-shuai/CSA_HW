# -*- coding: utf-8 -*-
"""Task 1: key-node identification with multiple centrality measures.

Question: which centrality best locates the known key actors?
Data: CAVIAR full undirected weighted network (110 nodes, 205 edges).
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
OUT = os.path.join(BASE, "results", "task1")
FIG = os.path.join(BASE, "figures", "task1")
C.ensure_dir(OUT)
C.ensure_dir(FIG)

METRICS = ["degree", "strength", "degree_cent", "betweenness", "betweenness_w",
           "closeness", "closeness_w", "eigenvector", "pagerank", "kcore",
           "h_index"]
LABELS = {
    "degree": "度", "strength": "强度", "degree_cent": "度中心性",
    "betweenness": "介数", "betweenness_w": "加权介数",
    "closeness": "接近度", "closeness_w": "加权接近度",
    "eigenvector": "特征向量", "pagerank": "PageRank",
    "kcore": "K-core", "h_index": "H-index",
}


def main():
    cav = C.load_caviar(DATA)
    G = cav["full"]
    df = C.centrality_table(G)
    df.to_csv(os.path.join(OUT, "centrality_full.csv"), index=False, encoding="utf-8-sig")

    # Rank correlations
    rho = C.rank_corr(df, METRICS)
    rho.to_csv(os.path.join(OUT, "rank_corr.csv"), encoding="utf-8-sig")

    # Top-k overlaps
    for k in [5, 10, 20]:
        ov = C.topk_overlap(df, METRICS, k=k)
        ov.to_csv(os.path.join(OUT, f"topk_overlap_k{k}.csv"), encoding="utf-8-sig")

    # Known key actors: ranks and recovery curves
    key_df = df[df.is_key_actor].copy()
    key_cols = ["node", "label", "degree", "strength", "betweenness",
                "betweenness_w", "eigenvector", "pagerank", "kcore"] + \
               [m + "_rank" for m in METRICS]
    key_df[key_cols].to_csv(os.path.join(OUT, "key_actor_ranks.csv"),
                            index=False, encoding="utf-8-sig")

    recalls = []
    for m in METRICS:
        order = df.sort_values([m, "node"], ascending=[False, True])["node"].tolist()
        for k in range(1, 31):
            hits = len(set(order[:k]) & set(C.KEY_ACTOR_IDS))
            recalls.append({"metric": m, "k": k, "hits": hits, "recall": hits / 5.0})
    pd.DataFrame(recalls).to_csv(os.path.join(OUT, "recall_at_k.csv"),
                                 index=False, encoding="utf-8-sig")

    # Simple consensus ranking: average normalized rank (Borda-like)
    rank_cols = [m + "_rank" for m in METRICS]
    df["mean_rank"] = df[rank_cols].mean(axis=1)
    df["consensus_rank"] = df["mean_rank"].rank(method="min").astype(int)
    cons = df.sort_values("consensus_rank")[
        ["consensus_rank", "label", "mean_rank", "degree", "betweenness",
         "pagerank", "is_key_actor"]
    ].head(15)
    cons.to_csv(os.path.join(OUT, "consensus_top15.csv"), index=False,
                encoding="utf-8-sig")

    # Summary numbers
    top5 = {m: set(df.nlargest(5, m)["node"]) for m in METRICS}
    summary = {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "key_actors": C.KEY_ACTORS,
        "top5_sets": {m: sorted(top5[m]) for m in METRICS},
        "top5_exact_match": {m: top5[m] == set(C.KEY_ACTOR_IDS) for m in METRICS},
        "key_actor_ranks": key_df.set_index("node")[
            [m + "_rank" for m in METRICS]].to_dict(orient="index"),
        "mean_spearman": float(rho.values[np.triu_indices_from(rho.values, 1)].mean()),
        "min_spearman": float(rho.values[np.triu_indices_from(rho.values, 1)].min()),
        "max_spearman": float(rho.values[np.triu_indices_from(rho.values, 1)].max()),
        "top5_jaccard_mean": float(
            C.topk_overlap(df, METRICS, 5).values[
                np.triu_indices(len(METRICS), 1)].mean()),
        "n1": {
            "degree": int(df.loc[df.node == 1, "degree"].iloc[0]),
            "strength": float(df.loc[df.node == 1, "strength"].iloc[0]),
            "betweenness": float(df.loc[df.node == 1, "betweenness"].iloc[0]),
            "pagerank": float(df.loc[df.node == 1, "pagerank"].iloc[0]),
        },
        "degree_sum": int(df["degree"].sum()),
        "n1_degree_share": float(df.loc[df.node == 1, "degree"].iloc[0] / df["degree"].sum()),
    }
    C.save_json(summary, os.path.join(OUT, "summary.json"))

    # ---------------- figures ----------------
    # 1) network with node size ~ degree, key actors labeled
    pos = nx.spring_layout(G, seed=42, weight="weight", k=0.35)
    fig, ax = plt.subplots(figsize=(9, 8))
    deg = dict(G.degree())
    sizes = [40 + 22 * deg[v] for v in G.nodes]
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.18, width=0.5)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes,
                           node_color="#7FA8C9", edgecolors="white",
                           linewidths=0.5, alpha=0.9)
    labels = {v: f"N{v}" for v in C.KEY_ACTOR_IDS}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=10,
                            font_weight="bold", font_color="#8B1A1A")
    ax.set_title("CAVIAR 全网络：节点大小 ~ 度数，红色标注 5 名已知关键人物")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "network_degree.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 2) rank correlation heatmap
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(rho.values, cmap="RdBu_r", vmin=-0.2, vmax=1.0)
    ax.set_xticks(range(len(METRICS)))
    ax.set_xticklabels([LABELS[m] for m in METRICS], rotation=45, ha="right")
    ax.set_yticks(range(len(METRICS)))
    ax.set_yticklabels([LABELS[m] for m in METRICS])
    for i in range(len(METRICS)):
        for j in range(len(METRICS)):
            ax.text(j, i, f"{rho.values[i,j]:.2f}", ha="center", va="center",
                    fontsize=8, color="black")
    ax.set_title("中心性排名的 Spearman 相关（full 网络）")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "rank_corr_heatmap.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 3) key actor rank heatmap
    key_order = C.KEY_ACTOR_IDS
    mat = np.array([[int(df.loc[df.node == v, m + "_rank"].iloc[0])
                     for m in METRICS] for v in key_order])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(mat, cmap="YlOrRd_r", aspect="auto")
    ax.set_xticks(range(len(METRICS)))
    ax.set_xticklabels([LABELS[m] for m in METRICS], rotation=45, ha="right")
    ax.set_yticks(range(len(key_order)))
    ax.set_yticklabels([f"N{v}" for v in key_order])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center",
                    fontsize=9)
    ax.set_title("5 名已知关键人物在各中心性指标下的排名（越小越靠前）")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "key_actor_ranks.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 4) recall@k curves
    rdf = pd.DataFrame(recalls)
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in METRICS:
        sub = rdf[rdf.metric == m]
        ax.plot(sub.k, sub.recall, marker="o", ms=3, lw=1.2, label=LABELS[m])
    ax.set_xlabel("取前 k 名")
    ax.set_ylabel("5 名已知关键人物被找回的比例")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0, 22)
    ax.axhline(1.0, color="grey", ls="--", lw=0.8)
    ax.set_title("Recall@k：不同中心性指标找回已知关键人物的速度")
    ax.legend(ncol=2, fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "recall_at_k.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 5) degree vs betweenness scatter
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(df.degree, df.betweenness, s=30, c="#4C78A8", alpha=0.75)
    for v in C.KEY_ACTOR_IDS + [41, 37, 89, 83]:
        row = df[df.node == v].iloc[0]
        ax.annotate(f"N{v}", (row.degree, row.betweenness),
                    textcoords="offset points", xytext=(5, 3), fontsize=9,
                    color="#8B1A1A" if v in C.KEY_ACTOR_IDS else "#444444")
    ax.set_xscale("symlog")
    ax.set_xlabel("度（对数刻度）")
    ax.set_ylabel("介数中心性")
    ax.set_title("度与介数：N1 同时是最大 hub 和最大 broker")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "degree_vs_betweenness.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    print("Task 1 done.")
    print(cons.to_string(index=False))
    print("\nTop-5 exact match:", summary["top5_exact_match"])
    print("Mean Spearman:", round(summary["mean_spearman"], 3),
          "min:", round(summary["min_spearman"], 3))
    print("N1 degree share:", round(summary["n1_degree_share"], 3))


if __name__ == "__main__":
    main()
