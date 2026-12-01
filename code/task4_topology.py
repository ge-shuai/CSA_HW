# -*- coding: utf-8 -*-
"""Task 4: is CAVIAR topologically special compared with ordinary social networks?

Baselines:
- three classic small social networks (dolphins, Les Misérables, karate)
- 110-node BFS samples from Facebook and email-Eu-core (dense local neighbourhoods)
- 110-node random induced samples from the same networks (sparse, with isolates)
- degree-preserving rewired null of CAVIAR

The key question is not "is CAVIAR sparse?" (it is, by construction) but
"which structural claims survive a degree-preserving null?".
"""
import os
import sys
import json
import random
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
import common as C

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "caviar")
BASE_DIR = os.path.join(BASE, "data", "baselines")
OUT = os.path.join(BASE, "results", "task4")
FIG = os.path.join(BASE, "figures", "task4")
C.ensure_dir(OUT)
C.ensure_dir(FIG)


def load_dolphins():
    ed = pd.read_csv(os.path.join(BASE_DIR, "dolphins", "edges.csv"))
    ed.columns = [c.strip().lstrip("#").strip() for c in ed.columns]
    G = nx.Graph()
    G.add_edges_from(zip(ed.source, ed.target))
    return G


def metrics(H):
    n, m = H.number_of_nodes(), H.number_of_edges()
    comps = list(nx.connected_components(H)) if n else []
    lcc = max(comps, key=len) if comps else set()
    Hl = H.subgraph(lcc).copy() if lcc else nx.Graph()
    degs = np.array([d for _, d in H.degree()], dtype=float)
    max_deg = float(degs.max()) if len(degs) else 0.0
    deg_cent = float(sum(max_deg - d for d in degs) / ((n - 1) * (n - 2))) if n > 2 else np.nan
    top10 = int(max(1, round(0.10 * n)))
    top10_share = float(np.sort(degs)[-top10:].sum() / degs.sum()) if degs.sum() > 0 else np.nan
    try:
        part = nx.community.louvain_communities(H, weight=None, seed=42)
        q = nx.community.modularity(H, part, weight=None)
        k = len(part)
    except Exception:
        q, k = np.nan, np.nan
    return {
        "n": n, "m": m,
        "density": nx.density(H) if n > 1 else np.nan,
        "avg_degree": 2 * m / n if n else np.nan,
        "max_degree": max_deg,
        "degree_cv": float(degs.std() / degs.mean()) if len(degs) and degs.mean() > 0 else np.nan,
        "top10_degree_share": top10_share,
        "degree_centralization": deg_cent,
        "clustering": nx.average_clustering(H) if n else np.nan,
        "transitivity": nx.transitivity(H) if n else np.nan,
        "assortativity": nx.degree_assortativity_coefficient(H) if m > 1 else np.nan,
        "efficiency_lcc": nx.global_efficiency(Hl) if Hl.number_of_nodes() > 1 else np.nan,
        "avg_path_lcc": nx.average_shortest_path_length(Hl) if Hl.number_of_nodes() > 1 and nx.is_connected(Hl) else np.nan,
        "diameter_lcc": nx.diameter(Hl) if Hl.number_of_nodes() > 1 and nx.is_connected(Hl) else np.nan,
        "lcc_share": len(lcc) / n if n else np.nan,
        "louvain_Q": q, "louvain_k": k,
    }


def summarize(name, rows):
    df = pd.DataFrame(rows)
    out = {"name": name, "n_runs": len(df)}
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        out[c + "_mean"] = float(np.nanmean(df[c])) if c != "n" else float(df[c].mean())
        out[c + "_sd"] = float(np.nanstd(df[c])) if c != "n" else 0.0
        out[c + "_p05"] = float(np.nanpercentile(df[c], 5)) if c != "n" else float(df[c].min())
        out[c + "_p95"] = float(np.nanpercentile(df[c], 95)) if c != "n" else float(df[c].max())
    return out, df


def main():
    cav = C.load_caviar(DATA)
    G = cav["full"]
    obs = metrics(G)

    # ---- small classic social networks ----
    small = {
        "dolphins": load_dolphins(),
        "lesmis": nx.les_miserables_graph(),
        "karate": nx.karate_club_graph(),
    }
    small_rows = []
    for name, H in small.items():
        row = metrics(H)
        row["name"] = name
        small_rows.append(row)
    pd.DataFrame(small_rows).to_csv(os.path.join(OUT, "small_social_networks.csv"),
                                    index=False, encoding="utf-8-sig")

    # ---- 110-node samples from Facebook / Email ----
    fb = C.read_snap_edgelist(os.path.join(BASE_DIR, "facebook_combined.txt"))
    em = C.read_snap_edgelist(os.path.join(BASE_DIR, "email-Eu-core.txt"))
    sample_rows = []
    for name, H in [("facebook", fb), ("email", em)]:
        # BFS samples: connected local neighbourhoods
        rows = []
        for s in range(100):
            sub = C.bfs_sample(H, 110, seed=s)
            row = metrics(sub)
            row["network"] = name
            row["sample"] = "bfs"
            rows.append(row)
        sample_rows.extend(rows)
        # random induced samples: sparse, may have isolates
        nodes = list(H.nodes)
        rng = random.Random(0)
        rows = []
        for s in range(100):
            samp = rng.sample(nodes, 110)
            sub = H.subgraph(samp).copy()
            row = metrics(sub)
            row["network"] = name
            row["sample"] = "random"
            rows.append(row)
        sample_rows.extend(rows)
    sample_df = pd.DataFrame(sample_rows)
    sample_df.to_csv(os.path.join(OUT, "social_samples_raw.csv"),
                     index=False, encoding="utf-8-sig")

    sample_summary = []
    for (name, kind), sub in sample_df.groupby(["network", "sample"]):
        s, _ = summarize(f"{name}_{kind}", sub)
        sample_summary.append(s)
    pd.DataFrame(sample_summary).to_csv(
        os.path.join(OUT, "social_samples_summary.csv"), index=False,
        encoding="utf-8-sig")

    # ---- degree-preserving null of CAVIAR ----
    null_rows = []
    for r in range(200):
        H = C.rewire_degree_preserving(G, seed=r, weight_shuffle=False)
        row = metrics(H)
        null_rows.append(row)
    null_df = pd.DataFrame(null_rows)
    null_df.to_csv(os.path.join(OUT, "caviar_null_raw.csv"), index=False,
                   encoding="utf-8-sig")
    null_summary, _ = summarize("caviar_null", null_df)
    pd.DataFrame([null_summary]).to_csv(os.path.join(OUT, "caviar_null_summary.csv"),
                                        index=False, encoding="utf-8-sig")

    # ---- CAVIAR vs null z-scores ----
    zrows = []
    # Only metrics that are not fixed by the degree sequence are testable.
    for c in ["clustering", "transitivity", "assortativity", "efficiency_lcc",
              "avg_path_lcc", "louvain_Q"]:
        vals = null_df[c].values
        m, sd = np.nanmean(vals), np.nanstd(vals)
        z = (obs[c] - m) / sd if sd > 0 else np.nan
        zrows.append({"metric": c, "observed": obs[c], "null_mean": m,
                      "null_sd": sd, "z": z,
                      "p_ge_obs": float(np.mean(vals >= obs[c]))})
    zdf = pd.DataFrame(zrows)
    zdf.to_csv(os.path.join(OUT, "caviar_vs_null.csv"), index=False,
               encoding="utf-8-sig")

    # ---- CAVIAR percentile among social samples ----
    perc_rows = []
    for (name, kind), sub in sample_df.groupby(["network", "sample"]):
        for c in ["density", "clustering", "transitivity", "assortativity",
                  "degree_centralization", "efficiency_lcc", "avg_path_lcc",
                  "louvain_Q"]:
            vals = sub[c].dropna().values
            if len(vals):
                perc_rows.append({
                    "baseline": f"{name}_{kind}", "metric": c,
                    "caviar": obs[c],
                    "baseline_median": float(np.median(vals)),
                    "caviar_percentile": float(np.mean(vals < obs[c]) * 100),
                })
    pd.DataFrame(perc_rows).to_csv(os.path.join(OUT, "caviar_percentile.csv"),
                                   index=False, encoding="utf-8-sig")

    # ---- summary json ----
    summary = {
        "caviar": obs,
        "null": null_summary,
        "z_scores": zdf.to_dict(orient="records"),
        "key_interpretation": {
            "density": "CAVIAR 远比普通社交网络的局部样本稀疏",
            "clustering": "聚类系数落在普通社交网络范围内，并非异常低；相对同度序列零模型略高",
            "assortativity": "强异配，但零模型也给出相近的异配值，说明主要由度序列驱动",
            "efficiency": "在极低密度下仍保持较短路径；但零模型的效率几乎相同，说明主要来自 hub 结构",
            "centralization": "度中心化极高，N1 是绝对 hub",
        },
    }
    C.save_json(summary, os.path.join(OUT, "summary.json"))

    # ---- figures ----
    # 1) clustering vs average degree
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(obs["avg_degree"], obs["clustering"], s=140, marker="*",
               color="#C44E52", label="CAVIAR", zorder=5)
    for name, H in small.items():
        mm = metrics(H)
        ax.scatter(mm["avg_degree"], mm["clustering"], s=50, label=name)
    for (name, kind), sub in sample_df.groupby(["network", "sample"]):
        ax.scatter(sub.avg_degree.mean(), sub.clustering.mean(), s=60,
                   marker="s" if kind == "bfs" else "^",
                   label=f"{name}-{kind}")
    ax.set_xlabel("平均度")
    ax.set_ylabel("平均聚类系数")
    ax.set_title("聚类系数 vs 平均度：CAVIAR 处在低度、中等聚类的区间")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "clustering_vs_degree.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 2) assortativity bars
    fig, ax = plt.subplots(figsize=(9, 5))
    labels, vals, errs = ["CAVIAR"], [obs["assortativity"]], [0]
    for name, H in small.items():
        mm = metrics(H)
        labels.append(name); vals.append(mm["assortativity"]); errs.append(0)
    for (name, kind), sub in sample_df.groupby(["network", "sample"]):
        labels.append(f"{name}-{kind}")
        vals.append(sub.assortativity.mean())
        errs.append(sub.assortativity.std())
    labels.append("CAVIAR-null")
    vals.append(null_summary["assortativity_mean"])
    errs.append(null_summary["assortativity_sd"])
    ax.bar(range(len(labels)), vals, yerr=errs, capsize=3,
           color=["#C44E52"] + ["#4C78A8"] * (len(labels) - 2) + ["#54A24B"])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("度同配系数")
    ax.set_title("度同配性：CAVIAR 强异配，但零模型同样强异配")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "assortativity.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 3) z-scores vs null
    fig, ax = plt.subplots(figsize=(9, 4.8))
    zsub = zdf[zdf.metric.isin(["clustering", "transitivity", "assortativity",
                                "efficiency_lcc", "avg_path_lcc",
                                "degree_centralization", "louvain_Q"])]
    colors = ["#C44E52" if v > 2 or v < -2 else "#4C78A8" for v in zsub.z]
    ax.bar(range(len(zsub)), zsub.z, color=colors)
    ax.set_xticks(range(len(zsub)))
    metric_labels = {"clustering": "聚类系数", "transitivity": "传递性",
                     "assortativity": "同配性", "efficiency_lcc": "LCC 效率",
                     "avg_path_lcc": "LCC 平均路径", "louvain_Q": "无权模块度 Q"}
    ax.set_xticklabels([metric_labels.get(m, m) for m in zsub.metric],
                       rotation=30, ha="right")
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(2, color="grey", ls="--", lw=0.8)
    ax.axhline(-2, color="grey", ls="--", lw=0.8)
    ax.set_ylabel("z-score（观测 vs 同度序列零模型）")
    ax.set_title("CAVIAR 相对同度序列零模型：聚类与无权模块度显著偏高，同配性/效率/路径不显著")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "null_zscores.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 4) efficiency vs density
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(obs["density"], obs["efficiency_lcc"], s=140, marker="*",
               color="#C44E52", label="CAVIAR", zorder=5)
    for name, H in small.items():
        mm = metrics(H)
        ax.scatter(mm["density"], mm["efficiency_lcc"], s=50, label=name)
    for (name, kind), sub in sample_df.groupby(["network", "sample"]):
        ax.scatter(sub.density.mean(), sub.efficiency_lcc.mean(), s=60,
                   marker="s" if kind == "bfs" else "^",
                   label=f"{name}-{kind}")
    ax.scatter(null_summary["density_mean"], null_summary["efficiency_lcc_mean"],
               s=80, marker="X", color="#54A24B", label="CAVIAR-null")
    ax.set_xlabel("密度")
    ax.set_ylabel("LCC 上的全局效率")
    ax.set_title("效率 vs 密度：CAVIAR 用极少边达到较高效率")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "efficiency_vs_density.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 5) degree CCDF
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name, H, color in [("CAVIAR", G, "#C44E52"),
                           ("facebook-bfs", C.bfs_sample(fb, 110, seed=0), "#4C78A8"),
                           ("email-bfs", C.bfs_sample(em, 110, seed=0), "#54A24B")]:
        degs = np.array([d for _, d in H.degree()])
        vals = np.sort(degs)[::-1]
        ccdf = np.arange(1, len(vals) + 1) / len(vals)
        ax.plot(vals, ccdf, marker="o", ms=3, lw=1.3, label=name, color=color)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("度 k")
    ax.set_ylabel("P(K ≥ k)")
    ax.set_title("度分布 CCDF：CAVIAR 有一个极端 hub，尾部更重")
    ax.grid(alpha=0.25, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "degree_ccdf.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    print("Task 4 done.")
    print(pd.DataFrame([obs]).T.to_string())
    print("\nCAVIAR vs null z:")
    print(zdf[["metric", "observed", "null_mean", "z", "p_ge_obs"]].round(3).to_string(index=False))
    print("\nSmall social networks:")
    print(pd.DataFrame(small_rows)[["name", "n", "m", "density", "clustering",
                                    "assortativity", "avg_path_lcc"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
