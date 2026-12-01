# -*- coding: utf-8 -*-
"""Task 6 + Q1: temporal evolution, de-centralization, and modularization.

Main question (Q1): does CAVIAR move from a hub-dominated network to a more
modular / compartmentalized one under sustained "seize and wait" disruption?

Outputs:
- per-phase structural metrics, key-actor trajectories, community separation,
  modularity against degree-preserving nulls, turnover, and trend tests.
- figures for the report.
"""
import os
import sys
import json
import collections
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, mannwhitneyu

sys.path.insert(0, os.path.dirname(__file__))
import common as C

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "caviar")
OUT = os.path.join(BASE, "results", "task6")
FIG = os.path.join(BASE, "figures", "task6")
C.ensure_dir(OUT)
C.ensure_dir(FIG)

ACTORS = [1, 3, 12, 41, 76, 87]
N_SEEDS = 100
N_NULL = 100


def freeman_centralization(G, values):
    n = len(values)
    if n <= 2:
        return np.nan
    m = max(values.values()) if values else 0
    return sum(m - v for v in values.values()) / ((n - 1) * (n - 2))


def spearman_perm(x, y, n_perm=10000, seed=42):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return {"rho": None, "p_asym": None, "p_perm": None,
                "n_valid": int(len(x)),
                "note": "too few valid points or constant series"}
    rho, p_asym = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        r, _ = spearmanr(x, yp)
        if abs(r) >= abs(rho):
            count += 1
    return {"rho": float(rho), "p_asym": float(p_asym),
            "p_perm": float((count + 1) / (n_perm + 1)),
            "n_valid": int(len(x))}


def pair_same_prob(partitions, a, b):
    vals = []
    for part in partitions:
        cm = {v: i for i, c in enumerate(part) for v in c}
        if a in cm and b in cm:
            vals.append(cm[a] == cm[b])
    return float(np.mean(vals)) if vals else np.nan


def main():
    cav = C.load_caviar(DATA)
    phases = cav["phase"]
    full = cav["full"]
    agg_btw = nx.betweenness_centrality(full, normalized=True)
    agg_top5 = set(sorted(full.nodes, key=lambda v: -agg_btw[v])[:5])

    rows = []
    traj_rows = []
    comm_rows = []
    best_partitions = {}
    turnover_rows = []

    prev_nodes, prev_edges = None, None
    for p in range(1, 12):
        H = phases[f"phase{p}"]
        n, m = H.number_of_nodes(), H.number_of_edges()
        deg = dict(H.degree())
        btw = nx.betweenness_centrality(H, normalized=True)
        shares = np.array(list(btw.values()), dtype=float)
        shares = shares / shares.sum() if shares.sum() > 0 else shares
        hhi = float((shares ** 2).sum()) if len(shares) else np.nan
        top3 = float(np.sort(shares)[-3:].sum()) if len(shares) >= 3 else np.nan
        n1_share = float(shares[list(H.nodes).index(1)]) if 1 in H else np.nan

        # ---- Louvain: weighted and unweighted, multi-seed ----
        parts_w, qw, kw = [], [], []
        parts_u, qu, ku = [], [], []
        for s in range(N_SEEDS):
            pw = nx.community.louvain_communities(H, weight="weight", seed=s)
            parts_w.append(pw)
            qw.append(nx.community.modularity(H, pw, weight="weight"))
            kw.append(len(pw))
            pu = nx.community.louvain_communities(H, weight=None, seed=s)
            parts_u.append(pu)
            qu.append(nx.community.modularity(H, pu, weight=None))
            ku.append(len(pu))
        best_w_idx = int(np.argmax(qw))
        best_partitions[p] = sorted(parts_w[best_w_idx], key=len, reverse=True)
        qw_obs, qu_obs = float(np.max(qw)), float(np.max(qu))
        kw_mode = collections.Counter(kw).most_common(1)[0][0]
        ku_mode = collections.Counter(ku).most_common(1)[0][0]

        # ---- degree-preserving nulls ----
        null_qw, null_qu = [], []
        for r in range(N_NULL):
            Hn = C.rewire_degree_preserving(H, seed=1000 + r)  # shuffle weights
            pw = nx.community.louvain_communities(Hn, weight="weight", seed=r)
            null_qw.append(nx.community.modularity(Hn, pw, weight="weight"))
            Hu = C.rewire_degree_preserving(H, seed=2000 + r, weight_shuffle=False)
            pu = nx.community.louvain_communities(Hu, weight=None, seed=r)
            null_qu.append(nx.community.modularity(Hu, pu, weight=None))
        null_qw, null_qu = np.array(null_qw), np.array(null_qu)
        z_qw = (qw_obs - null_qw.mean()) / null_qw.std() if null_qw.std() > 0 else np.nan
        z_qu = (qu_obs - null_qu.mean()) / null_qu.std() if null_qu.std() > 0 else np.nan
        p_qw = float((null_qw >= qw_obs).mean())
        p_qu = float((null_qu >= qu_obs).mean())

        # ---- community separation probabilities ----
        pair_probs = {
            f"P_{a}_{b}_same": pair_same_prob(parts_w, a, b)
            for a, b in [(1, 12), (1, 3), (12, 3), (1, 87), (12, 87), (3, 41)]
        }

        # ---- turnover ----
        cur_nodes = set(H.nodes)
        cur_edges = {frozenset(e) for e in H.edges}
        if prev_nodes is None:
            new_nodes = np.nan
            retained = np.nan
            edge_jacc = np.nan
            edge_surv = np.nan
            node_surv = np.nan
        else:
            new_nodes = len(cur_nodes - prev_nodes)
            retained = len(cur_nodes & prev_nodes)
            edge_jacc = (len(cur_edges & prev_edges) /
                         len(cur_edges | prev_edges)) if (cur_edges | prev_edges) else np.nan
            edge_surv = (len(cur_edges & prev_edges) / len(prev_edges)) if prev_edges else np.nan
            node_surv = (len(cur_nodes & prev_nodes) / len(prev_nodes)) if prev_nodes else np.nan
        turnover_rows.append({"phase": p, "new_nodes": new_nodes,
                              "retained_nodes": retained,
                              "node_survival": node_surv,
                              "edge_jaccard": edge_jacc,
                              "edge_survival": edge_surv})
        prev_nodes, prev_edges = cur_nodes, cur_edges

        # ---- aggregate top-5 vs phase top-5 ----
        phase_top5 = set(sorted(H.nodes, key=lambda v: -btw[v])[:5])
        agg_present = agg_top5 & set(H.nodes)
        overlap_count = len(phase_top5 & agg_present)

        row = {
            "phase": p, "n": n, "m": m,
            "components": nx.number_connected_components(H),
            "lcc_frac": C.lcc_fraction(H, n),
            "density": nx.density(H) if n > 1 else np.nan,
            "avg_degree": 2 * m / n if n else np.nan,
            "clustering": nx.average_clustering(H) if n else np.nan,
            "assortativity": nx.degree_assortativity_coefficient(H) if m > 1 else np.nan,
            "efficiency": nx.global_efficiency(H) if n > 1 else np.nan,
            "deg_centralization": freeman_centralization(H, deg),
            "btw_centralization": freeman_centralization(H, btw),
            "n1_btw": btw.get(1, np.nan),
            "n1_share": n1_share,
            "btw_hhi": hhi, "btw_top3_share": top3,
            "Qw_obs": qw_obs, "Qw_null_mean": float(null_qw.mean()),
            "Qw_null_sd": float(null_qw.std()), "Qw_z": float(z_qw),
            "Qw_p": p_qw, "kw_mode": kw_mode,
            "Qu_obs": qu_obs, "Qu_null_mean": float(null_qu.mean()),
            "Qu_null_sd": float(null_qu.std()), "Qu_z": float(z_qu),
            "Qu_p": p_qu, "ku_mode": ku_mode,
            "agg_top5_overlap": overlap_count,
            "agg_top5_present": len(agg_present),
        }
        row.update(pair_probs)
        rows.append(row)

        # ---- key actor trajectories ----
        pr = nx.pagerank(H, weight="weight")
        sdeg = dict(H.degree(weight="weight"))
        for v in ACTORS:
            if v in H:
                traj_rows.append({
                    "phase": p, "node": v, "label": f"N{v}",
                    "present": 1, "degree": H.degree(v),
                    "strength": sdeg[v], "betweenness": btw.get(v, 0),
                    "betweenness_share": (btw.get(v, 0) / sum(btw.values())) if sum(btw.values()) > 0 else np.nan,
                    "pagerank": pr.get(v, np.nan),
                })
            else:
                traj_rows.append({"phase": p, "node": v, "label": f"N{v}",
                                  "present": 0, "degree": 0, "strength": 0,
                                  "betweenness": 0, "betweenness_share": 0,
                                  "pagerank": 0})

        # ---- community assignment (best weighted partition) ----
        for ci, c in enumerate(best_partitions[p]):
            for v in c:
                comm_rows.append({"phase": p, "community": ci, "node": v,
                                  "label": f"N{v}", "size": len(c)})

    df = pd.DataFrame(rows)
    traj = pd.DataFrame(traj_rows)
    turnover = pd.DataFrame(turnover_rows)
    comms = pd.DataFrame(comm_rows)

    df.to_csv(os.path.join(OUT, "phase_stats.csv"), index=False, encoding="utf-8-sig")
    traj.to_csv(os.path.join(OUT, "key_actor_trajectories.csv"), index=False,
                encoding="utf-8-sig")
    turnover.to_csv(os.path.join(OUT, "turnover.csv"), index=False,
                    encoding="utf-8-sig")
    comms.to_csv(os.path.join(OUT, "community_assignments_weighted.csv"),
                 index=False, encoding="utf-8-sig")

    # ---- trend tests ----
    trends = {}
    for c in ["deg_centralization", "n1_share", "btw_hhi", "btw_top3_share",
              "Qw_obs", "Qu_obs", "Qw_z", "Qu_z", "components",
              "P_1_12_same", "P_1_3_same", "P_12_3_same"]:
        trends[c] = spearman_perm(df.phase.values, df[c].values)
    # early vs late (phases 1-5 vs 7-11)
    early = df[df.phase <= 5]
    late = df[df.phase >= 7]
    early_late = {}
    for c in ["deg_centralization", "n1_share", "Qw_obs", "Qu_obs", "Qw_z", "Qu_z"]:
        stat, p = mannwhitneyu(early[c], late[c], alternative="two-sided")
        early_late[c] = {"early_mean": float(early[c].mean()),
                         "late_mean": float(late[c].mean()),
                         "U": float(stat), "p": float(p)}

    # ---- Q1 summary numbers ----
    def row_of(phase):
        return df[df.phase == phase].iloc[0].to_dict()

    q1 = {
        "deg_centralization": {"phase1": row_of(1)["deg_centralization"],
                               "phase11": row_of(11)["deg_centralization"],
                               "trend": trends["deg_centralization"]},
        "n1_share": {"phase1": row_of(1)["n1_share"],
                     "phase9": row_of(9)["n1_share"],
                     "phase11": row_of(11)["n1_share"],
                     "trend": trends["n1_share"]},
        "btw_hhi": {"phase1": row_of(1)["btw_hhi"],
                    "phase11": row_of(11)["btw_hhi"],
                    "trend": trends["btw_hhi"]},
        "modularity_weighted": {"phase1_Q": row_of(1)["Qw_obs"],
                                "phase1_z": row_of(1)["Qw_z"],
                                "phase11_Q": row_of(11)["Qw_obs"],
                                "phase11_z": row_of(11)["Qw_z"],
                                "trend_Q": trends["Qw_obs"],
                                "trend_z": trends["Qw_z"]},
        "modularity_unweighted": {"phase1_Q": row_of(1)["Qu_obs"],
                                  "phase1_z": row_of(1)["Qu_z"],
                                  "phase11_Q": row_of(11)["Qu_obs"],
                                  "phase11_z": row_of(11)["Qu_z"],
                                  "trend_Q": trends["Qu_obs"],
                                  "trend_z": trends["Qu_z"]},
        "N1_N12_separation": {"P_same_phase2": row_of(2).get("P_1_12_same"),
                              "P_same_phase9": row_of(9).get("P_1_12_same"),
                              "P_same_phase11": row_of(11).get("P_1_12_same"),
                              "trend": trends["P_1_12_same"]},
        "N3_collapse": {"phase9_degree": row_of(9)["n"],  # placeholder replaced below
                        },
        "N41_rise": {},
        "phase10_components": {},
        "early_late": early_late,
        "trends": trends,
    }
    t3 = traj[traj.node == 3].set_index("phase")
    t41 = traj[traj.node == 41].set_index("phase")
    q1["N3_collapse"] = {
        "phase8_degree": int(t3.loc[8, "degree"]),
        "phase9_degree": int(t3.loc[9, "degree"]),
        "phase9_betweenness": float(t3.loc[9, "betweenness"]),
        "phase10_degree": int(t3.loc[10, "degree"]),
        "phase11_degree": int(t3.loc[11, "degree"]),
        "phase11_neighbors": sorted(phases["phase11"].neighbors(3)),
    }
    q1["N41_rise"] = {
        "first_present_phase": int(t41[t41.present == 1].index.min()),
        "phase9_degree": int(t41.loc[9, "degree"]),
        "phase10_degree": int(t41.loc[10, "degree"]),
        "phase11_degree": int(t41.loc[11, "degree"]),
        "phase11_betweenness": float(t41.loc[11, "betweenness"]),
    }
    comp10 = sorted(nx.connected_components(phases["phase10"]), key=len, reverse=True)
    q1["phase10_components"] = {
        "sizes": [len(c) for c in comp10],
        "components": [sorted(int(v) for v in c) for c in comp10],
        "note": "N12 所在的 9 人分量与主分量断开；phase11 重新连上",
    }
    q1["N3_N12_same_note"] = (
        "在加权 Louvain 中，N3 与 N12 在两者都出现的阶段几乎总是同组"
        "（P=1.0）；N3 的‘N1 副手’角色在加权社区划分中并不明显。")
    C.save_json(q1, os.path.join(OUT, "q1_summary.json"))

    # ---- figures ----
    # 1) key actor betweenness trajectories
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = {1: "#C44E52", 3: "#F58518", 12: "#4C78A8", 41: "#54A24B",
              76: "#B279A2", 87: "#9E9E9E"}
    for v in ACTORS:
        sub = traj[traj.node == v]
        ax.plot(sub.phase, sub.betweenness, marker="o", ms=4, lw=1.8,
                label=f"N{v}", color=colors[v])
    ax.set_xlabel("阶段")
    ax.set_ylabel("介数中心性（phase 内归一化）")
    ax.set_title("关键人物的介数轨迹：N1 下降、N3 崩溃、N41 在 phase 11 崛起")
    ax.annotate("N3: 0.576→0", xy=(10, 0.0), xytext=(8.0, 0.04),
                arrowprops=dict(arrowstyle="->", color="#F58518"), color="#F58518",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
    ax.annotate("N41: phase 11 第一 broker", xy=(11, 0.554),
                xytext=(8.0, 0.62), arrowprops=dict(arrowstyle="->", color="#54A24B"),
                color="#54A24B",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
    ax.set_xticks(range(1, 12))
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "key_actor_betweenness.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 2) centralization trend
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(df.phase, df.deg_centralization, marker="o", lw=2,
            label="度中心化", color="#C44E52")
    ax.plot(df.phase, df.n1_share, marker="s", lw=2,
            label="N1 介数份额", color="#4C78A8")
    ax.plot(df.phase, df.btw_hhi, marker="^", lw=2,
            label="介数 HHI", color="#54A24B")
    ax.set_xlabel("阶段")
    ax.set_ylabel("0–1")
    ax.set_title("去中心化：度中心化 0.79→0.25，N1 介数份额 76%→21%")
    ax.set_xticks(range(1, 12))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "centralization_trend.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 3) modularity + null z
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.plot(df.phase, df.Qw_obs, marker="o", lw=2, label="加权 Q（观测）",
            color="#4C78A8")
    ax.plot(df.phase, df.Qw_null_mean, ls="--", lw=1.5, label="加权 Q（零模型均值）",
            color="#4C78A8", alpha=0.7)
    ax.plot(df.phase, df.Qu_obs, marker="s", lw=2, label="无权 Q（观测）",
            color="#C44E52")
    ax.plot(df.phase, df.Qu_null_mean, ls="--", lw=1.5, label="无权 Q（零模型均值）",
            color="#C44E52", alpha=0.7)
    ax.set_xlabel("阶段")
    ax.set_ylabel("Louvain 模块度 Q")
    ax.set_title("模块度上升，但加权与无权不同步")
    ax.set_xticks(range(1, 12))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.bar(df.phase - 0.2, df.Qw_z, width=0.4, label="加权 Q 的 z", color="#4C78A8")
    ax.bar(df.phase + 0.2, df.Qu_z, width=0.4, label="无权 Q 的 z", color="#C44E52")
    ax.axhline(2, color="grey", ls="--", lw=0.8)
    ax.axhline(-2, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("阶段")
    ax.set_ylabel("z-score（vs 同度序列零模型）")
    ax.set_title("只有后期阶段显著高于零模型")
    ax.set_xticks(range(1, 12))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "modularity_trend.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 4) phase snapshots
    pos = nx.spring_layout(full, seed=42, weight="weight", k=0.35)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    cmap = plt.get_cmap("tab10")
    for ax, p in zip(axes.ravel(), [1, 5, 9, 11]):
        H = phases[f"phase{p}"]
        part = best_partitions[p]
        nodes_h = list(H.nodes)
        nx.draw_networkx_edges(H, pos, ax=ax, alpha=0.2, width=0.7)
        for i, c in enumerate(part):
            nx.draw_networkx_nodes(H, pos, nodelist=list(c), ax=ax,
                                   node_size=[80 + 16 * H.degree(v) for v in c],
                                   node_color=[cmap(i % 10)], alpha=0.9,
                                   edgecolors="white", linewidths=0.5)
        nx.draw_networkx_labels(H, pos,
                                labels={v: f"N{v}" for v in ACTORS if v in H},
                                ax=ax, font_size=9, font_color="black",
                                font_weight="bold",
                                bbox=dict(facecolor="white", alpha=0.65,
                                          edgecolor="none", pad=0.5))
        ax.set_title(f"phase {p}: n={H.number_of_nodes()}, m={H.number_of_edges()}, "
                     f"Q={df[df.phase==p].Qw_obs.iloc[0]:.2f}")
        ax.axis("off")
    fig.suptitle("CAVIAR 的阶段快照：从 N1 为中心的星状结构，到多社区并存", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "phase_snapshots.png"), dpi=200,
                bbox_inches="tight")
    plt.close(fig)

    # 5) community separation probabilities
    fig, ax = plt.subplots(figsize=(9, 5))
    for c, lab, color in [("P_1_12_same", "N1–N12 同社区", "#C44E52"),
                          ("P_1_3_same", "N1–N3 同社区", "#4C78A8"),
                          ("P_12_3_same", "N12–N3 同社区", "#54A24B")]:
        ax.plot(df.phase, df[c], marker="o", lw=1.8, label=lab, color=color)
    ax.set_xlabel("阶段")
    ax.set_ylabel("100 次 Louvain 中同社区的比例")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(range(1, 12))
    ax.set_title("社区分离：N1 与 N12 在后期不再同组，N3 在 phase 11 转向 N12")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "community_separation.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 6) turnover
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(turnover.phase, turnover.new_nodes, color="#4C78A8", alpha=0.8,
           label="新出现节点数")
    ax2 = ax.twinx()
    ax2.plot(turnover.phase, turnover.edge_jaccard, marker="o", color="#C44E52",
             lw=1.8, label="与上一阶段的边 Jaccard")
    ax2.set_ylim(0, 0.6)
    ax.set_xlabel("阶段")
    ax.set_ylabel("新节点数")
    ax2.set_ylabel("边 Jaccard")
    ax.set_xticks(range(1, 12))
    ax.set_title("人员与关系的周转：每个阶段都有大量新节点，边重合度只有 0.25–0.39")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "turnover.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 7) aggregate vs phase ranking
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(df.phase, df.agg_top5_overlap, color="#4C78A8")
    ax.set_xlabel("阶段")
    ax.set_ylabel("聚合 top-5 中仍在阶段 top-5 的人数")
    ax.set_ylim(0, 5)
    ax.set_xticks(range(1, 12))
    ax.set_title("静态聚合 top-5 与阶段 top-5 的重合：多数阶段只剩 1–3 人有效")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "aggregate_vs_phase_top5.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    print("Task 6 done.")
    print(df.round(3).to_string(index=False))
    print("\nTrends:")
    for k, v in trends.items():
        print(f"  {k}: rho={v['rho']:.3f}, p_perm={v['p_perm']:.4f}")
    print("\nN3 collapse:", q1["N3_collapse"])
    print("N41 rise:", q1["N41_rise"])
    print("Phase10 components:", q1["phase10_components"]["sizes"])


if __name__ == "__main__":
    main()
