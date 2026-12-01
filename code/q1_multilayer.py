# -*- coding: utf-8 -*-
"""Q1 deep dive: multilayer network + seizure timeline.

Adds to the main report:
- Supra-graph PageRank: persistent core vs episodic brokers.
- Per-layer Louvain + Hungarian lineage tracking: community switching.
- Layer similarity (edge Jaccard, partition ARI).
- Seizure timeline: documented phase-level amounts + approximate calendar
  windows (explicitly labelled as inferred), and an exploratory event study.

Data caveat: exact calendar dates of the 11 seizures are not in the public
dataset. We use:
  * 11 two-month phases (dataset documentation);
  * the case concluded in April 1996 with 32 arrests (Public Safety Canada 1997);
  * phase-level seizure amounts reported in the Queen's University thesis
    (which cites Morselli & Petit 2007).
Approximate calendar windows are inferred from those anchors and are marked
as such everywhere.
"""
import os
import sys
import json
import collections
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, os.path.dirname(__file__))
import common as C

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "caviar")
OUT = os.path.join(BASE, "results", "q1_multilayer")
FIG = os.path.join(BASE, "figures", "q1_multilayer")
C.ensure_dir(OUT)
C.ensure_dir(FIG)

PHASES = list(range(1, 12))
# Inferred approximate windows: 11 two-month phases ending at the April 1996
# conclusion (Public Safety Canada 1997). Marked as inferred.
WINDOWS = {
    1: "1994-07/08", 2: "1994-09/10", 3: "1994-11/12",
    4: "1995-01/02", 5: "1995-03/04", 6: "1995-05/06",
    7: "1995-07/08", 8: "1995-09/10", 9: "1995-11/12",
    10: "1996-01/02", 11: "1996-03/04",
}
# Documented phase-level seizure amounts (million USD), Queen's thesis p.97,
# citing Morselli & Petit (2007). Phases without a documented amount are left
# as 0 in this table but may still be seizure intervals (the case had 11).
SEIZURES = {4: 2.5, 6: 1.3, 7: 3.5, 8: 0.36, 9: 4.3, 10: 18.7, 11: 1.3}
KEY = [1, 3, 12, 41, 76, 87]


def build_supra(phases, omega=1.0, intra_weight=False):
    S = nx.Graph()
    for t in PHASES:
        H = phases[f"phase{t}"]
        for v in H.nodes:
            S.add_node((v, t))
        for u, v, d in H.edges(data=True):
            w = d["weight"] if intra_weight else 1.0
            S.add_edge((u, t), (v, t), weight=w, kind="intra")
    for t in range(1, 11):
        common = set(phases[f"phase{t}"].nodes) & set(phases[f"phase{t+1}"].nodes)
        for v in common:
            S.add_edge((v, t), (v, t + 1), weight=omega, kind="inter")
    return S


def multilayer_pagerank(phases, full, omega=1.0):
    S = build_supra(phases, omega=omega, intra_weight=False)
    pr = nx.pagerank(S, alpha=0.85, weight="weight")
    pr_full = nx.pagerank(full, weight="weight")
    rank_full = {v: i + 1 for i, v in enumerate(
        sorted(full.nodes, key=lambda x: -pr_full[x]))}
    nodes = sorted({v for v, t in S.nodes})
    rows = []
    for v in nodes:
        vals = [pr[(v, t)] for t in PHASES if (v, t) in S]
        p = np.array(vals, dtype=float)
        p = p / p.sum() if p.sum() > 0 else p
        ent = float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 0.0
        rows.append({
            "node": v, "label": f"N{v}", "present": len(vals),
            "pr_sum": float(sum(vals)), "pr_mean": float(np.mean(vals)),
            "pr_max": float(max(vals)), "max_share": float(max(p)),
            "layer_entropy": ent, "full_pagerank": float(pr_full[v]),
            "full_rank": int(rank_full[v]),
        })
    df = pd.DataFrame(rows)
    df["rank_mean"] = df.pr_mean.rank(ascending=False, method="min").astype(int)
    df["rank_sum"] = df.pr_sum.rank(ascending=False, method="min").astype(int)
    return df, S


def community_lineage(phases):
    """Per-phase weighted Louvain (best of 100) + Hungarian lineage tracking."""
    parts, labels, qs = {}, {}, {}
    for t in PHASES:
        H = phases[f"phase{t}"]
        best, bq = None, -1
        for s in range(100):
            p = nx.community.louvain_communities(H, weight="weight", seed=s)
            q = nx.community.modularity(H, p, weight="weight")
            if q > bq:
                bq, best = q, sorted(p, key=len, reverse=True)
        parts[t] = best
        qs[t] = bq
        labels[t] = {v: i for i, c in enumerate(best) for v in c}

    lineage = {}
    next_id = 0
    for i, c in enumerate(parts[1]):
        for v in c:
            lineage[(v, 1)] = next_id
        next_id += 1
    events = []
    for t in range(1, 11):
        A, B = parts[t], parts[t + 1]
        O = np.zeros((len(A), len(B)))
        for i, a in enumerate(A):
            for j, b in enumerate(B):
                O[i, j] = len(a & b)
        ri, ci = linear_sum_assignment(-O)
        bmap = {}
        for i, j in zip(ri, ci):
            if O[i, j] > 0:
                a_node = next(iter(A[i]))
                bmap[j] = lineage[(a_node, t)]
        new = 0
        for j, b in enumerate(B):
            if j in bmap:
                lid = bmap[j]
            else:
                lid = next_id
                next_id += 1
                new += 1
            for v in b:
                lineage[(v, t + 1)] = lid
        events.append({"t": t, "n_comm_t": len(A), "n_comm_t1": len(B),
                       "matched": len(bmap), "new_lineages": new})
    return lineage, parts, labels, qs, pd.DataFrame(events)


def main():
    cav = C.load_caviar(DATA)
    phases = cav["phase"]
    full = cav["full"]

    # ---------- 1. multilayer PageRank ----------
    pr_df, S = multilayer_pagerank(phases, full, omega=1.0)
    pr_df.to_csv(os.path.join(OUT, "multilayer_pagerank.csv"), index=False,
                 encoding="utf-8-sig")

    stability_rows = []
    reference = None
    for omega in [0.1, 0.5, 1.0, 2.0]:
        d, _ = multilayer_pagerank(phases, full, omega=omega)
        d = d.sort_values("node").reset_index(drop=True)
        if reference is None:
            reference = d["pr_mean"].values
        rho = spearmanr(reference, d["pr_mean"].values).correlation
        top_ref = set(d.nlargest(10, "pr_mean")["node"])
        top_1 = set(pr_df.nlargest(10, "pr_mean")["node"])
        stability_rows.append({"omega": omega,
                               "spearman_vs_omega0.1": float(rho),
                               "top10_overlap_vs_omega1": len(top_ref & top_1)})
    pd.DataFrame(stability_rows).to_csv(
        os.path.join(OUT, "multilayer_stability.csv"), index=False,
        encoding="utf-8-sig")

    # ---------- 2. layer similarity ----------
    def edge_set(H):
        return {frozenset(e) for e in H.edges}

    J = np.zeros((11, 11))
    ARI = np.zeros((11, 11))
    lineage, parts, labels, qs, events = community_lineage(phases)
    for i in PHASES:
        for j in PHASES:
            ei, ej = edge_set(phases[f"phase{i}"]), edge_set(phases[f"phase{j}"])
            J[i - 1, j - 1] = len(ei & ej) / len(ei | ej) if (ei | ej) else np.nan
            common = sorted(set(phases[f"phase{i}"].nodes) &
                            set(phases[f"phase{j}"].nodes))
            if len(common) >= 3:
                ARI[i - 1, j - 1] = adjusted_rand_score(
                    [labels[i][v] for v in common],
                    [labels[j][v] for v in common])
            else:
                ARI[i - 1, j - 1] = np.nan
    pd.DataFrame(J, index=PHASES, columns=PHASES).to_csv(
        os.path.join(OUT, "layer_edge_jaccard.csv"), encoding="utf-8-sig")
    pd.DataFrame(ARI, index=PHASES, columns=PHASES).to_csv(
        os.path.join(OUT, "layer_ari.csv"), encoding="utf-8-sig")

    # ---------- 3. community lineages / switching ----------
    rowsl = []
    for t in PHASES:
        for v in phases[f"phase{t}"].nodes:
            rowsl.append({"phase": t, "node": v, "label": f"N{v}",
                          "lineage": lineage.get((v, t)),
                          "community": labels[t][v]})
    ldf = pd.DataFrame(rowsl)
    ldf.to_csv(os.path.join(OUT, "community_lineages.csv"), index=False,
               encoding="utf-8-sig")

    switch_rows = []
    for v in sorted(set(n for n, t in lineage)):
        seq = [lineage.get((v, t)) for t in PHASES]
        present = [x for x in seq if x is not None]
        switches = sum(1 for t in range(1, 11)
                       if seq[t - 1] is not None and seq[t] is not None
                       and seq[t - 1] != seq[t])
        switch_rows.append({"node": v, "label": f"N{v}",
                            "present": len(present), "switches": switches,
                            "switch_rate": switches / max(1, len(present) - 1)})
    sdf = pd.DataFrame(switch_rows).sort_values(["switches", "node"],
                                                ascending=[False, True])
    sdf.to_csv(os.path.join(OUT, "community_switches.csv"), index=False,
               encoding="utf-8-sig")

    # ---------- 4. supra-Louvain sensitivity ----------
    sens = []
    for omega in [0.05, 0.1, 0.5, 1.0, 2.0, 5.0]:
        S2 = build_supra(phases, omega=omega, intra_weight=False)
        best, bq = None, -1
        for s in range(10):
            p = nx.community.louvain_communities(S2, weight="weight", seed=s)
            q = nx.community.modularity(S2, p, weight="weight")
            if q > bq:
                bq, best = q, p
        cm = {nl: i for i, c in enumerate(best) for nl in c}
        flex = {}
        for v in sorted({n for n, t in S2.nodes}):
            labs = [cm[(v, t)] for t in PHASES if (v, t) in S2]
            flex[v] = (len(set(labs)) - 1) / (len(labs) - 1) if len(labs) > 1 else 0
        spans = [len({t for v, t in c}) for c in best]
        sens.append({"omega": omega, "n_communities": len(best),
                     "avg_layer_span": float(np.mean(spans)),
                     "max_layer_span": int(max(spans)),
                     "mean_flexibility": float(np.mean(list(flex.values()))),
                     "N1_flex": float(flex.get(1, np.nan)),
                     "N3_flex": float(flex.get(3, np.nan)),
                     "N41_flex": float(flex.get(41, np.nan))})
    sns = pd.DataFrame(sens)
    sns.to_csv(os.path.join(OUT, "supra_louvain_sensitivity.csv"), index=False,
               encoding="utf-8-sig")

    # ---------- 5. seizure timeline / event study ----------
    ps = pd.read_csv(os.path.join(BASE, "results", "task6", "phase_stats.csv"))
    ps = ps.set_index("phase")
    turnover = pd.read_csv(os.path.join(BASE, "results", "task6", "turnover.csv"))
    turnover = turnover.set_index("phase")
    ev = pd.DataFrame({"phase": PHASES,
                       "window": [WINDOWS[t] for t in PHASES],
                       "seizure_musd": [SEIZURES.get(t, 0.0) for t in PHASES],
                       "deg_centralization": ps.deg_centralization.values,
                       "n1_share": ps.n1_share.values,
                       "Qw_z": ps.Qw_z.values,
                       "components": ps.components.values})
    ev["d_deg"] = ev.deg_centralization.diff()
    ev["d_n1"] = ev.n1_share.diff()
    ev["d_qwz"] = ev.Qw_z.diff()
    ev["d_comp"] = ev.components.diff()
    ev["edge_jaccard"] = turnover.edge_jaccard.reindex(PHASES).values
    ev.to_csv(os.path.join(OUT, "seizure_timeline.csv"), index=False,
              encoding="utf-8-sig")

    # exploratory event study: seizure phases vs non-seizure transitions
    trans = ev[ev.phase >= 2].copy()
    trans["seizure_phase"] = trans.seizure_musd > 0
    event_rows = []
    for c in ["d_deg", "d_n1", "d_qwz", "d_comp", "edge_jaccard"]:
        a = trans[trans.seizure_phase][c].abs().dropna()
        b = trans[~trans.seizure_phase][c].abs().dropna()
        p = mannwhitneyu(a, b, alternative="two-sided").pvalue if len(a) and len(b) else np.nan
        event_rows.append({"metric": c, "mean_abs_seizure": float(a.mean()),
                           "mean_abs_non_seizure": float(b.mean()),
                           "mannwhitney_p": float(p)})
    edf = pd.DataFrame(event_rows)
    edf.to_csv(os.path.join(OUT, "event_study.csv"), index=False,
               encoding="utf-8-sig")

    # ---------- summary ----------
    key_pr = pr_df[pr_df.node.isin(KEY)].sort_values("rank_mean")
    summary = {
        "supra_graph": {"n_node_layers": S.number_of_nodes(),
                        "n_edges": S.number_of_edges(),
                        "omega": 1.0},
        "multilayer_top10_mean": pr_df.nlargest(10, "pr_mean")[
            ["label", "present", "pr_mean", "rank_mean", "rank_sum",
             "full_rank", "max_share", "layer_entropy"]].to_dict(orient="records"),
        "multilayer_top10_sum": pr_df.nlargest(10, "pr_sum")[
            ["label", "present", "pr_sum", "rank_mean", "rank_sum",
             "full_rank"]].to_dict(orient="records"),
        "key_actors": key_pr.to_dict(orient="records"),
        "stability": stability_rows,
        "layer_similarity": {
            "consecutive_edge_jaccard": [float(J[i, i + 1]) for i in range(10)],
            "consecutive_ari": [float(ARI[i, i + 1]) for i in range(10)],
            "phase10_mean_edge_jaccard": float(np.nanmean(np.delete(J[9], 9))),
        },
        "community_switches": sdf.head(12).to_dict(orient="records"),
        "key_actor_switches": sdf[sdf.node.isin(KEY)].to_dict(orient="records"),
        "lineage_events": events.to_dict(orient="records"),
        "supra_louvain_sensitivity": sens,
        "seizure": {
            "documented_amounts_musd": SEIZURES,
            "inferred_windows": WINDOWS,
            "case_conclusion": "1996 年 4 月结案，32 人在加拿大和西班牙被捕（Public Safety Canada 1997）",
            "event_study": edf.to_dict(orient="records"),
        },
    }
    C.save_json(summary, os.path.join(OUT, "summary.json"))

    # ---------- figures ----------
    # 1) multilayer vs full PageRank
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    ax = axes[0]
    ax.scatter(pr_df.full_rank, pr_df.rank_mean, s=30 + 8 * pr_df.present,
               c=pr_df.max_share, cmap="viridis", alpha=0.8)
    for v in KEY + [37, 85, 83]:
        row = pr_df[pr_df.node == v].iloc[0]
        offsets = {41: (5, -10), 12: (5, -10), 83: (-20, 5)}
        ax.annotate(f"N{v}", (row.full_rank, row.rank_mean),
                    textcoords="offset points", xytext=offsets.get(v, (5, 3)),
                    fontsize=9,
                    color="#C44E52" if v in KEY else "#444444")
    ax.plot([1, 110], [1, 110], ls="--", color="grey", lw=0.8)
    ax.set_xlabel("full 网络 PageRank 排名")
    ax.set_ylabel("多层 PageRank 平均排名")
    ax.set_title("多层排名 vs 静态排名：N41 在多层里更靠前")
    ax.grid(alpha=0.25)
    ax = axes[1]
    top = pr_df.nlargest(10, "pr_mean").sort_values("pr_mean")
    colors = ["#C44E52" if v in KEY else "#4C78A8" for v in top.node]
    ax.barh(top.label, top.pr_mean, color=colors)
    for i, (_, row) in enumerate(top.iterrows()):
        ax.text(row.pr_mean, i, f"  present={row.present}", va="center",
                fontsize=8)
    ax.set_xlabel("多层 PageRank 平均值")
    ax.set_title("多层 PageRank 前 10：N1/N12/N3/N87 仍是核心，N41 进入前 5")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "multilayer_pagerank.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 2) layer similarity heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, mat, title, cmap, vmin, vmax in [
        (axes[0], J, "相邻/远距阶段的边 Jaccard", "Blues", 0, 1),
        (axes[1], ARI, "阶段 Louvain 划分的 ARI", "RdBu_r", -0.2, 1)]:
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(11)); ax.set_xticklabels(PHASES)
        ax.set_yticks(range(11)); ax.set_yticklabels(PHASES)
        ax.set_xlabel("阶段"); ax.set_ylabel("阶段")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "layer_similarity.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 3) key actor lineage heatmap + switch counts
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    mat = np.full((len(KEY), 11), -1, dtype=int)
    for i, v in enumerate(KEY):
        for t in PHASES:
            lid = lineage.get((v, t))
            if lid is not None:
                mat[i, t - 1] = lid
    mat_plot = np.ma.masked_where(mat < 0, mat)
    cmap_lineage = plt.get_cmap("tab20").copy()
    cmap_lineage.set_bad("#F0F0F0")
    im = ax.imshow(mat_plot, cmap=cmap_lineage, aspect="auto", vmin=0, vmax=19)
    ax.set_xticks(range(11)); ax.set_xticklabels(PHASES)
    ax.set_yticks(range(len(KEY))); ax.set_yticklabels([f"N{v}" for v in KEY])
    for i in range(len(KEY)):
        for j in range(11):
            if mat[i, j] >= 0:
                ax.text(j, i, str(mat[i, j]), ha="center", va="center",
                        fontsize=8, color="black")
            else:
                ax.text(j, i, "-", ha="center", va="center", fontsize=8,
                        color="grey")
    ax.set_xlabel("阶段"); ax.set_title("关键人物的社区谱系（数字=谱系 ID）")
    ax = axes[1]
    topsw = sdf.head(15).sort_values("switches")
    colors = ["#C44E52" if v in KEY else "#4C78A8" for v in topsw.node]
    ax.barh(topsw.label, topsw.switches, color=colors)
    ax.set_xlabel("社区切换次数（相邻阶段）")
    ax.set_title("社区切换最多的节点：N3 与 N83 并列 6 次；N3 是最关键的 broker")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "community_lineage.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 4) seizure timeline
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.4, 1.1]})
    ax = axes[0]
    amt = ev.seizure_musd.values
    ax.bar(ev.phase, amt, color=["#C44E52" if x > 0 else "#DDDDDD" for x in amt])
    for t, a in zip(ev.phase, amt):
        if a > 0:
            ax.text(t, a + 0.3, f"{a:g}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("扣押金额\n（百万美元）")
    ax.set_title("有记录的阶段扣押金额（phase 4 为第一次；phase 10 最大，$18.7M）")
    ax.grid(axis="y", alpha=0.25)
    ax = axes[1]
    ax.plot(ev.phase, ev.deg_centralization, marker="o", lw=2,
            label="度中心化", color="#4C78A8")
    ax.plot(ev.phase, ev.n1_share, marker="s", lw=2,
            label="N1 介数份额", color="#C44E52")
    ax.set_ylabel("0–1")
    ax.set_title("去中心化趋势：与扣押阶段在时间上重合")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    ax = axes[2]
    ax.bar(ev.phase, ev.Qw_z, color=["#C44E52" if z > 2 else "#4C78A8"
                                     for z in ev.Qw_z])
    ax.axhline(2, color="grey", ls="--", lw=0.8)
    ax.axhline(-2, color="grey", ls="--", lw=0.8)
    ax.set_ylabel("加权 Q 的 z")
    ax.set_xlabel("阶段（下方为推断的近似日历窗口）")
    ax.set_title("模块化：早期低于零模型，phase 10–11 才显著高于零模型")
    ax.grid(axis="y", alpha=0.25)
    for ax in axes:
        for t in SEIZURES:
            ax.axvline(t, color="grey", ls=":", lw=0.7, alpha=0.7)
    axes[2].set_xticks(PHASES)
    axes[2].set_xticklabels([f"{t}\n{WINDOWS[t]}" for t in PHASES], fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "seizure_timeline.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # 5) event study strip plot
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.5))
    metrics = [("d_deg", "Δ度中心化"), ("d_n1", "ΔN1 介数份额"),
               ("d_qwz", "Δ加权 Q 的 z"), ("d_comp", "Δ连通分量数")]
    rng = np.random.default_rng(0)
    for ax, (c, lab) in zip(axes, metrics):
        a = trans[trans.seizure_phase][c].abs().dropna().values
        b = trans[~trans.seizure_phase][c].abs().dropna().values
        ax.scatter(np.zeros(len(a)) + rng.normal(0, 0.04, len(a)), a,
                   color="#C44E52", label="有记录扣押", alpha=0.8)
        ax.scatter(np.ones(len(b)) + rng.normal(0, 0.04, len(b)), b,
                   color="#4C78A8", label="无记录扣押", alpha=0.8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["有记录", "无记录"])
        ax.set_ylabel(lab + "（绝对值）")
        ax.set_title(lab)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("探索性事件研究：扣押阶段的度中心化/N1 份额变化更大；Qw z 不呈此模式", y=1.03)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "event_study.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    print("Q1 deep dive done.")
    print("Supra graph:", S.number_of_nodes(), "node-layer pairs,",
          S.number_of_edges(), "edges")
    print("\nTop 10 by multilayer mean PageRank:")
    print(pr_df.nlargest(10, "pr_mean")[
        ["label", "present", "pr_mean", "rank_mean", "rank_sum", "full_rank",
         "max_share", "layer_entropy"]].round(4).to_string(index=False))
    print("\nKey actors:")
    print(key_pr[["label", "present", "pr_mean", "rank_mean", "rank_sum",
                  "full_rank", "max_share", "layer_entropy"]].round(4).to_string(index=False))
    print("\nCommunity switches:")
    print(sdf.head(10).to_string(index=False))
    print("\nEvent study:")
    print(edf.round(3).to_string(index=False))
    print("\nLayer Jaccard consecutive:", np.round([J[i, i+1] for i in range(10)], 3))


if __name__ == "__main__":
    main()
