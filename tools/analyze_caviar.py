# -*- coding: utf-8 -*-
"""Build tidy CAVIAR files and run quick structural checks.

Usage:
    python -I analyze_caviar.py <data_dir> <out_dir>

Reads the Netzschleuder CSV exports (full/ and phase1..phase11/) and writes:
  - caviar_full_edges.csv, caviar_phases_long.csv, caviar_nodes.csv
  - analysis/caviar_summary.json, centrality_full.csv, removal_curves.csv,
    phase_stats.csv, node_phase_presence.csv, betweenness_by_phase.csv,
    louvain_communities.csv, summary.md
"""
import json
import os
import sys
import math
import random
from collections import Counter

import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms.community import louvain_communities, modularity

PHASES = [f"phase{i}" for i in range(1, 12)]
KEY_ACTORS = {1: "hashish coordinator", 3: "liaison/lieutenant",
              12: "cocaine coordinator", 76: "key trafficker",
              87: "financial investor"}


def read_csv(path):
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lstrip("#").strip() for c in df.columns]
    return df


def load_graphs(data_dir):
    graphs = {}
    for tag in ["full"] + PHASES:
        ed = read_csv(os.path.join(data_dir, tag, "edges.csv"))
        nd = read_csv(os.path.join(data_dir, tag, "nodes.csv"))
        idx2name = dict(zip(nd["index"].astype(int), nd["name"].astype(int)))
        G = nx.DiGraph()
        for _, r in nd.iterrows():
            G.add_node(int(r["name"]))
        for _, r in ed.iterrows():
            s = idx2name[int(r["source"])]
            t = idx2name[int(r["target"])]
            w = float(r["weight"])
            if G.has_edge(s, t):
                G[s][t]["weight"] += w
            else:
                G.add_edge(s, t, weight=w)
        graphs[tag] = G
    return graphs


def symmetrize(D):
    U = nx.Graph()
    U.add_nodes_from(D.nodes)
    for u, v, d in D.edges(data=True):
        w = d.get("weight", 1.0)
        if U.has_edge(u, v):
            U[u][v]["weight"] += w
        else:
            U.add_edge(u, v, weight=w)
    return U


def lcc_frac(G, n_total):
    if G.number_of_nodes() == 0:
        return 0.0
    comps = list(nx.connected_components(G))
    return max(len(c) for c in comps) / n_total


def removal_curve(G, order):
    H = G.copy()
    n0 = G.number_of_nodes()
    curve = []
    for i, node in enumerate(order, start=1):
        if H.has_node(node):
            H.remove_node(node)
        curve.append((i, lcc_frac(H, n0), nx.number_connected_components(H) if H.number_of_nodes() else 0))
    return curve


def rank_order(G, kind="degree", weighted=False, adaptive=False):
    """Return a static or adaptive removal order."""
    H = G.copy()
    n = H.number_of_nodes()
    order = []
    for _ in range(n):
        if H.number_of_nodes() == 0:
            break
        if kind == "degree":
            scores = dict(H.degree())
        elif kind == "strength":
            scores = dict(H.degree(weight="weight"))
        elif kind == "betweenness":
            scores = nx.betweenness_centrality(H, normalized=True, weight=None)
        elif kind == "betweenness_w":
            scores = nx.betweenness_centrality(
                H, normalized=True,
                weight=lambda u, v, d: 1.0 / max(d.get("weight", 1.0), 1e-9))
        elif kind == "pagerank":
            scores = nx.pagerank(H, weight="weight")
        elif kind == "eigenvector":
            try:
                scores = nx.eigenvector_centrality(H, max_iter=2000, weight="weight")
            except nx.PowerIterationFailedConvergence:
                scores = nx.degree_centrality(H)
        elif kind == "kcore":
            core = nx.core_number(H)
            scores = {v: core[v] + H.degree(v) / (n + 1.0) for v in H}
        else:
            raise ValueError(kind)
        top = max(scores, key=scores.get)
        order.append(top)
        if adaptive:
            H.remove_node(top)
        else:
            break
    if adaptive:
        return order
    # static ranking of original graph
    if kind == "degree":
        scores = dict(G.degree())
    elif kind == "strength":
        scores = dict(G.degree(weight="weight"))
    elif kind == "betweenness":
        scores = nx.betweenness_centrality(G, normalized=True, weight=None)
    elif kind == "betweenness_w":
        scores = nx.betweenness_centrality(
            G, normalized=True,
            weight=lambda u, v, d: 1.0 / max(d.get("weight", 1.0), 1e-9))
    elif kind == "pagerank":
        scores = nx.pagerank(G, weight="weight")
    elif kind == "eigenvector":
        try:
            scores = nx.eigenvector_centrality(G, max_iter=2000, weight="weight")
        except nx.PowerIterationFailedConvergence:
            scores = nx.degree_centrality(G)
    elif kind == "kcore":
        core = nx.core_number(G)
        scores = {v: core[v] + G.degree(v) / (G.number_of_nodes() + 1.0) for v in G}
    return [v for v, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def main():
    data_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    tidy_dir = os.path.join(out_dir, "tidy")
    os.makedirs(tidy_dir, exist_ok=True)
    random.seed(42)
    np.random.seed(42)

    graphs = load_graphs(data_dir)
    D = graphs["full"]
    G = symmetrize(D)

    # ---- tidy exports ----
    nodes = pd.DataFrame({"node": sorted(G.nodes)})
    nodes["label"] = "N" + nodes["node"].astype(str)
    nodes["segment"] = np.where(nodes["node"] <= 82, "trafficker", "legitimate/other")
    nodes.to_csv(os.path.join(tidy_dir, "caviar_nodes.csv"), index=False)

    frows = []
    for u, v, d in D.edges(data=True):
        frows.append({"source": u, "target": v, "weight": d["weight"],
                      "source_label": f"N{u}", "target_label": f"N{v}"})
    pd.DataFrame(frows).sort_values(["source", "target"]).to_csv(
        os.path.join(tidy_dir, "caviar_full_edges.csv"), index=False)

    prows = []
    for tag in PHASES:
        H = graphs[tag]
        for u, v, d in H.edges(data=True):
            prows.append({"phase": int(tag.replace("phase", "")), "source": u,
                          "target": v, "weight": d["weight"],
                          "source_label": f"N{u}", "target_label": f"N{v}"})
    pd.DataFrame(prows).sort_values(["phase", "source", "target"]).to_csv(
        os.path.join(tidy_dir, "caviar_phases_long.csv"), index=False)

    # ---- full-network stats ----
    U = G
    comps = list(nx.connected_components(U))
    giant = max(comps, key=len)
    stats = {
        "nodes": U.number_of_nodes(),
        "directed_arcs": D.number_of_edges(),
        "undirected_edges": U.number_of_edges(),
        "density_undirected": nx.density(U),
        "density_directed": nx.density(D),
        "reciprocal_pairs": sum(1 for u, v in D.edges if D.has_edge(v, u)) // 2,
        "self_loops_directed": sum(1 for u, v in D.edges if u == v),
        "weak_components": nx.number_weakly_connected_components(D),
        "undirected_components": len(comps),
        "giant_component_nodes": len(giant),
        "giant_component_frac": len(giant) / U.number_of_nodes(),
        "avg_degree_undirected": 2 * U.number_of_edges() / U.number_of_nodes(),
        "avg_strength_undirected": sum(dict(U.degree(weight="weight")).values()) / U.number_of_nodes(),
        "degree_assortativity": nx.degree_assortativity_coefficient(U),
        "clustering_avg_unweighted": nx.average_clustering(U),
        "transitivity_unweighted": nx.transitivity(U),
        "avg_shortest_path_giant": nx.average_shortest_path_length(U.subgraph(giant)),
        "diameter_giant": nx.diameter(U.subgraph(giant)),
        "degree_distribution": dict(sorted(Counter(dict(U.degree()).values()).items())),
        "weight_stats": {
            "min": float(min(d["weight"] for _, _, d in D.edges(data=True))),
            "max": float(max(d["weight"] for _, _, d in D.edges(data=True))),
            "mean": float(np.mean([d["weight"] for _, _, d in D.edges(data=True)])),
            "median": float(np.median([d["weight"] for _, _, d in D.edges(data=True)])),
            "gini": None,
        },
    }
    ws = np.array([d["weight"] for _, _, d in D.edges(data=True)], dtype=float)
    ws.sort()
    cum = np.cumsum(ws)
    stats["weight_stats"]["gini"] = float(
        (len(ws) + 1 - 2 * np.sum(cum) / cum[-1]) / len(ws))
    stats["weight_stats"]["top10pct_share"] = float(ws[-max(1, len(ws)//10):].sum() / ws.sum())

    # ---- centrality table ----
    cents = {
        "degree": dict(U.degree()),
        "strength": dict(U.degree(weight="weight")),
        "degree_cent": nx.degree_centrality(U),
        "betweenness": nx.betweenness_centrality(U, normalized=True, weight=None),
        "betweenness_w": nx.betweenness_centrality(
            U, normalized=True,
            weight=lambda u, v, d: 1.0 / max(d.get("weight", 1.0), 1e-9)),
        "closeness": nx.closeness_centrality(U),
        "closeness_w": nx.closeness_centrality(
            U, distance=lambda u, v, d: 1.0 / max(d.get("weight", 1.0), 1e-9)),
        "eigenvector": nx.eigenvector_centrality(U, max_iter=2000, weight="weight"),
        "pagerank": nx.pagerank(U, weight="weight"),
        "kcore": nx.core_number(U),
    }
    cdf = pd.DataFrame({"node": sorted(U.nodes)})
    for name, vals in cents.items():
        cdf[name] = cdf["node"].map(vals)
        cdf[name + "_rank"] = cdf[name].rank(ascending=False, method="min").astype(int)
    cdf["label"] = "N" + cdf["node"].astype(str)
    cdf["segment"] = np.where(cdf["node"] <= 82, "trafficker", "legitimate/other")
    cdf["known_key_actor"] = cdf["node"].map(KEY_ACTORS).fillna("")
    cdf.to_csv(os.path.join(out_dir, "centrality_full.csv"), index=False)

    # rank correlation matrix (Spearman)
    rho = cdf[[c for c in cents]].corr(method="spearman")

    # known key actors' ranks
    ka = cdf[cdf["node"].isin(KEY_ACTORS)][
        ["node", "label", "known_key_actor", "degree_rank", "strength_rank",
         "betweenness_rank", "betweenness_w_rank", "eigenvector_rank",
         "pagerank_rank", "kcore_rank"]
    ].sort_values("node")

    # ---- removal curves ----
    n0 = U.number_of_nodes()
    curves = []
    orders = {}
    for kind in ["degree", "strength", "betweenness", "betweenness_w",
                 "pagerank", "eigenvector", "kcore"]:
        orders[kind] = rank_order(U, kind=kind)
    # adaptive betweenness
    orders["betweenness_adaptive"] = rank_order(U, kind="betweenness", adaptive=True)
    orders["degree_adaptive"] = rank_order(U, kind="degree", adaptive=True)

    for kind, order in orders.items():
        for i, (rem, lcc, ncomp) in enumerate(removal_curve(U, order), start=1):
            curves.append({"strategy": kind, "removed": i, "lcc_frac": lcc,
                           "n_components": ncomp})
    # random
    rng = random.Random(42)
    node_list = sorted(U.nodes)
    rand_curves = []
    for rep in range(200):
        order = node_list[:]
        rng.shuffle(order)
        rand_curves.append([lcc for _, lcc, _ in removal_curve(U, order)])
    rand_curves = np.array(rand_curves)
    for i in range(n0):
        curves.append({"strategy": "random", "removed": i + 1,
                       "lcc_frac": float(rand_curves[:, i].mean()),
                       "n_components": np.nan})
    cdfc = pd.DataFrame(curves)
    cdfc.to_csv(os.path.join(out_dir, "removal_curves.csv"), index=False)

    # summary thresholds
    rob = []
    for kind in ["random"] + list(orders):
        sub = cdfc[cdfc["strategy"] == kind].sort_values("removed")
        lcc = sub["lcc_frac"].values
        k50 = int(np.argmax(lcc <= 0.5) + 1) if np.any(lcc <= 0.5) else None
        k20 = int(np.argmax(lcc <= 0.2) + 1) if np.any(lcc <= 0.2) else None
        rob.append({
            "strategy": kind,
            "lcc_at_5pct": float(lcc[max(0, int(round(0.05 * n0)) - 1)]),
            "lcc_at_10pct": float(lcc[max(0, int(round(0.10 * n0)) - 1)]),
            "k_to_lcc50": k50,
            "k_to_lcc20": k20,
        })

    # ---- phase stats ----
    phase_rows = []
    prev_nodes = None
    prev_edges = None
    for tag in PHASES:
        Hd = graphs[tag]
        Hu = symmetrize(Hd)
        nc = list(nx.connected_components(Hu))
        g = max(nc, key=len) if nc else set()
        row = {
            "phase": int(tag.replace("phase", "")),
            "nodes": Hu.number_of_nodes(),
            "directed_arcs": Hd.number_of_edges(),
            "undirected_edges": Hu.number_of_edges(),
            "density": nx.density(Hu),
            "components": len(nc),
            "lcc_frac": len(g) / Hu.number_of_nodes() if Hu.number_of_nodes() else 0,
            "clustering": nx.average_clustering(Hu),
            "assortativity": nx.degree_assortativity_coefficient(Hu) if Hu.number_of_edges() > 1 else np.nan,
            "mean_strength": (sum(dict(Hu.degree(weight="weight")).values()) / Hu.number_of_nodes()) if Hu.number_of_nodes() else np.nan,
        }
        if prev_nodes is not None:
            cur_nodes = set(Hu.nodes)
            cur_edges = {frozenset(e) for e in Hu.edges}
            row["new_nodes"] = len(cur_nodes - prev_nodes)
            row["retained_nodes"] = len(cur_nodes & prev_nodes)
            row["edge_jaccard_prev"] = (len(cur_edges & prev_edges) / len(cur_edges | prev_edges)) if (cur_edges | prev_edges) else np.nan
        phase_rows.append(row)
        prev_nodes, prev_edges = set(Hu.nodes), {frozenset(e) for e in Hu.edges}
    pdf = pd.DataFrame(phase_rows)
    pdf.to_csv(os.path.join(out_dir, "phase_stats.csv"), index=False)

    # ---- node phase presence ----
    pres = {v: 0 for v in G.nodes}
    for tag in PHASES:
        for v in graphs[tag].nodes:
            pres[v] += 1
    presdf = pd.DataFrame({"node": list(pres), "phases_present": list(pres.values())})
    presdf["label"] = "N" + presdf["node"].astype(str)
    presdf = presdf.sort_values(["phases_present", "node"], ascending=[False, True])
    presdf.to_csv(os.path.join(out_dir, "node_phase_presence.csv"), index=False)

    # ---- betweenness by phase + rank stability ----
    btw = {}
    for tag in PHASES:
        Hu = symmetrize(graphs[tag])
        if Hu.number_of_edges() == 0:
            btw[tag] = {}
        else:
            btw[tag] = nx.betweenness_centrality(Hu, normalized=True, weight=None)
    bdf = pd.DataFrame({"node": sorted(G.nodes)})
    for tag in PHASES:
        bdf[tag] = bdf["node"].map(btw[tag])
    bdf.to_csv(os.path.join(out_dir, "betweenness_by_phase.csv"), index=False)

    rhos = []
    for a, b in zip(PHASES[:-1], PHASES[1:]):
        common = [v for v in G.nodes if v in btw[a] and v in btw[b] and
                  G.has_node(v) and v in graphs[a] and v in graphs[b]]
        # common nodes in both phases
        common = [v for v in set(graphs[a].nodes) & set(graphs[b].nodes)]
        if len(common) >= 5:
            x = pd.Series({v: btw[a][v] for v in common})
            y = pd.Series({v: btw[b][v] for v in common})
            rho_ab = x.corr(y, method="spearman")
            top_a = set(sorted(common, key=lambda v: -btw[a][v])[:5])
            top_b = set(sorted(common, key=lambda v: -btw[b][v])[:5])
            rhos.append({"pair": f"{a}->{b}", "common_nodes": len(common),
                         "spearman_betweenness": float(rho_ab) if pd.notna(rho_ab) else None,
                         "top5_overlap": len(top_a & top_b)})
    rdf = pd.DataFrame(rhos)
    rdf.to_csv(os.path.join(out_dir, "betweenness_rank_stability.csv"), index=False)

    # ---- Louvain communities on full undirected weighted ----
    comms = louvain_communities(U, weight="weight", seed=42)
    comms = sorted(comms, key=len, reverse=True)
    com_rows = []
    for ci, c in enumerate(comms):
        for v in sorted(c):
            com_rows.append({"community": ci, "node": v, "label": f"N{v}",
                             "size": len(c)})
    comdf = pd.DataFrame(com_rows)
    comdf.to_csv(os.path.join(out_dir, "louvain_communities.csv"), index=False)
    mod = modularity(U, comms, weight="weight")
    n1c = [ci for ci, c in enumerate(comms) if 1 in c][0]
    n12c = [ci for ci, c in enumerate(comms) if 12 in c][0]

    # ---- summary ----
    summary = {
        "network": stats,
        "known_key_actor_ranks": ka.to_dict(orient="records"),
        "centrality_spearman": json.loads(rho.round(3).to_json()),
        "robustness": rob,
        "phase_stats": pdf.round(4).to_dict(orient="records"),
        "betweenness_stability": rdf.round(3).to_dict(orient="records"),
        "louvain": {"modularity": float(mod), "sizes": [len(c) for c in comms],
                    "n1_community": n1c, "n12_community": n12c},
        "node_presence": {
            "n_nodes_all_11": int((presdf["phases_present"] == 11).sum()),
            "n_nodes_1_phase": int((presdf["phases_present"] == 1).sum()),
            "median_phases": float(presdf["phases_present"].median()),
        },
    }
    with open(os.path.join(out_dir, "caviar_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # human-readable
    lines = []
    S = stats
    lines.append("# CAVIAR dataset: quick structural check\n")
    lines.append(f"- Nodes: {S['nodes']}; directed arcs: {S['directed_arcs']}; "
                 f"undirected unique edges: {S['undirected_edges']}")
    lines.append(f"- Density (undirected): {S['density_undirected']:.4f}; "
                 f"reciprocal pairs: {S['reciprocal_pairs']}; self-loops: {S['self_loops_directed']}")
    lines.append(f"- Weak components: {S['weak_components']}; giant component: "
                 f"{S['giant_component_nodes']} ({S['giant_component_frac']:.1%})")
    lines.append(f"- Avg degree: {S['avg_degree_undirected']:.2f}; avg strength: "
                 f"{S['avg_strength_undirected']:.1f}; assortativity: {S['degree_assortativity']:.3f}")
    lines.append(f"- Avg clustering: {S['clustering_avg_unweighted']:.3f}; "
                 f"transitivity: {S['transitivity_unweighted']:.3f}; "
                 f"avg path (giant): {S['avg_shortest_path_giant']:.3f}; diameter: {S['diameter_giant']}")
    lines.append(f"- Edge weight: min={S['weight_stats']['min']:.0f}, "
                 f"max={S['weight_stats']['max']:.0f}, mean={S['weight_stats']['mean']:.1f}, "
                 f"median={S['weight_stats']['median']:.1f}, Gini={S['weight_stats']['gini']:.3f}, "
                 f"top-10% share={S['weight_stats']['top10pct_share']:.1%}")
    lines.append("\n## Known key actors (from Morselli 2009) and their ranks\n")
    lines.append(ka.to_string(index=False))
    lines.append("\n## Robustness: LCC after removing top-ranked nodes\n")
    lines.append(pd.DataFrame(rob).to_string(index=False))
    lines.append("\n## Phase statistics\n")
    lines.append(pdf.round(3).to_string(index=False))
    lines.append("\n## Betweenness rank stability across phases\n")
    lines.append(rdf.round(3).to_string(index=False) if len(rdf) else "n/a")
    lines.append(f"\n## Louvain (full, weighted): modularity={mod:.3f}, "
                 f"sizes={[len(c) for c in comms]}, N1 in C{n1c}, N12 in C{n12c}\n")
    lines.append(f"- Nodes present in all 11 phases: {summary['node_presence']['n_nodes_all_11']}; "
                 f"present in only 1 phase: {summary['node_presence']['n_nodes_1_phase']}; "
                 f"median phases present: {summary['node_presence']['median_phases']}")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("done")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()
