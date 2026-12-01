# -*- coding: utf-8 -*-
"""Shared loading / metrics / plotting utilities for the CAVIAR project.

All analysis scripts import from here so that graph construction and metric
definitions stay identical across tasks.

Conventions
-----------
- Node labels are the original 1-based IDs (1..110), displayed as N1..N110.
- `full` is a directed graph (295 arcs). `undirected()` sums reciprocal weights.
- Edge weight = communication activity. For distance-based measures we use
  distance = 1 / weight (higher communication = shorter distance), unless a
  function explicitly says unweighted.
- Phase graphs include all nodes listed in nodes.csv, including isolates.
"""
import json
import os
import random
from collections import Counter

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

PHASES = [f"phase{i}" for i in range(1, 12)]
KEY_ACTORS = {
    1: "哈希什协调人",
    3: "联络人/副手",
    12: "可卡因协调人",
    76: "关键毒贩",
    87: "资金投资人",
}
KEY_ACTOR_IDS = sorted(KEY_ACTORS)

# Chinese labels in figures (Windows has SimHei).
for _f in ["SimHei", "Microsoft YaHei", "DejaVu Sans"]:
    if _f in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.sans-serif"] = [_f, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _read_csv(path):
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lstrip("#").strip() for c in df.columns]
    return df


def load_raw(data_dir):
    """Return (full_directed, {phase: directed}) with node labels 1..110."""
    graphs = {}
    for tag in ["full"] + PHASES:
        ed = _read_csv(os.path.join(data_dir, tag, "edges.csv"))
        nd = _read_csv(os.path.join(data_dir, tag, "nodes.csv"))
        idx2name = dict(zip(nd["index"].astype(int), nd["name"].astype(int)))
        G = nx.DiGraph()
        for _, r in nd.iterrows():
            G.add_node(int(r["name"]))
        for _, r in ed.iterrows():
            s, t = idx2name[int(r["source"])], idx2name[int(r["target"])]
            w = float(r["weight"])
            if G.has_edge(s, t):
                G[s][t]["weight"] += w
            else:
                G.add_edge(s, t, weight=w)
        graphs[tag] = G
    return graphs["full"], {p: graphs[p] for p in PHASES}


def undirected(D, weight_mode="sum"):
    """Symmetrize a directed graph.

    weight_mode='sum' : w(u,v)+w(v,u) (default; communication volume)
    weight_mode='max' : max(w(u,v), w(v,u))
    weight_mode='binary': 1
    """
    U = nx.Graph()
    U.add_nodes_from(D.nodes)
    for u, v, d in D.edges(data=True):
        w = d.get("weight", 1.0)
        if U.has_edge(u, v):
            if weight_mode == "sum":
                U[u][v]["weight"] += w
            elif weight_mode == "max":
                U[u][v]["weight"] = max(U[u][v]["weight"], w)
            else:
                U[u][v]["weight"] = 1.0
        else:
            U.add_edge(u, v, weight=(1.0 if weight_mode == "binary" else w))
    return U


def load_caviar(data_dir):
    """Convenience: full directed, full undirected, phase directed/undirected."""
    D_full, D_phase = load_raw(data_dir)
    return {
        "directed": D_full,
        "full": undirected(D_full),
        "phase_directed": D_phase,
        "phase": {p: undirected(D) for p, D in D_phase.items()},
    }


# ---------------------------------------------------------------------------
# Basic metrics
# ---------------------------------------------------------------------------
def lcc_fraction(G, n_total=None):
    if G.number_of_nodes() == 0:
        return 0.0
    n = n_total or G.number_of_nodes()
    return max(len(c) for c in nx.connected_components(G)) / n


def lcc_nodes(G):
    if G.number_of_nodes() == 0:
        return set()
    return max(nx.connected_components(G), key=len)


def fragmentation(G):
    """F = 1 - sum_i n_i(n_i-1) / (N(N-1)); 0 = one component, 1 = all isolates."""
    n = G.number_of_nodes()
    if n < 2:
        return 1.0
    s = sum(len(c) * (len(c) - 1) for c in nx.connected_components(G))
    return 1.0 - s / (n * (n - 1))


def global_efficiency(G):
    if G.number_of_nodes() < 2:
        return 0.0
    return nx.global_efficiency(G)


def h_index(G, node):
    """H-index of a node's neighbors' degrees."""
    degs = sorted((G.degree(n) for n in G.neighbors(node)), reverse=True)
    h = 0
    for i, d in enumerate(degs, start=1):
        if d >= i:
            h = i
        else:
            break
    return h


def centrality_table(G):
    """All centralities used in Task 1 on an undirected graph."""
    n = G.number_of_nodes()
    deg = dict(G.degree())
    strength = dict(G.degree(weight="weight"))
    btw = nx.betweenness_centrality(G, normalized=True, weight=None)
    btw_w = nx.betweenness_centrality(
        G, normalized=True,
        weight=lambda u, v, d: 1.0 / max(d.get("weight", 1.0), 1e-9))
    close = nx.closeness_centrality(G)
    close_w = nx.closeness_centrality(
        G, distance=lambda u, v, d: 1.0 / max(d.get("weight", 1.0), 1e-9))
    try:
        eig = nx.eigenvector_centrality(G, max_iter=3000, weight="weight")
    except nx.PowerIterationFailedConvergence:
        eig = nx.degree_centrality(G)
    pagerank = nx.pagerank(G, weight="weight")
    core = nx.core_number(G)
    df = pd.DataFrame({"node": sorted(G.nodes)})
    df["label"] = "N" + df["node"].astype(str)
    df["degree"] = df["node"].map(deg)
    df["strength"] = df["node"].map(strength)
    df["degree_cent"] = df["node"].map(nx.degree_centrality(G))
    df["betweenness"] = df["node"].map(btw)
    df["betweenness_w"] = df["node"].map(btw_w)
    df["closeness"] = df["node"].map(close)
    df["closeness_w"] = df["node"].map(close_w)
    df["eigenvector"] = df["node"].map(eig)
    df["pagerank"] = df["node"].map(pagerank)
    df["kcore"] = df["node"].map(core)
    df["h_index"] = df["node"].map(lambda v: h_index(G, v))
    for c in ["degree", "strength", "degree_cent", "betweenness", "betweenness_w",
              "closeness", "closeness_w", "eigenvector", "pagerank", "kcore",
              "h_index"]:
        df[c + "_rank"] = df[c].rank(ascending=False, method="min").astype(int)
    df["is_key_actor"] = df["node"].isin(KEY_ACTOR_IDS)
    df["segment"] = np.where(df["node"] <= 82, "贩毒参与者", "合法/外围")
    return df


def rank_corr(df, cols):
    return df[cols].corr(method="spearman")


def topk_set(df, col, k=5):
    return set(df.nlargest(k, col)["node"])


def topk_overlap(df, cols, k=5):
    sets = {c: topk_set(df, c, k) for c in cols}
    out = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for a in cols:
        for b in cols:
            out.loc[a, b] = len(sets[a] & sets[b]) / len(sets[a] | sets[b])
    return out


# ---------------------------------------------------------------------------
# Community detection
# ---------------------------------------------------------------------------
def louvain_partition(G, seed=42, weight="weight", resolution=1.0):
    return nx.community.louvain_communities(
        G, weight=weight, resolution=resolution, seed=seed)


def partition_labels(partition, nodes):
    lab = {}
    for i, c in enumerate(partition):
        for v in c:
            lab[v] = i
    return [lab[v] for v in nodes]


def modularity_of(G, partition, weight="weight"):
    return nx.community.modularity(G, partition, weight=weight)


def gn_partition(G, max_communities=15):
    """Girvan-Newman: take the level with the highest modularity (unweighted)."""
    comp = nx.community.girvan_newman(G)
    best_q, best = -1.0, [set(G.nodes)]
    for i, comms in enumerate(comp, start=2):
        comms = [set(c) for c in comms]
        q = nx.community.modularity(G, comms)
        if q > best_q:
            best_q, best = q, comms
        if len(comms) >= max_communities:
            break
    return best, best_q


def rewire_degree_preserving(G, nswap=None, seed=42, weight_shuffle=True):
    """Degree-preserving topology null; weights are shuffled over edges."""
    H = G.copy()
    m = H.number_of_edges()
    if m < 3:
        return H
    nswap = nswap or 5 * m
    try:
        nx.double_edge_swap(H, nswap=nswap, max_tries=100 * nswap, seed=seed)
    except nx.NetworkXAlgorithmError:
        pass
    if weight_shuffle:
        weights = [d.get("weight", 1.0) for _, _, d in H.edges(data=True)]
        random.Random(seed).shuffle(weights)
        for (_, _, d), w in zip(H.edges(data=True), weights):
            d["weight"] = w
    return H


def null_modularity(G, n_reps=100, seed=42, weight="weight"):
    """Louvain modularity on degree-preserving null graphs."""
    vals = []
    for r in range(n_reps):
        H = rewire_degree_preserving(G, seed=seed + r)
        if H.number_of_edges() == 0:
            continue
        part = louvain_partition(H, seed=seed + r, weight=weight)
        vals.append(modularity_of(H, part, weight=weight))
    vals = np.array(vals)
    return vals


def community_stats(G, partition):
    sizes = sorted((len(c) for c in partition), reverse=True)
    q = modularity_of(G, partition)
    return {"n_communities": len(partition), "sizes": sizes,
            "modularity": float(q),
            "largest_share": sizes[0] / G.number_of_nodes() if sizes else None}


# ---------------------------------------------------------------------------
# Removal experiments
# ---------------------------------------------------------------------------
def static_order(G, kind):
    if kind == "random":
        order = list(G.nodes)
        random.Random(42).shuffle(order)
        return order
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
    elif kind == "closeness":
        scores = nx.closeness_centrality(G)
    elif kind == "eigenvector":
        try:
            scores = nx.eigenvector_centrality(G, max_iter=3000, weight="weight")
        except nx.PowerIterationFailedConvergence:
            scores = nx.degree_centrality(G)
    elif kind == "pagerank":
        scores = nx.pagerank(G, weight="weight")
    elif kind == "kcore":
        core = nx.core_number(G)
        scores = {v: core[v] + G.degree(v) / (G.number_of_nodes() + 1.0)
                  for v in G}
    elif kind == "h_index":
        scores = {v: h_index(G, v) + G.degree(v) / (G.number_of_nodes() + 1.0)
                  for v in G}
    else:
        raise ValueError(kind)
    return [v for v, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def adaptive_order(G, kind, k=None, recompute_every=1):
    """Greedy adaptive removal by a centrality recomputed after each step."""
    H = G.copy()
    order = []
    k = k or H.number_of_nodes()
    for step in range(k):
        if H.number_of_nodes() == 0:
            break
        if kind == "degree":
            scores = dict(H.degree())
        elif kind == "betweenness":
            scores = nx.betweenness_centrality(H, normalized=True, weight=None)
        elif kind == "pagerank":
            scores = nx.pagerank(H, weight="weight")
        else:
            raise ValueError(kind)
        v = max(scores, key=scores.get)
        order.append(v)
        H.remove_node(v)
    return order


def greedy_kpp_neg(G, k=10, objective="lcc", seed=42):
    """Greedy KPP-Neg: at each step remove the node minimizing LCC
    (or maximizing fragmentation). Returns order and objective trace."""
    H = G.copy()
    n0 = G.number_of_nodes()
    order, trace = [], []
    for _ in range(k):
        best, best_val = None, None
        for v in list(H.nodes):
            H.remove_node(v)
            val = lcc_fraction(H, n0) if objective == "lcc" else -fragmentation(H)
            H.add_node(v)
            for _, u, d in G.edges(v, data=True):
                if H.has_node(u):
                    H.add_edge(v, u, **d)
            if best_val is None or val < best_val:
                best_val, best = val, v
        H.remove_node(best)
        order.append(best)
        trace.append(lcc_fraction(H, n0) if objective == "lcc" else fragmentation(H))
    return order, trace


def removal_trace(G, order, with_efficiency=False, n_total=None):
    H = G.copy()
    n0 = n_total or G.number_of_nodes()
    rows = []
    for i, v in enumerate(order, start=1):
        if H.has_node(v):
            H.remove_node(v)
        row = {"removed": i, "node": v,
               "lcc": lcc_fraction(H, n0),
               "components": nx.number_connected_components(H) if H.number_of_nodes() else 0,
               "fragmentation": fragmentation(H) if H.number_of_nodes() > 1 else 1.0}
        if with_efficiency:
            row["efficiency"] = global_efficiency(H)
        rows.append(row)
    return pd.DataFrame(rows)


def random_trace(G, n_reps=200, with_efficiency=False):
    n0 = G.number_of_nodes()
    nodes = list(G.nodes)
    lccs, effs = [], []
    for rep in range(n_reps):
        order = nodes[:]
        random.Random(rep).shuffle(order)
        tr = removal_trace(G, order, with_efficiency=with_efficiency, n_total=n0)
        lccs.append(tr["lcc"].values)
        if with_efficiency:
            effs.append(tr["efficiency"].values)
    out = pd.DataFrame({
        "removed": np.arange(1, n0 + 1),
        "lcc_mean": np.mean(lccs, axis=0),
        "lcc_sd": np.std(lccs, axis=0),
        "lcc_p05": np.percentile(lccs, 5, axis=0),
        "lcc_p95": np.percentile(lccs, 95, axis=0),
    })
    if with_efficiency:
        out["efficiency_mean"] = np.mean(effs, axis=0)
        out["efficiency_sd"] = np.std(effs, axis=0)
    return out


# ---------------------------------------------------------------------------
# Baselines for Task 4
# ---------------------------------------------------------------------------
def read_snap_edgelist(path, comment="#"):
    edges = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(comment):
                continue
            parts = line.split()
            if len(parts) >= 2:
                edges.append((int(parts[0]), int(parts[1])))
    G = nx.Graph()
    G.add_edges_from(edges)
    return G


def bfs_sample(G, n=110, seed=42):
    """Connected induced subgraph of n nodes via BFS from a random seed."""
    rng = random.Random(seed)
    comps = [c for c in nx.connected_components(G) if len(c) >= n]
    if not comps:
        comps = list(nx.connected_components(G))
    comp = max(comps, key=len)
    start = rng.choice(sorted(comp))
    nodes = []
    seen = {start}
    frontier = [start]
    while frontier and len(nodes) < n:
        v = frontier.pop(0)
        nodes.append(v)
        nbrs = [u for u in G.neighbors(v) if u not in seen]
        rng.shuffle(nbrs)
        for u in nbrs:
            if len(seen) < n:
                seen.add(u)
                frontier.append(u)
    return G.subgraph(nodes).copy()


# ---------------------------------------------------------------------------
# IO / plotting
# ---------------------------------------------------------------------------
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_json(obj, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (set,)):
        return sorted(o)
    return str(o)


def save_df(df, path):
    ensure_dir(os.path.dirname(path))
    df.to_csv(path, index=False, encoding="utf-8-sig")


def plot_network(G, partition=None, path=None, title="", seed=42,
                 node_size_base=80, label_nodes=None, figsize=(8, 7)):
    pos = nx.spring_layout(G, seed=seed, weight="weight", k=0.35)
    fig, ax = plt.subplots(figsize=figsize)
    if partition is None:
        colors = "#4C78A8"
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.25, width=0.6)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_size_base,
                               node_color=colors, alpha=0.85)
    else:
        cmap = plt.get_cmap("tab10")
        for i, c in enumerate(partition):
            nx.draw_networkx_nodes(G, pos, nodelist=list(c), ax=ax,
                                   node_size=node_size_base,
                                   node_color=[cmap(i % 10)], alpha=0.85)
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.2, width=0.6)
    if label_nodes:
        lab = {v: f"N{v}" for v in label_nodes if v in G}
        nx.draw_networkx_labels(G, pos, labels=lab, ax=ax, font_size=8,
                                font_color="black")
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    if path:
        ensure_dir(os.path.dirname(path))
        fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return pos
