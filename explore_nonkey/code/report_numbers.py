# -*- coding: utf-8 -*-
"""汇总报告所需的精确数字：代表性集合的功能损伤、显著性、时序相关。"""
import os
import sys

import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import spearmanr, norm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(BASE)
sys.path.insert(0, os.path.join(ROOT, "code"))
import common as C  # noqa: E402

DATA = os.path.join(ROOT, "data", "caviar")
OUT = os.path.join(BASE, "results")


def eff_sum(H, all_nodes, cross_only=False, cmap=None):
    """对原始节点对求和 1/d；被移除的端点贡献 0（避免"平均剩余对"的选择效应）。"""
    tot = 0.0
    present = [v for v in all_nodes if H.has_node(v)]
    for i, u in enumerate(present):
        for v in present[i + 1:]:
            if cross_only and cmap.get(u) == cmap.get(v):
                continue
            try:
                d = nx.shortest_path_length(H, u, v)
            except nx.NetworkXNoPath:
                continue
            tot += 1 / d
    return tot


def main():
    cav = C.load_caviar(DATA)
    G = cav["full"]
    n = G.number_of_nodes()
    part = sorted(nx.community.louvain_communities(G, weight=None, seed=42),
                  key=len, reverse=True)
    cmap = {v: i for i, c in enumerate(part) for v in c}
    all_nodes = list(G.nodes)
    E0 = eff_sum(G, all_nodes)
    CE0 = eff_sum(G, all_nodes, cross_only=True, cmap=cmap)

    sets = {
        "top4_key": [1, 3, 12, 76],
        "top5_key": [1, 3, 12, 76, 87],
        "nonkey7_bridge": [37, 41, 89, 82, 81, 96, 103],
        "mixed_3key_2nonkey": [1, 12, 13, 82, 87],
        "mixed_4key_1nonkey_N8": [1, 3, 8, 12, 76],
        "mixed_4key_2nonkey": [1, 3, 8, 12, 87, 89],
        "mixed_2key_4nonkey": [1, 12, 14, 37, 41, 82],
        "mixed_3key_2nonkey_alt": [1, 3, 12, 83, 8],
    }
    # 非关键 38 人
    nk = pd.read_csv(os.path.join(OUT, "breakeven_candidates.csv"))
    s38 = nk[(nk.target == 50) & (nk.name == "nonkey_only")].iloc[0]["set"]
    sets["nonkey_only_38"] = [int(x[1:]) for x in str(s38).split()]

    rows = []
    for name, S in sets.items():
        H = G.copy()
        H.remove_nodes_from([v for v in S if H.has_node(v)])
        comps = sorted(nx.connected_components(H), key=len, reverse=True)
        rows.append({
            "name": name, "k": len(S),
            "lcc": C.lcc_fraction(H, n),
            "fragmentation": C.fragmentation(H),
            "components": len(comps),
            "largest": len(comps[0]) if comps else 0,
            "efficiency_sum": eff_sum(H, all_nodes),
            "eff_retention": eff_sum(H, all_nodes) / E0,
            "cross_eff_sum": eff_sum(H, all_nodes, cross_only=True, cmap=cmap),
            "cross_retention": eff_sum(H, all_nodes, cross_only=True, cmap=cmap) / CE0,
            "set": " ".join(f"N{v}" for v in S),
        })
    df = pd.DataFrame(rows)
    C.save_df(df, os.path.join(OUT, "set_metrics.csv"))
    print(df.to_string(index=False))

    # 显著性：非关键 5 人最优 vs 随机非关键 5 人
    rnd = pd.read_csv(os.path.join(OUT, "random_nonkey_fixed.csv"))
    sm = pd.read_csv(os.path.join(OUT, "strategy_metrics.csv")).set_index("strategy")
    r5 = rnd[rnd.k == 5].iloc[0]
    best5 = sm.loc["greedy_nonkey", "lcc_at_5"]
    z = (best5 - r5["mean"]) / r5["sd"]
    print(f"\nnonkey 5-set: best={best5:.4f}, random mean={r5['mean']:.4f} "
          f"sd={r5['sd']:.4f}, z={z:.2f}, p={norm.cdf(z):.2e}")

    # 时序相关
    ph = pd.read_csv(os.path.join(OUT, "phase_dismantling.csv"))
    for a, b in [("degree_centralization", "premium_50"),
                 ("phase_idx", "premium_50"),
                 ("modularity", "premium_50")]:
        rho, p = spearmanr(ph[a], ph[b], nan_policy="omit")
        print(f"phase Spearman {a} vs {b}: rho={rho:.3f}, p={p:.3f}")

    # 零模型替代检验
    ns = pd.read_csv(os.path.join(OUT, "null_substitution.csv"))
    nulls = ns[ns.rep != "CAVIAR"]
    print(f"null substitution: 4+1 better in {(nulls.diff_4p1_minus_5key < 0).sum()}/"
          f"{len(nulls)}; mean diff={nulls.diff_4p1_minus_5key.mean():.4f}, "
          f"sd={nulls.diff_4p1_minus_5key.std():.4f}")


if __name__ == "__main__":
    main()
