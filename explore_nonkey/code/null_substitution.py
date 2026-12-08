# -*- coding: utf-8 -*-
"""零模型检验：在度保持重连网络上，"4 关键 + 1 非关键"是否仍优于"5 关键"？

对每个零模型网络，穷举 5 种"去掉 1 名关键人物"的方式 × 105 个非关键节点，
取 LCC 最小的组合，与直接移除 5 名关键人物比较。
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
import networkx as nx

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(BASE)
sys.path.insert(0, os.path.join(ROOT, "code"))
import common as C  # noqa: E402

DATA = os.path.join(ROOT, "data", "caviar")
OUT = os.path.join(BASE, "results")
KEY5 = [1, 3, 12, 76, 87]


def lcc(G, n_total):
    return C.lcc_fraction(G, n_total)


def best_4p1(G, nonkey, n_total):
    best = (1.0, None)
    for drop in KEY5:
        keep = [v for v in KEY5 if v != drop]
        H = G.copy()
        H.remove_nodes_from(keep)
        for v in nonkey:
            H.remove_node(v)
            val = lcc(H, n_total)
            H.add_node(v)
            for _, u, d in G.edges(v, data=True):
                if H.has_node(u):
                    H.add_edge(v, u, **d)
            if val < best[0]:
                best = (val, tuple(keep) + (v,))
    return best


def main():
    cav = C.load_caviar(DATA)
    G = cav["full"]
    n = G.number_of_nodes()
    nonkey = [v for v in G.nodes if v not in KEY5]

    rows = []
    # CAVIAR 原图
    H = G.copy()
    H.remove_nodes_from(KEY5)
    lcc5 = lcc(H, n)
    b4, S4 = best_4p1(G, nonkey, n)
    rows.append({"rep": "CAVIAR", "lcc_5key": lcc5, "lcc_best_4p1": b4,
                 "diff_4p1_minus_5key": b4 - lcc5,
                 "best_set": " ".join(f"N{v}" for v in sorted(S4))})
    print("CAVIAR: 5key", lcc5, "best 4+1", b4, S4)

    for r in range(20):
        Hn = C.rewire_degree_preserving(G, seed=100 + r, weight_shuffle=True)
        H = Hn.copy()
        H.remove_nodes_from(KEY5)
        l5 = lcc(H, n)
        b4, S4 = best_4p1(Hn, nonkey, n)
        rows.append({"rep": r, "lcc_5key": l5, "lcc_best_4p1": b4,
                     "diff_4p1_minus_5key": b4 - l5,
                     "best_set": " ".join(f"N{v}" for v in sorted(S4))})
    df = pd.DataFrame(rows)
    C.save_df(df, os.path.join(OUT, "null_substitution.csv"))
    nulls = df[df.rep != "CAVIAR"]
    print("null: 4+1 better than 5key in", int((nulls.diff_4p1_minus_5key < 0).sum()),
          "/", len(nulls))
    print("null diff mean %.4f sd %.4f" % (nulls.diff_4p1_minus_5key.mean(),
                                           nulls.diff_4p1_minus_5key.std()))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
