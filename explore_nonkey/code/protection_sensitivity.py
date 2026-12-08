# -*- coding: utf-8 -*-
"""保护范围敏感性：保护 N1 / 3 名最高层 / 5 名关键人物 / Top-10 时的 k*。"""
import os
import sys

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(BASE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, BASE)
import common as C          # noqa: E402
import run_analysis as R    # noqa: E402

DATA = os.path.join(ROOT, "data", "caviar")
OUT = os.path.join(BASE, "results")


def main():
    cav = C.load_caviar(DATA)
    G = cav["full"]
    n = G.number_of_nodes()
    key5 = [1, 3, 12, 76, 87]
    schemes = [
        ("protect N1", {1}),
        ("protect leaders {N1,N3,N12}", {1, 3, 12}),
        ("protect K5", set(key5)),
        ("protect consensus Top10", set(R.CONSENSUS_TOP10)),
    ]
    rows = []
    for name, prot in schemes:
        allowed = set(G.nodes) - prot
        o, t, f, c = R.greedy_sequence(G, allowed, n, kmax=110, target=0.1)
        rows.append({
            "scheme": name, "protected": len(prot),
            "k50": R.kth(t, 0.5), "k20": R.kth(t, 0.2), "k10": R.kth(t, 0.1),
            "first": " ".join(f"N{v}" for v in o[:8]),
        })
    df = pd.DataFrame(rows)
    C.save_df(df, os.path.join(OUT, "protection_sensitivity.csv"))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
