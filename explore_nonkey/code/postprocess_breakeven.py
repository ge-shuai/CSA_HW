# -*- coding: utf-8 -*-
"""重建盈亏平衡候选表（修正 SA 候选只取每 k 最小值的缺陷）。

读取 run_analysis.py 生成的 mixed_matrix.csv / sa_constrained.csv，
重新计算 32 个混合策略的精确 LCC（k50/k20），并把所有 (k,m) 组合纳入候选。
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(BASE)
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(ROOT, "code"))
import common as C          # noqa: E402
import run_analysis as R    # noqa: E402

DATA = os.path.join(ROOT, "data", "caviar")
OUT = os.path.join(BASE, "results")

KEY5 = R.KEY5
THRESH = {"50": 0.5, "20": 0.2, "10": 0.1}


def tier_counts(nodes):
    return {x: sum(1 for v in nodes if R.tier_of(v) == x) for x in ("T1", "T2", "T3")}


def main():
    cav = C.load_caviar(DATA)
    G = cav["full"]
    n = G.number_of_nodes()
    nonkey = set(G.nodes) - set(KEY5)

    rows = []
    # ---- 32 个混合子集，重新计算精确轨迹 ----
    for m in range(6):
        for sub in itertools.combinations(KEY5, m):
            o, t, f, c = R.greedy_sequence(G, nonkey, n, kmax=60, target=0.1,
                                           fixed=list(sub))
            row = {"m": m, "fixed": "+".join(f"N{v}" for v in sub) if sub else "-"}
            for tag, th in THRESH.items():
                k = R.kth(t, th)
                row[f"k{tag}"] = k
                row[f"lcc_k{tag}"] = float(t[k - 1]) if k else np.nan
                if k:
                    tc = tier_counts(o[:k])
                    row[f"T1_k{tag}"], row[f"T2_k{tag}"], row[f"T3_k{tag}"] = \
                        tc["T1"], tc["T2"], tc["T3"]
                    row[f"set_k{tag}"] = " ".join(f"N{v}" for v in o[:k])
                else:
                    row[f"T1_k{tag}"] = row[f"T2_k{tag}"] = row[f"T3_k{tag}"] = np.nan
                    row[f"set_k{tag}"] = ""
            rows.append(row)
    mix = pd.DataFrame(rows)
    C.save_df(mix, os.path.join(OUT, "mixed_summary.csv"))

    # ---- 非关键专抓（扩展曲线）----
    o_nk, t_nk, _, _ = R.greedy_sequence(G, nonkey, n, kmax=105)
    sa = pd.read_csv(os.path.join(OUT, "sa_constrained.csv"))

    cand = []
    for tag, th in THRESH.items():
        k = R.kth(t_nk, th)
        if k:
            tc = tier_counts(o_nk[:k])
            cand.append({"target": tag, "name": "nonkey_only", "k": k,
                         "lcc": float(t_nk[k - 1]), "n_T1": tc["T1"],
                         "n_T2": tc["T2"], "n_T3": tc["T3"],
                         "set": " ".join(f"N{v}" for v in o_nk[:k])})
    for _, r in mix.iterrows():
        for tag in THRESH:
            k = r[f"k{tag}"]
            if pd.notna(k) and k:
                cand.append({"target": tag, "name": f"mix_m{int(r.m)}",
                             "k": int(k), "lcc": float(r[f"lcc_k{tag}"]),
                             "n_T1": int(r[f"T1_k{tag}"]),
                             "n_T2": int(r[f"T2_k{tag}"]),
                             "n_T3": int(r[f"T3_k{tag}"]),
                             "set": r[f"set_k{tag}"]})
    for _, r in sa.iterrows():
        nodes = [int(x[1:]) for x in str(r["set"]).split()]
        tc = tier_counts(nodes)
        for tag, th in THRESH.items():
            if r.lcc <= th + 1e-9:
                cand.append({"target": tag, "name": f"sa_k{int(r.k)}_m{int(r.m_key)}",
                             "k": int(r.k), "lcc": float(r.lcc),
                             "n_T1": tc["T1"], "n_T2": tc["T2"], "n_T3": tc["T3"],
                             "set": r["set"]})
    cand = pd.DataFrame(cand)
    # 同目标、同层级构成：保留 k 最小的
    cand = cand.sort_values(["target", "k"]).drop_duplicates(
        subset=["target", "n_T1", "n_T2", "n_T3"]).reset_index(drop=True)
    C.save_df(cand, os.path.join(OUT, "breakeven_candidates.csv"))
    print(cand.to_string(index=False))

    # ---- 盈亏平衡区间（r3=0.3）----
    print("\n盈亏平衡（r3=0.3）：")
    for tag in THRESH:
        sub = cand[cand.target == tag]
        if not len(sub):
            continue
        r2s = np.linspace(0, 1, 501)
        costs = (sub.n_T1.values[:, None]
                 + sub.n_T2.values[:, None] * r2s[None, :]
                 + sub.n_T3.values[:, None] * 0.3)
        win = np.argmin(costs, axis=0)
        print(f"  LCC<={THRESH[tag]:.0%}:")
        cur = None
        for j, i in enumerate(win):
            if i != cur:
                if cur is not None:
                    print(f"    r2 in [{start:.3f}, {r2s[j-1]:.3f}] -> {sub.iloc[cur]['name']}"
                          f" (k={int(sub.iloc[cur]['k'])}, "
                          f"{int(sub.iloc[cur]['n_T1'])}T1+{int(sub.iloc[cur]['n_T2'])}T2"
                          f"+{int(sub.iloc[cur]['n_T3'])}T3)")
                start = r2s[j]
                cur = i
        print(f"    r2 in [{start:.3f}, 1.000] -> {sub.iloc[cur]['name']}"
              f" (k={int(sub.iloc[cur]['k'])}, "
              f"{int(sub.iloc[cur]['n_T1'])}T1+{int(sub.iloc[cur]['n_T2'])}T2"
              f"+{int(sub.iloc[cur]['n_T3'])}T3)")


if __name__ == "__main__":
    main()
