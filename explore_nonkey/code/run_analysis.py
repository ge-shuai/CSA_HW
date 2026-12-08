# -*- coding: utf-8 -*-
"""非关键节点抓捕能否瓦解 CAVIAR 犯罪网络？

约束式 dismantling 探究：
1. 定义关键节点（共识 Top-5 = 5 名已知关键人物）与非关键池；
2. 比较"全网最优 KPP-Neg"与"非关键池内最优 KPP-Neg"的 LCC 曲线；
3. 检验不同"关键人物豁免"规则下的瓦解成本（保护代价）；
4. 比较非关键池内的多种策略族（贪心 / CI / CoreHD / 割点优先 / 桥接节点 / 随机）；
5. 关键人物 + 非关键节点的混合策略矩阵（32 个子集）；
6. 模拟退火验证小 k 最优性，并给出等人数下的"替代"结果；
7. 层级成本模型与盈亏平衡分析；
8. 11 个阶段的时序分析；
9. 度保持零模型对照；
10. 非关键节点的结构角色刻画（割点、参与系数、条件边际损伤）。

输出：results/*.csv, results/summary.json
"""
import itertools
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(BASE)
sys.path.insert(0, os.path.join(ROOT, "code"))
import common as C  # noqa: E402

DATA = os.path.join(ROOT, "data", "caviar")
OUT = os.path.join(BASE, "results")
FIG = os.path.join(BASE, "figures")
C.ensure_dir(OUT)
C.ensure_dir(FIG)

# ---------------------------------------------------------------------------
# 定义
# ---------------------------------------------------------------------------
KEY5 = [1, 3, 12, 76, 87]            # 共识 Top-5，恰好是 5 名已知关键人物
CONSENSUS_TOP10 = [1, 3, 87, 12, 76, 82, 37, 83, 14, 85]
TIER1 = set(KEY5)
TIER2 = set([82, 37, 83, 14, 85, 89, 8, 41, 9, 86])   # 共识排名 6-15
METRICS = ["degree", "strength", "degree_cent", "betweenness", "betweenness_w",
           "closeness", "closeness_w", "eigenvector", "pagerank", "kcore",
           "h_index"]
THRESHOLDS = (0.5, 0.2, 0.1)
KMAX = 60


def tier_of(v):
    if v in TIER1:
        return "T1"
    if v in TIER2:
        return "T2"
    return "T3"


def kth(trace, th):
    idx = [i for i, x in enumerate(trace) if x <= th]
    return int(idx[0] + 1) if idx else None


def auc_lcc(trace):
    x = np.arange(1, len(trace) + 1, dtype=float)
    y = np.asarray(trace, dtype=float)
    if len(x) < 2:
        return float(y[0]) if len(y) else np.nan
    fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return float(fn(y, x) / (x[-1] - x[0]))


# ---------------------------------------------------------------------------
# 通用 dismantling 过程
# ---------------------------------------------------------------------------
def greedy_sequence(G, allowed, n_total, kmax=KMAX, target=0.0, fixed=()):
    """KPP-Neg 贪心：每步移除使 LCC 最小的候选节点。fixed 为强制先移除的节点。"""
    H = G.copy()
    order, trace, frags, comps = [], [], [], []

    def record(v):
        order.append(v)
        trace.append(C.lcc_fraction(H, n_total))
        frags.append(C.fragmentation(H))
        comps.append(nx.number_connected_components(H) if H.number_of_nodes() else 0)

    for v in fixed:
        H.remove_node(v)
        record(v)
    for _ in range(kmax):
        cand = [v for v in H.nodes if v in allowed]
        if not cand:
            break
        best, bestval = None, None
        for v in cand:
            H.remove_node(v)
            val = C.lcc_fraction(H, n_total)
            H.add_node(v)
            for _, u, d in G.edges(v, data=True):
                if H.has_node(u):
                    H.add_edge(v, u, **d)
            if bestval is None or val < bestval:
                bestval, best = val, v
        H.remove_node(best)
        record(best)
        if bestval <= target:
            break
    return order, np.array(trace, float), np.array(frags, float), np.array(comps, int)


def replay_metrics(G, order, n_total):
    H = G.copy()
    lcc, frag, comps = [], [], []
    for v in order:
        if H.has_node(v):
            H.remove_node(v)
        lcc.append(C.lcc_fraction(H, n_total))
        frag.append(C.fragmentation(H))
        comps.append(nx.number_connected_components(H) if H.number_of_nodes() else 0)
    return np.array(lcc, float), np.array(frag, float), np.array(comps, int)


def ci_scores(G, ell=1):
    deg = dict(G.degree())
    out = {}
    for i in G.nodes:
        ball = nx.single_source_shortest_path_length(G, i, cutoff=ell)
        out[i] = (deg[i] - 1) * sum(deg[j] - 1 for j in ball if j != i)
    return out


def corehd_order(G, allowed, kmax=KMAX):
    """CoreHD 思路：反复移除 2-core 内度最大的节点（限定在 allowed 内）。"""
    H = G.copy()
    order = []
    for _ in range(kmax):
        cand = [v for v in H.nodes if v in allowed]
        if not cand:
            break
        core = nx.k_core(H, 2)
        core_nodes = [v for v in core.nodes if v in allowed] if core.number_of_nodes() else []
        pool = core_nodes if core_nodes else cand
        v = max(pool, key=lambda x: (H.degree(x), -x))
        H.remove_node(v)
        order.append(v)
    return order


def articulation_order(G, allowed):
    arts = set(nx.articulation_points(G))
    nodes = [v for v in G.nodes if v in allowed]
    return sorted(nodes, key=lambda v: (v not in arts, -G.degree(v), v))


def participation_coef(G, cmap):
    out = {}
    for v in G.nodes:
        k = G.degree(v)
        if k == 0:
            out[v] = 0.0
            continue
        cnt = {}
        for u in G.neighbors(v):
            cnt[cmap[u]] = cnt.get(cmap[u], 0) + 1
        out[v] = 1.0 - sum((c / k) ** 2 for c in cnt.values())
    return out


def random_trace_band(G, pool, n_total, kmax, reps, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.zeros((reps, kmax), float)
    for r in range(reps):
        perm = list(pool)
        rng.shuffle(perm)
        H = G.copy()
        for i in range(kmax):
            if H.has_node(perm[i]):
                H.remove_node(perm[i])
            arr[r, i] = C.lcc_fraction(H, n_total)
    return arr.mean(0), np.percentile(arr, 5, axis=0), np.percentile(arr, 95, axis=0)


def random_fixed_k(G, pool, n_total, k, reps, seed=42):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        S = rng.choice(pool, k, replace=False)
        H = G.copy()
        H.remove_nodes_from(S)
        vals.append(C.lcc_fraction(H, n_total))
    return np.array(vals)


def cross_efficiency(G, cmap):
    tot, cnt = 0.0, 0
    nodes = list(G.nodes)
    for i, u in enumerate(nodes):
        for v in nodes[i + 1:]:
            if cmap.get(u) != cmap.get(v):
                try:
                    d = nx.shortest_path_length(G, u, v)
                except nx.NetworkXNoPath:
                    continue
                tot += 1.0 / d
                cnt += 1
    return tot / cnt if cnt else np.nan


# ---------------------------------------------------------------------------
# 模拟退火：固定 k、固定"至多 m 个关键人物"的集合优化
# ---------------------------------------------------------------------------
def sa_tier(G, key_pool, nonkey_pool, k, m, n_total, iters=6000, restarts=2, seed=0):
    def lcc_after(S):
        H = G.copy()
        H.remove_nodes_from(S)
        return C.lcc_fraction(H, n_total)

    best_all = (1.0, None)
    for rs in range(restarts):
        rng = random.Random(seed * 1000 + rs)
        K = set(rng.sample(key_pool, m)) if m > 0 else set()
        Nk = set(rng.sample(nonkey_pool, k - m)) if k - m > 0 else set()
        S = K | Nk
        cur = lcc_after(S)
        best, bestS = cur, set(S)
        T0, T1 = 0.03, 2e-4
        for it in range(iters):
            T = T0 * (T1 / T0) ** (it / max(1, iters - 1))
            if m > 0 and len(Nk) > 0 and rng.random() < 0.5:
                out = rng.choice(sorted(K))
                inn = rng.choice(key_pool)
                if inn in K:
                    continue
                S2 = (S - {out}) | {inn}
                K2, Nk2 = (K - {out}) | {inn}, Nk
            elif len(Nk) > 0:
                out = rng.choice(sorted(Nk))
                inn = rng.choice(nonkey_pool)
                if inn in Nk:
                    continue
                S2 = (S - {out}) | {inn}
                K2, Nk2 = K, (Nk - {out}) | {inn}
            elif m > 0:
                out = rng.choice(sorted(K))
                inn = rng.choice(key_pool)
                if inn in K:
                    continue
                S2 = (S - {out}) | {inn}
                K2, Nk2 = (K - {out}) | {inn}, Nk
            else:
                break
            val = lcc_after(S2)
            if val < cur or rng.random() < np.exp(-(val - cur) / T):
                S, cur, K, Nk = S2, val, K2, Nk2
                if val < best - 1e-12:
                    best, bestS = val, set(S2)
        if best < best_all[0]:
            best_all = (best, bestS)
    return best_all


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    cav = C.load_caviar(DATA)
    G = cav["full"]
    n = G.number_of_nodes()
    m_edges = G.number_of_edges()
    print(f"CAVIAR full: n={n}, m={m_edges}")

    cent = C.centrality_table(G)
    cent["mean_rank"] = cent[[c + "_rank" for c in METRICS]].mean(axis=1)
    cent["consensus_rank"] = cent["mean_rank"].rank(method="min").astype(int)
    top5 = list(cent.nsmallest(5, "consensus_rank")["node"])
    print("consensus top5:", top5)
    assert sorted(top5) == sorted(KEY5), (top5, KEY5)
    cent["tier"] = cent["node"].map(tier_of)
    cent["is_key_actor"] = cent["node"].isin(KEY5)

    # 社区与角色
    part = nx.community.louvain_communities(G, weight=None, seed=42)
    part = sorted(part, key=len, reverse=True)
    cmap = {v: i for i, c in enumerate(part) for v in c}
    pcoef = participation_coef(G, cmap)
    arts = set(nx.articulation_points(G))
    print("communities:", [len(c) for c in part], "| articulation points:", sorted(arts))

    # ---------- A. 单节点损伤与结构角色 ----------
    S0 = {1, 3, 12, 76}                    # 达到 LCC<50% 的最小关键人物组合（SA 发现）
    lcc_S0 = C.lcc_fraction(G.copy().subgraph([v for v in G if v not in S0]), n)
    eff0 = nx.global_efficiency(G)
    ceff0 = cross_efficiency(G, cmap)
    phase_presence = {v: [] for v in G.nodes}
    for p, D in cav["phase_directed"].items():
        Gp = cav["phase"][p]
        for v in Gp.nodes:
            if Gp.degree(v) > 0:
                phase_presence[v].append(p)

    rows = []
    for v in G.nodes:
        H = G.copy()
        H.remove_node(v)
        cond = np.nan
        if v not in S0:
            H2 = G.copy()
            H2.remove_nodes_from(S0)
            l2 = C.lcc_fraction(H2, n)
            H2.remove_node(v)
            cond = l2 - C.lcc_fraction(H2, n)
        rows.append({
            "node": v, "label": f"N{v}",
            "degree": G.degree(v),
            "strength": G.degree(v, weight="weight"),
            "betweenness": cent.set_index("node").loc[v, "betweenness"],
            "betweenness_w": cent.set_index("node").loc[v, "betweenness_w"],
            "pagerank": cent.set_index("node").loc[v, "pagerank"],
            "eigenvector": cent.set_index("node").loc[v, "eigenvector"],
            "closeness": cent.set_index("node").loc[v, "closeness"],
            "consensus_rank": int(cent.set_index("node").loc[v, "consensus_rank"]),
            "mean_rank": float(cent.set_index("node").loc[v, "mean_rank"]),
            "tier": tier_of(v),
            "is_key_actor": v in KEY5,
            "is_articulation": v in arts,
            "community": cmap[v],
            "participation": pcoef[v],
            "lcc_after": C.lcc_fraction(H, n),
            "lcc_drop": 1.0 - C.lcc_fraction(H, n),
            "fragmentation": C.fragmentation(H),
            "components_after": nx.number_connected_components(H),
            "eff_drop": 1.0 - nx.global_efficiency(H) / eff0,
            "cross_eff_drop": 1.0 - cross_efficiency(H, cmap) / ceff0,
            "conditional_lcc_drop": cond,
            "n_phases_active": len(phase_presence[v]),
            "first_phase": phase_presence[v][0] if phase_presence[v] else None,
            "last_phase": phase_presence[v][-1] if phase_presence[v] else None,
        })
    impact = pd.DataFrame(rows)
    impact["conditional_rank"] = impact["conditional_lcc_drop"].rank(
        ascending=False, method="min")
    C.save_df(impact, os.path.join(OUT, "node_impact.csv"))
    print("top conditional non-key targets:",
          impact[~impact.is_key_actor].nlargest(10, "conditional_lcc_drop")[
              ["label", "conditional_lcc_drop", "consensus_rank"]].to_dict("records"))

    # ---------- B. 主曲线：全网 vs 非关键池 ----------
    all_nodes = set(G.nodes)
    nonkey = all_nodes - TIER1
    nonkey_strict = all_nodes - set(CONSENSUS_TOP10)

    order_all, lcc_all, frag_all, comp_all = greedy_sequence(G, all_nodes, n)
    order_nk, lcc_nk, frag_nk, comp_nk = greedy_sequence(G, nonkey, n, kmax=105)
    order_nk_s, lcc_nk_s, frag_nk_s, comp_nk_s = greedy_sequence(
        G, nonkey_strict, n, kmax=100)
    print("greedy all:", order_all[:15])
    print("greedy nonkey:", order_nk[:15])
    print("greedy nonkey strict:", order_nk_s[:15])

    # 随机带
    rnd_nk_mean, rnd_nk_p05, rnd_nk_p95 = random_trace_band(
        G, sorted(nonkey), n, KMAX, reps=200)
    rnd_all_mean, rnd_all_p05, rnd_all_p95 = random_trace_band(
        G, sorted(all_nodes), n, KMAX, reps=200)

    # ---------- C. 非关键池内的策略族 ----------
    ci1 = ci_scores(G, 1)
    ci2 = ci_scores(G, 2)
    broker_order = sorted([v for v in nonkey],
                          key=lambda v: (-pcoef[v], -G.degree(v), v))
    strategies = {
        "greedy_all": order_all,
        "greedy_nonkey": order_nk,
        "greedy_nonkey_strict": order_nk_s,
        "degree_nonkey": sorted(nonkey, key=lambda v: (-G.degree(v), v)),
        "ci1_nonkey": sorted(nonkey, key=lambda v: (-ci1[v], v)),
        "ci2_nonkey": sorted(nonkey, key=lambda v: (-ci2[v], v)),
        "corehd_nonkey": corehd_order(G, nonkey),
        "artic_nonkey": articulation_order(G, nonkey),
        "broker_nonkey": broker_order,
    }
    curves = []
    smetrics = []
    for name, order in strategies.items():
        if name == "greedy_all":
            lcc, frag, comps = lcc_all, frag_all, comp_all
        elif name == "greedy_nonkey":
            lcc, frag, comps = lcc_nk, frag_nk, comp_nk
        elif name == "greedy_nonkey_strict":
            lcc, frag, comps = lcc_nk_s, frag_nk_s, comp_nk_s
        else:
            lcc, frag, comps = replay_metrics(G, order, n)
        for i in range(len(order)):
            curves.append({"strategy": name, "removed": i + 1,
                           "lcc": float(lcc[i]), "fragmentation": float(frag[i]),
                           "components": int(comps[i])})
        def at(k):
            return float(lcc[k - 1]) if len(lcc) >= k else np.nan
        smetrics.append({
            "strategy": name,
            "lcc_at_3": at(3), "lcc_at_5": at(5), "lcc_at_7": at(7),
            "lcc_at_10": at(10), "lcc_at_20": at(20),
            "frag_at_5": float(frag[4]) if len(frag) >= 5 else np.nan,
            "frag_at_7": float(frag[6]) if len(frag) >= 7 else np.nan,
            "comps_at_7": int(comps[6]) if len(comps) >= 7 else np.nan,
            "k50": kth(lcc, 0.5), "k20": kth(lcc, 0.2), "k10": kth(lcc, 0.1),
            "auc_lcc": auc_lcc(lcc),
            "order_head": " ".join(f"N{v}" for v in order[:10]),
        })
    # 随机策略族
    for name, mean, p05, p95 in [
            ("random_nonkey", rnd_nk_mean, rnd_nk_p05, rnd_nk_p95),
            ("random_all", rnd_all_mean, rnd_all_p05, rnd_all_p95)]:
        for i in range(KMAX):
            curves.append({"strategy": name, "removed": i + 1,
                           "lcc": float(mean[i]), "fragmentation": np.nan,
                           "components": np.nan})
        def at(k):
            return float(mean[k - 1]) if len(mean) >= k else np.nan
        smetrics.append({
            "strategy": name,
            "lcc_at_3": at(3), "lcc_at_5": at(5), "lcc_at_7": at(7),
            "lcc_at_10": at(10), "lcc_at_20": at(20),
            "frag_at_5": np.nan, "frag_at_7": np.nan, "comps_at_7": np.nan,
            "k50": kth(mean, 0.5), "k20": kth(mean, 0.2), "k10": kth(mean, 0.1),
            "auc_lcc": auc_lcc(mean), "order_head": "",
        })
    C.save_df(pd.DataFrame(curves), os.path.join(OUT, "curves_main.csv"))
    sdf = pd.DataFrame(smetrics)
    C.save_df(sdf, os.path.join(OUT, "strategy_metrics.csv"))
    print(sdf[["strategy", "lcc_at_5", "lcc_at_7", "k50", "k20", "k10"]].to_string(index=False))

    # ---------- D. 随机零分布（固定 k） ----------
    rr = []
    for k in [3, 5, 7, 10, 15, 20]:
        vals = random_fixed_k(G, sorted(nonkey), n, k, reps=3000)
        rr.append({"k": k, "mean": vals.mean(), "sd": vals.std(),
                   "p01": np.percentile(vals, 1), "p05": np.percentile(vals, 5),
                   "min": vals.min(), "max": vals.max()})
    C.save_df(pd.DataFrame(rr), os.path.join(OUT, "random_nonkey_fixed.csv"))

    # ---------- E. 混合策略矩阵（全部 32 个关键人物子集） ----------
    mix_rows = []
    for m in range(6):
        for sub in itertools.combinations(KEY5, m):
            o, t, f, c = greedy_sequence(
                G, nonkey, n, kmax=KMAX, target=0.1, fixed=sub)
            k50, k20, k10 = kth(t, 0.5), kth(t, 0.2), kth(t, 0.1)
            def tiers_in(k):
                if not k:
                    return {"T1": 0, "T2": 0, "T3": 0}
                return {x: sum(1 for v in o[:k] if tier_of(v) == x)
                        for x in ("T1", "T2", "T3")}
            tr50, tr20, tr10 = tiers_in(k50), tiers_in(k20), tiers_in(k10)
            mix_rows.append({
                "m": m, "fixed": "+".join(f"N{v}" for v in sub) if sub else "-",
                "total_to_k10": len(o), "nonkey_part": len(o) - m,
                "k50": k50, "k20": k20, "k10": k10,
                "lcc_at_fixed": float(t[max(0, m - 1)]) if m > 0 else np.nan,
                "T1_at_k50": tr50["T1"], "T2_at_k50": tr50["T2"],
                "T3_at_k50": tr50["T3"],
                "T1_at_k20": tr20["T1"], "T2_at_k20": tr20["T2"],
                "T3_at_k20": tr20["T3"],
                "T1_at_k10": tr10["T1"], "T2_at_k10": tr10["T2"],
                "T3_at_k10": tr10["T3"],
                "order_head": " ".join(f"N{v}" for v in o[:14]),
                "order_full": " ".join(f"N{v}" for v in o),
            })
    mix = pd.DataFrame(mix_rows)
    C.save_df(mix, os.path.join(OUT, "mixed_matrix.csv"))
    print("\nbest mixed by m (k50):")
    print(mix.sort_values(["m", "k50", "lcc_at_fixed"]).groupby("m").head(1)[
        ["m", "fixed", "k50", "k20", "k10", "T1_at_k50", "T2_at_k50"]].to_string(index=False))

    # ---------- F. 模拟退火：等人数下的最优与"替代" ----------
    sa_rows = []
    key_pool = list(KEY5)
    for k in range(3, 9):
        for m in range(0, min(k, 5) + 1):
            b, S = sa_tier(G, key_pool, sorted(nonkey), k, m, n,
                           iters=6000, restarts=2, seed=k * 10 + m)
            if S is None:
                continue
            sa_rows.append({
                "k": k, "m_key": m, "lcc": float(b),
                "n_key": sum(1 for v in S if v in TIER1),
                "set": " ".join(f"N{v}" for v in sorted(S)),
                "order_head": " ".join(f"N{v}" for v in sorted(S)),
            })
    sa = pd.DataFrame(sa_rows)
    C.save_df(sa, os.path.join(OUT, "sa_constrained.csv"))
    print("\nbest SA by k (min over m):")
    print(sa.sort_values(["k", "lcc"]).groupby("k").head(1)[
        ["k", "m_key", "lcc", "set"]].to_string(index=False))

    # ---------- G. 时序分析 ----------
    phase_rows = []
    for p in C.PHASES:
        Gp = cav["phase"][p]
        np_ = Gp.number_of_nodes()
        if np_ < 8:
            continue
        keys_p = [v for v in KEY5 if v in Gp]
        pool_p = set(Gp.nodes) - set(keys_p)
        o_u, t_u, _, _ = greedy_sequence(Gp, set(Gp.nodes), np_, kmax=60, target=0.1)
        o_n, t_n, _, _ = greedy_sequence(Gp, pool_p, np_, kmax=60, target=0.1)
        degs = np.array([d for _, d in Gp.degree()], float)
        cent_d = ((degs.max() - degs).sum() / ((np_ - 1) * (np_ - 2))) if np_ > 2 else 0.0
        part_p = nx.community.louvain_communities(Gp, weight=None, seed=42)
        q = nx.community.modularity(Gp, part_p, weight=None)
        k50u, k50n = kth(t_u, 0.5), kth(t_n, 0.5)
        k20u, k20n = kth(t_u, 0.2), kth(t_n, 0.2)
        first_n = o_n[0] if o_n else None
        first_n_local_rank = None
        if first_n is not None:
            order_deg = sorted(Gp.nodes, key=lambda v: -Gp.degree(v))
            first_n_local_rank = order_deg.index(first_n) + 1
        phase_rows.append({
            "phase": p, "phase_idx": int(p.replace("phase", "")),
            "n": np_, "m": Gp.number_of_edges(),
            "lcc0": C.lcc_fraction(Gp, np_),
            "degree_centralization": float(cent_d),
            "modularity": float(q),
            "k50_uncon": k50u, "k50_nonkey": k50n,
            "k20_uncon": k20u, "k20_nonkey": k20n,
            "premium_50": (k50n / k50u) if (k50u and k50n) else np.nan,
            "premium_20": (k20n / k20u) if (k20u and k20n) else np.nan,
            "first_nonkey": f"N{first_n}" if first_n else None,
            "first_nonkey_local_degree_rank": first_n_local_rank,
            "keys_present": " ".join(f"N{v}" for v in keys_p),
            "uncon_head": " ".join(f"N{v}" for v in o_u[:6]),
            "nonkey_head": " ".join(f"N{v}" for v in o_n[:6]),
        })
    ph = pd.DataFrame(phase_rows)
    C.save_df(ph, os.path.join(OUT, "phase_dismantling.csv"))
    print("\nphase dismantling:")
    print(ph[["phase", "n", "degree_centralization", "k50_uncon", "k50_nonkey",
              "premium_50", "first_nonkey", "first_nonkey_local_degree_rank"]].to_string(index=False))

    # ---------- H. 度保持零模型 ----------
    null_rows = []
    for r in range(20):
        Hn = C.rewire_degree_preserving(G, seed=100 + r, weight_shuffle=True)
        o_u, t_u, _, _ = greedy_sequence(Hn, set(Hn.nodes), n, kmax=60, target=0.1)
        o_n, t_n, _, _ = greedy_sequence(Hn, set(Hn.nodes) - TIER1, n, kmax=80, target=0.1)
        null_rows.append({
            "rep": r,
            "k50_uncon": kth(t_u, 0.5), "k20_uncon": kth(t_u, 0.2),
            "k50_nonkey": kth(t_n, 0.5), "k20_nonkey": kth(t_n, 0.2),
            "lcc5_uncon": float(t_u[4]) if len(t_u) > 4 else np.nan,
            "lcc5_nonkey": float(t_n[4]) if len(t_n) > 4 else np.nan,
            "lcc10_nonkey": float(t_n[9]) if len(t_n) > 9 else np.nan,
            "premium_50": (kth(t_n, 0.5) / kth(t_u, 0.5))
            if (kth(t_u, 0.5) and kth(t_n, 0.5)) else np.nan,
        })
    nul = pd.DataFrame(null_rows)
    C.save_df(nul, os.path.join(OUT, "null_model.csv"))
    print("\nnull premium_50: mean %.2f sd %.2f | CAVIAR %.2f" % (
        nul.premium_50.mean(), nul.premium_50.std(),
        (kth(lcc_nk, 0.5) / kth(lcc_all, 0.5))))

    # ---------- I. 盈亏平衡 / 层级成本 ----------
    # 候选策略：对每个目标阈值，取"达到该阈值的最优方案"（混合矩阵 + SA + 非关键贪心）
    candidates = {}

    def add_candidate(name, order, k, lcc_val):
        if not k or k > len(order):
            return
        nodes = order[:k]
        counts = {x: sum(1 for v in nodes if tier_of(v) == x) for x in ("T1", "T2", "T3")}
        candidates[name] = {
            "name": name, "k": k, "lcc": float(lcc_val),
            "n_T1": counts["T1"], "n_T2": counts["T2"], "n_T3": counts["T3"],
            "set": " ".join(f"N{v}" for v in nodes),
        }

    # 非关键专抓
    add_candidate("nonkey_only_k50", order_nk, kth(lcc_nk, 0.5), lcc_nk[kth(lcc_nk, 0.5) - 1])
    add_candidate("nonkey_only_k20", order_nk, kth(lcc_nk, 0.2), lcc_nk[kth(lcc_nk, 0.2) - 1]) \
        if kth(lcc_nk, 0.2) else None
    # 混合矩阵中最优的每个 m
    for m in range(6):
        sub = mix[mix.m == m]
        for th, col in [("k50", "k50"), ("k20", "k20")]:
            best = sub.dropna(subset=[col]).sort_values([col, "lcc_at_fixed"]).head(1)
            if len(best):
                row = best.iloc[0]
                name = f"mix_m{m}_{th}"
                candidates[name] = {
                    "name": name, "k": int(row[col]),
                    "lcc": np.nan,          # 由构造保证达到阈值
                    "n_T1": int(row[f"T1_at_{th}"]), "n_T2": int(row[f"T2_at_{th}"]),
                    "n_T3": int(row[f"T3_at_{th}"]),
                    "set": row["order_head"],
                }
    # SA 小 k：所有达到阈值的 (k, m) 组合都纳入候选（不只取每个 k 的 LCC 最小者）
    for th in (0.5, 0.2):
        for _, r in sa.iterrows():
            if r.lcc <= th + 1e-9:
                add_candidate(
                    f"sa_k{int(r.k)}_m{int(r.m_key)}_{'50' if th == 0.5 else '20'}",
                    [int(x[1:]) for x in r.set.split()], int(r.k), float(r.lcc))
    cand = pd.DataFrame(candidates.values())
    C.save_df(cand, os.path.join(OUT, "breakeven_candidates.csv"))

    # 对 LCC 50% 目标画 (r2,r3)->最优策略 的区域
    grid = []
    c50 = cand[cand.k > 0].copy()
    c50 = c50[~c50["name"].str.contains("k20|_k[0-9]+_20")]
    for r2 in np.linspace(0, 1, 41):
        for r3 in np.linspace(0, r2, 21):
            best_name, best_cost = None, np.inf
            for _, row in c50.iterrows():
                cost = row.n_T1 + row.n_T2 * r2 + row.n_T3 * r3
                if cost < best_cost - 1e-12:
                    best_cost, best_name = cost, row.name
            grid.append({"r2": r2, "r3": r3, "best": best_name, "cost": best_cost})
    C.save_df(pd.DataFrame(grid), os.path.join(OUT, "breakeven_grid.csv"))

    # ---------- J. 汇总 ----------
    top_cond = impact[~impact.is_key_actor].nlargest(12, "conditional_lcc_drop")
    summary = {
        "n_nodes": n, "n_edges": m_edges,
        "key5": KEY5, "key_tier2": sorted(TIER2),
        "greedy_all_order": [int(v) for v in order_all[:20]],
        "greedy_nonkey_order": [int(v) for v in order_nk[:20]],
        "greedy_all_k": {"k50": kth(lcc_all, 0.5), "k20": kth(lcc_all, 0.2),
                         "k10": kth(lcc_all, 0.1)},
        "greedy_nonkey_k": {"k50": kth(lcc_nk, 0.5), "k20": kth(lcc_nk, 0.2),
                            "k10": kth(lcc_nk, 0.1)},
        "greedy_nonkey_strict_k": {"k50": kth(lcc_nk_s, 0.5), "k20": kth(lcc_nk_s, 0.2),
                                   "k10": kth(lcc_nk_s, 0.1)},
        "premium_k50": (kth(lcc_nk, 0.5) / kth(lcc_all, 0.5)),
        "premium_k20": (kth(lcc_nk, 0.2) / kth(lcc_all, 0.2))
        if kth(lcc_nk, 0.2) and kth(lcc_all, 0.2) else None,
        "lcc_at_5": {"all": float(lcc_all[4]), "nonkey": float(lcc_nk[4]),
                     "random_nonkey_mean": float(rnd_nk_mean[4])},
        "single_node_top": impact.nlargest(5, "lcc_drop")[
            ["label", "lcc_drop", "consensus_rank"]].to_dict("records"),
        "conditional_top": top_cond[["label", "conditional_lcc_drop", "consensus_rank",
                                     "degree", "is_articulation"]].to_dict("records"),
        "sa_best_by_k": sa.sort_values(["k", "lcc"]).groupby("k").head(1)[
            ["k", "lcc", "set"]].to_dict("records"),
        "phase": ph.to_dict("records"),
        "null_premium_mean": float(nul.premium_50.mean()),
        "null_premium_sd": float(nul.premium_50.std()),
        "community_sizes": [len(c) for c in part],
        "degree_centralization": float(
            ((np.array([d for _, d in G.degree()]).max()
              - np.array([d for _, d in G.degree()])).sum()) / ((n - 1) * (n - 2))),
    }
    C.save_json(summary, os.path.join(OUT, "summary.json"))
    print("\nDone. Results in", OUT)


if __name__ == "__main__":
    main()
