# -*- coding: utf-8 -*-
"""Task 5: link prediction / hidden-tie discovery.

Two evaluations:
1. Static 10-fold edge cross-validation on the full network ("missing edges").
2. Temporal forward prediction: train on phase t, predict new ties in phase t+1.
3. Extension: tie survival (will an existing tie persist to the next phase?).

The temporal task is the honest analogue of "predict hidden co-conspirators";
the static task is easier and is reported as a contrast.
"""
import os
import sys
import json
import math
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import KFold
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(__file__))
import common as C

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "caviar")
OUT = os.path.join(BASE, "results", "task5")
FIG = os.path.join(BASE, "figures", "task5")
C.ensure_dir(OUT)
C.ensure_dir(FIG)

PREDICTORS = ["cn", "jaccard", "aa", "ra", "pa", "wcn"]


def pair_features(G, u, v):
    nu = set(G.neighbors(u))
    nv = set(G.neighbors(v))
    common = nu & nv
    du, dv = G.degree(u), G.degree(v)
    cn = len(common)
    jac = cn / len(nu | nv) if (nu | nv) else 0.0
    aa = sum(1.0 / math.log(G.degree(w)) for w in common if G.degree(w) > 1)
    ra = sum(1.0 / G.degree(w) for w in common if G.degree(w) > 0)
    pa = du * dv
    wcn = 0.0
    for w in common:
        wuw = G[u][w].get("weight", 1.0) if G.has_edge(u, w) else 1.0
        wwv = G[w][v].get("weight", 1.0) if G.has_edge(w, v) else 1.0
        wcn += wuw + wwv
    return {"cn": cn, "jaccard": jac, "aa": aa, "ra": ra, "pa": pa, "wcn": wcn}


def score_pairs(G, pairs):
    out = {k: [] for k in PREDICTORS}
    for u, v in pairs:
        f = pair_features(G, u, v)
        for k in PREDICTORS:
            out[k].append(f[k])
    return out


def evaluate(labels, scores):
    row = {}
    for k, v in scores.items():
        row[k + "_auc"] = roc_auc_score(labels, v)
        row[k + "_ap"] = average_precision_score(labels, v)
    return row


def main():
    cav = C.load_caviar(DATA)
    G = cav["full"]
    nodes = sorted(G.nodes)
    m = G.number_of_edges()

    # ---------- 1. static 10-fold CV ----------
    edges = list(G.edges)
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    fold_rows = []
    for fold, (tr_idx, te_idx) in enumerate(kf.split(edges), start=1):
        Gtr = nx.Graph()
        Gtr.add_nodes_from(G.nodes)
        for i in tr_idx:
            u, v = edges[i]
            Gtr.add_edge(u, v, weight=G[u][v].get("weight", 1.0))
        pos = [edges[i] for i in te_idx]
        pos_set = {frozenset(e) for e in pos}
        neg = [(u, v) for i, u in enumerate(nodes) for v in nodes[i + 1:]
               if not Gtr.has_edge(u, v) and frozenset((u, v)) not in pos_set]
        labels = [1] * len(pos) + [0] * len(neg)
        scores = score_pairs(Gtr, pos + neg)
        scores["random"] = list(np.random.default_rng(fold).random(len(labels)))
        row = {"fold": fold, "n_pos": len(pos), "n_neg": len(neg)}
        row.update(evaluate(labels, scores))
        fold_rows.append(row)
    static_df = pd.DataFrame(fold_rows)
    static_df.to_csv(os.path.join(OUT, "static_cv_by_fold.csv"), index=False,
                     encoding="utf-8-sig")
    static_mean = static_df.drop(columns=["fold", "n_pos", "n_neg"]).mean().to_dict()

    # ---------- 2. temporal new-tie prediction ----------
    temporal_rows = []
    for t in range(1, 11):
        Gtr = cav["phase"][f"phase{t}"]
        Gte = cav["phase"][f"phase{t+1}"]
        common = sorted(set(Gtr.nodes) & set(Gte.nodes))
        train_edges = {frozenset(e) for e in Gtr.subgraph(common).edges}
        test_edges = {frozenset(e) for e in Gte.subgraph(common).edges}
        pos = [tuple(e) for e in test_edges - train_edges]
        # candidate pairs not already in train
        cand = [(u, v) for i, u in enumerate(common) for v in common[i + 1:]
                if frozenset((u, v)) not in train_edges]
        neg = [p for p in cand if frozenset(p) not in test_edges]
        if len(pos) < 3 or len(neg) < 3:
            continue
        labels = [1] * len(pos) + [0] * len(neg)
        scores = score_pairs(Gtr, pos + neg)
        scores["random"] = list(np.random.default_rng(t).random(len(labels)))
        row = {"t": t, "n_common": len(common), "n_pos": len(pos),
               "n_neg": len(neg),
               "pos_with_N1": sum(1 for u, v in pos if u == 1 or v == 1) / len(pos),
               "pos_with_key": sum(1 for u, v in pos
                                   if u in C.KEY_ACTOR_IDS or v in C.KEY_ACTOR_IDS) / len(pos)}
        row.update(evaluate(labels, scores))
        temporal_rows.append(row)
    temp_df = pd.DataFrame(temporal_rows)
    temp_df.to_csv(os.path.join(OUT, "temporal_forward_by_phase.csv"),
                   index=False, encoding="utf-8-sig")
    temp_mean = temp_df.drop(columns=["t", "n_common", "n_pos", "n_neg",
                                      "pos_with_N1", "pos_with_key"]).mean().to_dict()
    temp_sd = temp_df.drop(columns=["t", "n_common", "n_pos", "n_neg",
                                    "pos_with_N1", "pos_with_key"]).std().to_dict()

    # paired tests: PA vs AA and PA vs CN (AUC per transition)
    tests = {}
    for other in ["aa", "cn", "jaccard", "ra"]:
        a = temp_df["pa_auc"].values
        b = temp_df[other + "_auc"].values
        if len(a) >= 5:
            stat, p = wilcoxon(a, b)
            tests[f"pa_vs_{other}"] = {"stat": float(stat), "p": float(p),
                                      "mean_diff": float(np.mean(a - b))}

    # ---------- 3. tie survival ----------
    surv_rows = []
    for t in range(1, 11):
        Gt = cav["phase"][f"phase{t}"]
        Gn = cav["phase"][f"phase{t+1}"]
        common = sorted(set(Gt.nodes) & set(Gn.nodes))
        H = Gt.subgraph(common)
        if H.number_of_edges() == 0:
            continue
        labels, feats = [], {k: [] for k in ["weight", "cn", "aa", "pa",
                                             "degree_max", "degree_min"]}
        for u, v, d in H.edges(data=True):
            labels.append(1 if Gn.has_edge(u, v) else 0)
            f = pair_features(H, u, v)
            feats["weight"].append(d.get("weight", 1.0))
            feats["cn"].append(f["cn"])
            feats["aa"].append(f["aa"])
            feats["pa"].append(f["pa"])
            feats["degree_max"].append(max(H.degree(u), H.degree(v)))
            feats["degree_min"].append(min(H.degree(u), H.degree(v)))
        if len(set(labels)) < 2:
            continue
        row = {"t": t, "n_edges": len(labels),
               "survival_rate": float(np.mean(labels))}
        for k, v in feats.items():
            row[k + "_auc"] = roc_auc_score(labels, v)
        surv_rows.append(row)
    surv_df = pd.DataFrame(surv_rows)
    surv_df.to_csv(os.path.join(OUT, "tie_survival_by_phase.csv"),
                   index=False, encoding="utf-8-sig")
    surv_mean = surv_df.drop(columns=["t", "n_edges", "survival_rate"]).mean().to_dict()

    # ---------- summary ----------
    summary = {
        "static_cv": {"mean": static_mean, "n_edges": m},
        "temporal_forward": {
            "mean": temp_mean, "sd": temp_sd,
            "n_transitions": len(temp_df),
            "mean_pos_with_N1": float(temp_df.pos_with_N1.mean()),
            "mean_pos_with_key": float(temp_df.pos_with_key.mean()),
            "paired_tests": tests,
        },
        "tie_survival": {
            "mean": surv_mean,
            "mean_survival_rate": float(surv_df.survival_rate.mean()),
        },
        "note": ("Static CV predicts randomly held-out edges of the aggregate network; "
                 "temporal forward prediction is the honest analogue of forecasting new ties."),
    }
    C.save_json(summary, os.path.join(OUT, "summary.json"))

    # ---------- figures ----------
    # temporal AUC by phase
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for k, lab, color in [("pa", "PA（度乘积）", "#C44E52"),
                          ("aa", "AA", "#4C78A8"),
                          ("ra", "RA", "#54A24B"),
                          ("cn", "CN", "#F58518"),
                          ("jaccard", "Jaccard", "#B279A2")]:
        ax.plot(temp_df.t, temp_df[k + "_auc"], marker="o", ms=4, lw=1.5,
                label=lab, color=color)
    ax.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("预测阶段 t → t+1")
    ax.set_ylabel("AUC")
    ax.set_title("时序链路预测：PA 略优，但各阶段波动很大")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "temporal_auc_by_phase.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # temporal mean AUC/AP bars
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["CN", "Jaccard", "AA", "RA", "PA", "WCN", "随机"]
    keys = ["cn", "jaccard", "aa", "ra", "pa", "wcn", "random"]
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [temp_mean[k + "_auc"] for k in keys], width=0.4,
           label="AUC", color="#4C78A8")
    ax.bar(x + 0.2, [temp_mean[k + "_ap"] for k in keys], width=0.4,
           label="AP", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("均值")
    ax.set_title("时序新边预测：AUC/AP 均值（9 个阶段转换）")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "temporal_predictor_comparison.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # static vs temporal
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [static_mean[k + "_auc"] for k in keys], width=0.4,
           label="静态 10 折 CV", color="#9E9E9E")
    ax.bar(x + 0.2, [temp_mean[k + "_auc"] for k in keys], width=0.4,
           label="时序前向预测", color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("AUC")
    ax.set_title("静态缺边补全 vs 时序新边预测：同一组指标的 AUC 对比")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "static_vs_temporal.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # N1 / key actor involvement in new edges
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(temp_df.t, temp_df.pos_with_N1, color="#C44E52", alpha=0.8,
           label="涉及 N1 的新边比例")
    ax.plot(temp_df.t, temp_df.pos_with_key, color="#4C78A8", marker="o",
            lw=1.5, label="涉及任一关键人物的新边比例")
    ax.set_xlabel("阶段转换 t → t+1")
    ax.set_ylabel("比例")
    ax.set_ylim(0, 1)
    ax.set_title("新边中有多少涉及关键人物？N1 并非占绝对多数")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "new_edge_involvement.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    # tie survival
    fig, ax = plt.subplots(figsize=(8, 5))
    keys2 = ["weight", "cn", "aa", "pa", "degree_max", "degree_min"]
    labs2 = ["边权", "CN", "AA", "PA", "最大度", "最小度"]
    vals = [surv_mean[k + "_auc"] for k in keys2]
    colors = ["#C44E52" if v > 0.6 else "#4C78A8" for v in vals]
    ax.bar(range(len(keys2)), vals, color=colors)
    ax.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax.set_xticks(range(len(keys2)))
    ax.set_xticklabels(labs2)
    ax.set_ylim(0, 1)
    ax.set_ylabel("AUC（预测边是否存活到下一阶段）")
    ax.set_title("边存活预测：边权与最大度有一定预测力，CN/AA 反而低于随机")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "tie_survival.png"), dpi=220,
                bbox_inches="tight")
    plt.close(fig)

    print("Task 5 done.")
    print("Static CV mean AUC:", {k: round(v, 3) for k, v in static_mean.items() if k.endswith("_auc")})
    print("Temporal mean AUC:", {k: round(v, 3) for k, v in temp_mean.items() if k.endswith("_auc")})
    print("Temporal mean AP:", {k: round(v, 3) for k, v in temp_mean.items() if k.endswith("_ap")})
    print("N1 share of new edges:", round(temp_df.pos_with_N1.mean(), 3),
          "any key actor:", round(temp_df.pos_with_key.mean(), 3))
    print("Tie survival AUC:", {k: round(v, 3) for k, v in surv_mean.items()})
    print("PA vs others:", tests)


if __name__ == "__main__":
    main()
