"""Realized network absorption of the Russia-Ukraine wheat shock.

For a transition t-1 -> t:
  * loss_i = max(0, RU-UA imports of i in t-1 minus t)
  * growth_e = max(0, exports of e in t minus t-1), e not in RU-UA
  * allocate growth_e along the *pre-shock* network edges to cover loss_i
  * residual_i = loss_i - absorbed_i

The LP is a transportation problem:
  min sum_i u_i + tau * sum_{new edges} y_ei
  s.t. sum_i y_ei <= growth_e
       sum_e y_ei + u_i = loss_i
       y >= 0

New edges are off in the main specification (pre-shock network only);
the historical-union variant is a sensitivity.  The dual of the growth
constraint is a "shock-absorption centrality": how many extra tonnes of
loss one extra tonne of that exporter's growth can absorb.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

PROJECT = Path(__file__).resolve().parent.parent
EDGES = PROJECT / "data" / "processed" / "trade_edges_importer.csv"
OUT = PROJECT / "results" / "absorption"
RU_UA = (185, 230)
TRANSITIONS = ((2021, 2022), (2022, 2023))
N_REPS = 100
NOISE = 0.002
TAU = 0.10


def matrix_for(df: pd.DataFrame, year: int) -> pd.DataFrame:
    return (
        df.loc[df["year"].eq(year)]
        .pivot_table(index="exporter_code", columns="importer_code",
                     values="trade_tonnes", aggfunc="sum", fill_value=0.0)
        .sort_index(axis=0).sort_index(axis=1)
    )


def align(a: pd.DataFrame, b: pd.DataFrame):
    idx = a.index.union(b.index)
    cols = a.columns.union(b.columns)
    return a.reindex(index=idx, columns=cols, fill_value=0.0), b.reindex(
        index=idx, columns=cols, fill_value=0.0
    )


def solve_absorption(
    prev: pd.DataFrame,
    curr: pd.DataFrame,
    allow_new: bool = False,
    union_mask: np.ndarray | None = None,
    tau: float = TAU,
    noise: float = 0.0,
    seed: int | None = None,
):
    prev, curr = align(prev, curr)
    exporters = prev.index.to_numpy()
    importers = prev.columns.to_numpy()
    ru = [c for c in RU_UA if c in prev.index]
    loss = (prev.loc[ru].sum(axis=0) - curr.loc[ru].sum(axis=0)).clip(lower=0.0).to_numpy()
    growth = (curr.sum(axis=1) - prev.sum(axis=1)).clip(lower=0.0)
    growth.loc[ru] = 0.0
    growth = growth.to_numpy()

    existing = prev.to_numpy() > 0
    allowed = existing.copy()
    if allow_new and union_mask is not None:
        allowed = allowed | union_mask
    e_idx, i_idx = np.nonzero(allowed)
    is_new = ~existing[e_idx, i_idx]

    n_edges = len(e_idx)
    n_imp = len(importers)
    n_var = n_edges + n_imp

    c = np.zeros(n_var)
    c[:n_edges] = np.where(is_new, tau, 0.0)
    c[n_edges:] = 1.0
    if noise > 0:
        rng = np.random.default_rng(seed)
        c[:n_edges] += rng.uniform(0, noise, n_edges)
        c[n_edges:] += rng.uniform(0, noise, n_imp)

    a_ub = coo_matrix(
        (np.ones(n_edges), (e_idx, np.arange(n_edges))),
        shape=(len(exporters), n_var),
    ).tocsr()
    b_ub = growth

    eq_rows = np.concatenate([i_idx, np.arange(n_imp)])
    eq_cols = np.concatenate([np.arange(n_edges), n_edges + np.arange(n_imp)])
    a_eq = coo_matrix(
        (np.ones(n_edges + n_imp), (eq_rows, eq_cols)),
        shape=(n_imp, n_var),
    ).tocsr()
    b_eq = loss

    res = linprog(
        c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
        bounds=[(0, None)] * n_var, method="highs",
    )
    if not res.success:
        raise RuntimeError(res.message)

    y = res.x[:n_edges]
    u = res.x[n_edges:]
    absorbed = np.zeros(n_imp)
    np.add.at(absorbed, i_idx, y)
    shadow = np.maximum(-np.asarray(res.ineqlin.marginals), 0.0)

    imp = pd.DataFrame({
        "importer_code": importers,
        "loss_tonnes": loss,
        "absorbed_tonnes": absorbed,
        "residual_tonnes": u,
        "absorption_rate": np.divide(absorbed, loss, out=np.ones_like(absorbed), where=loss > 0),
        "residual_rate": np.divide(u, loss, out=np.zeros_like(u), where=loss > 0),
    })
    exp = pd.DataFrame({
        "exporter_code": exporters,
        "growth_tonnes": growth,
        "shadow_price": shadow,
    })
    edges = pd.DataFrame({
        "exporter_code": exporters[e_idx],
        "importer_code": importers[i_idx],
        "flow_tonnes": y,
        "is_new_edge": is_new,
    })
    return imp, exp, edges, float(loss.sum()), float(growth.sum())


def aggregate_transition(df, prev_year, curr_year, allow_new=False, n_reps=N_REPS):
    prev, curr = matrix_for(df, prev_year), matrix_for(df, curr_year)
    pairs = set(zip(df["exporter_code"], df["importer_code"]))
    prev, curr = align(prev, curr)
    um = np.array(
        [[(e, i) in pairs for i in curr.columns] for e in curr.index], dtype=bool
    )
    imp_reps, exp_reps, edge_reps = [], [], []
    totals = []
    for r in range(n_reps):
        imp, exp, edges, loss_total, growth_total = solve_absorption(
            prev, curr, allow_new=allow_new, union_mask=um,
            noise=NOISE if n_reps > 1 else 0.0, seed=20261130 + r,
        )
        imp_reps.append(imp); exp_reps.append(exp); edge_reps.append(edges)
        totals.append((loss_total, growth_total))
    imp_all = pd.concat(imp_reps, ignore_index=True)
    exp_all = pd.concat(exp_reps, ignore_index=True)
    imp = imp_all.groupby("importer_code", as_index=False).agg(
        loss_tonnes=("loss_tonnes", "mean"),
        absorbed_tonnes=("absorbed_tonnes", "mean"),
        residual_tonnes=("residual_tonnes", "mean"),
        absorption_rate=("absorption_rate", "mean"),
        absorption_sd=("absorption_rate", "std"),
        residual_rate=("residual_rate", "mean"),
    )
    exp = exp_all.groupby("exporter_code", as_index=False).agg(
        growth_tonnes=("growth_tonnes", "mean"),
        shadow_price=("shadow_price", "mean"),
        shadow_sd=("shadow_price", "std"),
    )
    edges = pd.concat(edge_reps, ignore_index=True).groupby(
        ["exporter_code", "importer_code"], as_index=False
    ).agg(flow_tonnes=("flow_tonnes", "mean"), is_new_edge=("is_new_edge", "first"))
    imp["prev_year"] = prev_year
    imp["curr_year"] = curr_year
    imp["allow_new"] = allow_new
    exp["prev_year"] = prev_year
    exp["curr_year"] = curr_year
    exp["allow_new"] = allow_new
    return imp, exp, edges, totals[0][0], totals[0][1]


def main():
    df = pd.read_csv(EDGES)
    imp_rows, exp_rows = [], []
    for prev_year, curr_year in TRANSITIONS:
        for allow_new in (False, True):
            imp, exp, edges, loss_total, growth_total = aggregate_transition(
                df, prev_year, curr_year, allow_new=allow_new, n_reps=N_REPS,
            )
            imp_rows.append(imp); exp_rows.append(exp)
            tag = f"{prev_year}_{curr_year}_{'rewire' if allow_new else 'rigid'}"
            imp.to_csv(OUT / f"absorption_{tag}.csv", index=False, encoding="utf-8-sig")
            exp.to_csv(OUT / f"shadow_{tag}.csv", index=False, encoding="utf-8-sig")
            edges.to_csv(OUT / f"edges_{tag}.csv", index=False, encoding="utf-8-sig")
    imp = pd.concat(imp_rows, ignore_index=True)
    exp = pd.concat(exp_rows, ignore_index=True)
    imp.to_csv(OUT / "absorption_all.csv", index=False, encoding="utf-8-sig")
    exp.to_csv(OUT / "shadow_all.csv", index=False, encoding="utf-8-sig")

    # Main: 2021->2022, pre-shock network only.
    base = imp.query("prev_year == 2021 and curr_year == 2022 and allow_new == False").copy()
    base["loss_share"] = base["loss_tonnes"] / base["loss_tonnes"].sum()
    base["rank_loss"] = base["loss_tonnes"].rank(ascending=False)
    base["rank_residual"] = base["residual_tonnes"].rank(ascending=False)
    base["top10_loss"] = base["rank_loss"] <= 10
    base["top10_residual"] = base["rank_residual"] <= 10
    base.to_csv(OUT / "absorption_2022_main.csv", index=False, encoding="utf-8-sig")

    shadow = exp.query("prev_year == 2021 and curr_year == 2022 and allow_new == False").copy()
    shadow["rank_shadow"] = shadow["shadow_price"].rank(ascending=False, method="min")
    shadow["rank_growth"] = shadow["growth_tonnes"].rank(ascending=False, method="min")
    shadow.to_csv(OUT / "shadow_2022_main.csv", index=False, encoding="utf-8-sig")

    summary = {
        "transitions": {
            f"{a}_{b}_{'rewire' if n else 'rigid'}": {
                "loss_tonnes": float(imp.query(
                    "prev_year == @a and curr_year == @b and allow_new == @n"
                )["loss_tonnes"].sum()),
            }
            for a, b in TRANSITIONS for n in (False, True)
        },
        "main_2022": {
            "loss_tonnes": float(base["loss_tonnes"].sum()),
            "absorbed_tonnes": float(base["absorbed_tonnes"].sum()),
            "residual_tonnes": float(base["residual_tonnes"].sum()),
            "absorption_rate_weighted": float(
                base["absorbed_tonnes"].sum() / base["loss_tonnes"].sum()
            ),
            "n_importers_with_loss": int((base["loss_tonnes"] > 0).sum()),
            "n_importers_fully_absorbed": int(
                ((base["loss_tonnes"] > 0) & (base["residual_tonnes"] < 1e-6)).sum()
            ),
            "top10_loss_residual_overlap": int(
                (base["top10_loss"] & base["top10_residual"]).sum()
            ),
        },
        "shadow_2022": {
            "n_exporters_with_growth": int((shadow["growth_tonnes"] > 0).sum()),
            "spearman_shadow_vs_growth": float(
                shadow["shadow_price"].corr(shadow["growth_tonnes"], method="spearman")
            ),
        },
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
