"""Shared data loading, network construction, and stress-test utilities.

Pre-experiment question
-----------------------
Did the global wheat trade network become more robust to supply shocks
between 2010 and 2024, and if so, why?

Conventions
-----------
* One directed weighted edge per (year, exporter, importer).
* Weight is tonnes of wheat (FAOSTAT item code 15, unit t).
* Main reporting caliber is *importer reported* (the project's primary
  caliber).  Exporter reports are used only in the `importer_priority`
  sensitivity, which fills gaps but systematically raises pre-2022 Russia-
  Ukraine exposure.  This matters because Russia's exporter-side records
  vanish in 2022-2024.
* Positive flows only; self-loops removed.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parent
SOURCE = REPO / "wheat_trade_project" / "data" / "source" / "faostat_trade_sample.parquet"

YEARS = list(range(2010, 2025))
WHEAT_CODE = 15
RUSSIA = 185
UKRAINE = 230


def load_edges(
    item_code: int = WHEAT_CODE,
    years: list[int] | None = None,
    reporting: str = "importer_only",
) -> pd.DataFrame:
    """Load a deduplicated directed edge list from the raw FAOSTAT sample.

    reporting:
      * importer_priority  -- importer report if present, else exporter
      * exporter_priority  -- exporter report if present, else importer
      * importer_only
      * exporter_only
    """
    years = YEARS if years is None else years
    raw = pd.read_parquet(SOURCE)
    raw = raw.loc[
        raw["item_code"].eq(item_code)
        & raw["year"].isin(years)
        & raw["value"].gt(0)
        & raw["exporter_code"].ne(raw["importer_code"])
    ].copy()
    raw = raw.rename(columns={"value": "trade_tonnes"})

    edge_key = ["year", "exporter_code", "importer_code"]
    if reporting == "importer_only":
        raw = raw.loc[raw["reported_by"].eq("importer")]
    elif reporting == "exporter_only":
        raw = raw.loc[raw["reported_by"].eq("exporter")]
    elif reporting in {"importer_priority", "exporter_priority"}:
        priority = {"importer": 0, "exporter": 1}
        if reporting == "exporter_priority":
            priority = {"exporter": 0, "importer": 1}
        raw["_side"] = raw["reported_by"].map(priority)
        raw = raw.sort_values(edge_key + ["_side"], kind="stable").drop_duplicates(
            edge_key, keep="first"
        )
        raw = raw.drop(columns="_side")
    else:
        raise ValueError(f"unknown reporting caliber: {reporting}")

    if raw.duplicated(edge_key).any():
        raise ValueError("edge list is not unique after report-side selection")

    return raw[
        [
            "year",
            "exporter_code",
            "exporter",
            "importer_code",
            "importer",
            "trade_tonnes",
            "reported_by",
            "flag",
        ]
    ].sort_values(edge_key, kind="stable").reset_index(drop=True)


def matrix_for(edges: pd.DataFrame, year: int) -> pd.DataFrame:
    """Exporter x importer matrix of tonnes for one year."""
    return (
        edges.loc[edges["year"].eq(year)]
        .pivot_table(
            index="exporter_code",
            columns="importer_code",
            values="trade_tonnes",
            aggfunc="sum",
            fill_value=0.0,
        )
        .sort_index(axis=0)
        .sort_index(axis=1)
    )


def importer_metrics(matrix: pd.DataFrame) -> pd.DataFrame:
    """Per-importer totals, supplier counts, concentration."""
    totals = matrix.sum(axis=0)
    positive = matrix.gt(0)
    shares = matrix.div(totals.replace(0, np.nan), axis=1).fillna(0.0)
    hhi = shares.pow(2).sum(axis=0)
    top1 = shares.max(axis=0)
    top3 = shares.apply(lambda s: s.nlargest(3).sum(), axis=0)
    suppliers = positive.sum(axis=0)
    return pd.DataFrame(
        {
            "import_tonnes": totals,
            "supplier_count": suppliers,
            "hhi": hhi,
            "top1_share": top1,
            "top3_share": top3,
            "effective_suppliers": np.where(hhi > 0, 1.0 / hhi, np.nan),
        }
    )


def exporter_metrics(matrix: pd.DataFrame) -> pd.DataFrame:
    """Per-exporter totals, destination counts, concentration."""
    totals = matrix.sum(axis=1)
    positive = matrix.gt(0)
    return pd.DataFrame(
        {
            "export_tonnes": totals,
            "destination_count": positive.sum(axis=1),
            "mean_destination_tonnes": totals / positive.sum(axis=1).replace(0, np.nan),
        }
    )


def network_metrics(edges: pd.DataFrame, year: int) -> dict:
    """Annual topology and concentration indicators."""
    m = matrix_for(edges, year)
    n_exporters, n_importers = m.shape
    n_nodes = len(set(m.index) | set(m.columns))
    n_edges = int(m.gt(0).to_numpy().sum())
    total = float(m.to_numpy().sum())

    exporter_totals = m.sum(axis=1)
    importer_totals = m.sum(axis=0)
    exporter_shares = exporter_totals / total if total else exporter_totals * np.nan
    importer_shares = importer_totals / total if total else importer_totals * np.nan
    exporter_hhi = float((exporter_shares**2).sum())
    importer_hhi = float((importer_shares**2).sum())

    imp = importer_metrics(m)
    weighted_hhi = float(np.average(imp["hhi"], weights=imp["import_tonnes"]))
    weighted_suppliers = float(
        np.average(imp["supplier_count"], weights=imp["import_tonnes"])
    )

    g = nx.from_pandas_edgelist(
        edges.loc[edges["year"].eq(year)],
        source="exporter_code",
        target="importer_code",
        edge_attr="trade_tonnes",
        create_using=nx.DiGraph,
    )
    weak = g.to_undirected()
    giant_share = (
        max((len(c) for c in nx.connected_components(weak)), default=0) / n_nodes
        if n_nodes
        else np.nan
    )
    reciprocity = float(nx.reciprocity(g)) if g.number_of_edges() else np.nan
    clustering = float(nx.average_clustering(weak)) if weak.number_of_nodes() else np.nan

    return {
        "year": year,
        "total_tonnes": total,
        "n_nodes": n_nodes,
        "n_exporters": n_exporters,
        "n_importers": n_importers,
        "n_edges": n_edges,
        "density": n_edges / (n_nodes * (n_nodes - 1)) if n_nodes > 1 else np.nan,
        "giant_component_share": giant_share,
        "reciprocity": reciprocity,
        "avg_clustering": clustering,
        "exporter_hhi": exporter_hhi,
        "effective_exporters": 1.0 / exporter_hhi if exporter_hhi else np.nan,
        "importer_hhi_global": importer_hhi,
        "weighted_importer_hhi": weighted_hhi,
        "weighted_supplier_count": weighted_suppliers,
        "median_supplier_count": float(imp["supplier_count"].median()),
        "exporters_above_1pct": int((exporter_shares >= 0.01).sum()),
        "importers_above_1pct": int((importer_shares >= 0.01).sum()),
    }


def edge_turnover(edges: pd.DataFrame, y0: int, y1: int) -> dict:
    """Edge entry/exit and the trade volume carried by each category."""
    e0 = edges.loc[edges["year"].eq(y0)]
    e1 = edges.loc[edges["year"].eq(y1)]
    s0 = set(zip(e0["exporter_code"], e0["importer_code"]))
    s1 = set(zip(e1["exporter_code"], e1["importer_code"]))
    new = s1 - s0
    dropped = s0 - s1
    persistent = s0 & s1
    v0 = float(e0["trade_tonnes"].sum())
    v1 = float(e1["trade_tonnes"].sum())
    dropped_volume = float(
        e0.loc[
            e0.set_index(["exporter_code", "importer_code"]).index.isin(dropped),
            "trade_tonnes",
        ].sum()
    )
    new_volume = float(
        e1.loc[
            e1.set_index(["exporter_code", "importer_code"]).index.isin(new),
            "trade_tonnes",
        ].sum()
    )
    return {
        "year_from": y0,
        "year_to": y1,
        "edges_from": len(s0),
        "edges_to": len(s1),
        "new_edges": len(new),
        "dropped_edges": len(dropped),
        "persistent_edges": len(persistent),
        "edge_jaccard": len(persistent) / len(s0 | s1) if s0 | s1 else np.nan,
        "new_edge_volume_share": new_volume / v1 if v1 else np.nan,
        "dropped_edge_volume_share": dropped_volume / v0 if v0 else np.nan,
        "total_change": v1 / v0 - 1 if v0 else np.nan,
    }


def shock_set(matrix: pd.DataFrame, definition: str) -> list[int]:
    """Exporters removed in a stress test."""
    totals = matrix.sum(axis=1).sort_values(ascending=False, kind="stable")
    if definition == "ru_ua":
        chosen = [c for c in (RUSSIA, UKRAINE) if c in totals.index]
        return chosen
    if definition == "largest":
        return [int(totals.index[0])] if len(totals) else []
    if definition.startswith("top") and definition.endswith("pct"):
        target = float(definition[3:-3]) / 100.0
        cum = totals.cumsum() / totals.sum()
        n = int((cum < target).sum()) + 1
        return [int(c) for c in totals.index[: min(n, len(totals))]]
    if definition.startswith("top") and definition[3:].isdigit():
        n = int(definition[3:])
        return [int(c) for c in totals.index[: min(n, len(totals))]]
    raise ValueError(f"unknown shock definition: {definition}")


def max_rigid_reallocation(
    matrix: pd.DataFrame, shocked: list[int], surge: float = 1.20
) -> float:
    """Max tonnes of lost supply re-routed along *existing* edges.

    Alternative exporters may raise exports by (surge - 1) times their
    pre-shock volume.  Importers cannot form new relationships.
    """
    shocked = set(shocked)
    others = [e for e in matrix.index if e not in shocked]
    if not others:
        return 0.0
    lost = matrix.loc[list(shocked)].sum(axis=0)
    lost = lost[lost > 0]
    if lost.empty:
        return 0.0
    extra = (surge - 1.0) * matrix.loc[others].sum(axis=1)
    extra = extra[extra > 0]
    if extra.empty:
        return 0.0

    big = int(np.ceil(lost.sum() + extra.sum())) + 1
    g = nx.DiGraph()
    for e, cap in extra.items():
        g.add_edge("source", ("e", int(e)), capacity=int(np.floor(cap)))
    for e in extra.index:
        row = matrix.loc[e]
        for i in lost.index:
            if row.get(i, 0.0) > 0:
                g.add_edge(("e", int(e)), ("i", int(i)), capacity=big)
    for i, cap in lost.items():
        g.add_edge(("i", int(i)), "sink", capacity=int(np.floor(cap)))
    value, _ = nx.maximum_flow(g, "source", "sink")
    return float(value)


def actual_absorption(
    prev: pd.DataFrame, curr: pd.DataFrame, shocked: list[int]
) -> tuple[dict, pd.DataFrame]:
    """Absorption of a realized source-specific loss by actual export growth.

    loss_i   = max(0, imports from `shocked` in prev - curr)
    growth_e = max(0, exports in curr - prev), e not in shocked
    Growth is routed along *pre-shock* edges only (the rigid variant used by
    the existing absorption analysis).  Max flow gives the absorbed tonnes.
    """
    idx = prev.index.union(curr.index)
    col = prev.columns.union(curr.columns)
    prev = prev.reindex(index=idx, columns=col, fill_value=0.0)
    curr = curr.reindex(index=idx, columns=col, fill_value=0.0)
    shocked = [c for c in shocked if c in prev.index]
    loss = (prev.loc[shocked].sum(axis=0) - curr.loc[shocked].sum(axis=0)).clip(lower=0.0)
    loss = loss[loss > 0]
    growth = (curr.sum(axis=1) - prev.sum(axis=1)).clip(lower=0.0)
    growth.loc[shocked] = 0.0
    growth = growth[growth > 0]
    total_imports = float(prev.to_numpy().sum())
    if loss.empty or growth.empty:
        absorbed = 0.0
    else:
        big = int(loss.sum() + growth.sum()) + 1
        g = nx.DiGraph()
        for e, cap in growth.items():
            g.add_edge("source", ("e", int(e)), capacity=int(np.floor(cap)))
        for e in growth.index:
            row = prev.loc[e]
            for i in loss.index:
                if row.get(i, 0.0) > 0:
                    g.add_edge(("e", int(e)), ("i", int(i)), capacity=big)
        for i, cap in loss.items():
            g.add_edge(("i", int(i)), "sink", capacity=int(np.floor(cap)))
        absorbed, _ = nx.maximum_flow(g, "source", "sink")
        absorbed = float(absorbed)

    # Per-importer absorption is a proportional allocation of the aggregate
    # absorbed volume to importers by their loss, for descriptive ranking only.
    proportional = loss / loss.sum() * absorbed if loss.sum() else loss * 0.0
    per_importer = pd.DataFrame(
        {
            "importer_code": loss.index,
            "loss_tonnes": loss.to_numpy(),
            "absorbed_tonnes": proportional.to_numpy(),
            "residual_tonnes": (loss - proportional).to_numpy(),
            "import_tonnes_prev": prev.sum(axis=0).reindex(loss.index).to_numpy(),
        }
    )
    per_importer["loss_rate"] = per_importer["loss_tonnes"] / per_importer["import_tonnes_prev"]
    aggregate = {
        "total_lost_tonnes": float(loss.sum()),
        "total_growth_tonnes": float(growth.sum()),
        "absorbed_tonnes": absorbed,
        "residual_tonnes": float(loss.sum() - absorbed),
        "absorption_rate": absorbed / float(loss.sum()) if loss.sum() else np.nan,
        "residual_rate": 1.0 - absorbed / float(loss.sum()) if loss.sum() else np.nan,
        "loss_share_of_imports": float(loss.sum()) / total_imports if total_imports else np.nan,
        "residual_share_of_imports": (float(loss.sum()) - absorbed) / total_imports
        if total_imports
        else np.nan,
        "affected_importers": int((loss > 0).sum()),
    }
    return aggregate, per_importer


def stress_test(
    matrix: pd.DataFrame, shocked: list[int], surge: float = 1.20
) -> tuple[dict, pd.DataFrame]:
    """Structural damage from removing `shocked` exporters.

    Returns aggregate damage and a per-importer table.  Two absorption notions:
      * own_alt: an importer's existing alternative suppliers raise exports by
        (surge - 1) independently; no competition between importers.
      * flow: a max-flow that respects shared exporter capacity but only uses
        existing edges (competition included).
    Flexible rewiring is analytic: total lost vs total extra capacity.
    """
    shocked = [c for c in shocked if c in matrix.index]
    lost = matrix.loc[shocked].sum(axis=0) if shocked else matrix.sum(axis=0) * 0.0
    lost = lost.clip(lower=0.0)
    others = [e for e in matrix.index if e not in set(shocked)]
    alt = matrix.loc[others].sum(axis=0) if others else lost * 0.0
    total_imports = float(matrix.to_numpy().sum())
    total_lost = float(lost.sum())
    extra_total = float((surge - 1.0) * (matrix.loc[others].sum().sum() if others else 0.0))

    own_absorbed = np.minimum(lost.to_numpy(), (surge - 1.0) * alt.to_numpy())
    own_damage = np.divide(
        lost.to_numpy() - own_absorbed,
        lost.to_numpy(),
        out=np.zeros_like(lost.to_numpy()),
        where=lost.to_numpy() > 0,
    )
    flow_absorbed = max_rigid_reallocation(matrix, shocked, surge=surge) if shocked else 0.0
    flexible_absorbed = min(total_lost, extra_total)

    per_importer = pd.DataFrame(
        {
            "importer_code": lost.index,
            "lost_tonnes": lost.to_numpy(),
            "alternative_import_tonnes": alt.to_numpy(),
            "own_absorbed_tonnes": own_absorbed,
            "own_damage_rate": own_damage,
            "import_tonnes": matrix.sum(axis=0).reindex(lost.index).to_numpy(),
        }
    )
    aggregate = {
        "total_import_tonnes": total_imports,
        "total_lost_tonnes": total_lost,
        "exposure_share": total_lost / total_imports if total_imports else np.nan,
        "shocked_exporters": len(shocked),
        "surge_factor": surge,
        "rigid_flow_absorbed_tonnes": flow_absorbed,
        "rigid_flow_damage_rate": 1.0 - flow_absorbed / total_lost if total_lost else np.nan,
        "flexible_absorbed_tonnes": flexible_absorbed,
        "flexible_damage_rate": 1.0 - flexible_absorbed / total_lost if total_lost else np.nan,
        "own_absorbed_tonnes": float(own_absorbed.sum()),
        "own_damage_rate_tonnes": 1.0 - float(own_absorbed.sum()) / total_lost
        if total_lost
        else np.nan,
        "own_damage_rate_importer_weighted": float(
            np.average(own_damage, weights=lost.to_numpy() / total_lost)
        )
        if total_lost
        else np.nan,
        "affected_importers": int((lost > 0).sum()),
        "importers_own_damage_above_10pct": int((own_damage > 0.10).sum()),
    }
    return aggregate, per_importer


def ols_trend(x: np.ndarray, y: np.ndarray) -> dict:
    """OLS slope, R2, and two-sided p-value for a simple time trend."""
    from scipy import stats

    mask = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[mask], np.asarray(y)[mask]
    if len(x) < 3:
        return {"n": len(x), "slope": np.nan, "r2": np.nan, "p_value": np.nan}
    res = stats.linregress(x, y)
    return {
        "n": int(len(x)),
        "slope": float(res.slope),
        "intercept": float(res.intercept),
        "r2": float(res.rvalue**2),
        "p_value": float(res.pvalue),
        "spearman_rho": float(stats.spearmanr(x, y).statistic),
        "spearman_p": float(stats.spearmanr(x, y).pvalue),
    }
