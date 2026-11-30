"""Step 3: measure shock damage and test whether the network became robust.

Two complementary measurements
------------------------------
1. Realized event absorption.  For a named event and source exporters S, the
   observed loss from S is covered by the actual export growth of all other
   exporters, routed along pre-shock edges (max flow).  Absorption rate is
   conditional on the loss and therefore comparable across events.
2. Standardized structural stress.  For each year, remove a fixed set of
   exporters (Russi+Ukraine, largest, top 3, or exporters reaching 20% of
   exports) and route replacement supply along existing edges.  Damage is the
   unmet share of the removed supply.  Trends tell whether the same kind of
   shock hurts less over time.

Outputs are written to results/tables/.
"""

from __future__ import annotations

import json

import networkx as nx
import numpy as np
import pandas as pd

from common import (
    ROOT,
    YEARS,
    actual_absorption,
    edge_turnover,
    importer_metrics,
    load_edges,
    matrix_for,
    network_metrics,
    ols_trend,
    shock_set,
    stress_test,
)

OUT = ROOT / "results" / "tables"
RUSSIA, UKRAINE, USA, AUSTRALIA, ARGENTINA, FRANCE, INDIA = 185, 230, 231, 10, 9, 68, 100

EVENTS = [
    (2010, 2011, [RUSSIA], "俄罗斯小麦出口禁令（2010-08 至 2011-06）", False),
    (2011, 2012, [USA], "美国干旱（2012）", True),
    (2012, 2013, [ARGENTINA, AUSTRALIA], "南半球干旱（2013）", True),
    (2013, 2014, [UKRAINE], "克里米亚危机与乌克兰出口下降（2014）", False),
    (2017, 2018, [AUSTRALIA, USA], "澳大利亚与美国干旱（2018）", True),
    (2018, 2019, [RUSSIA], "俄罗斯出口从 2018 年高位回落（2019）", True),
    (2020, 2021, [RUSSIA], "俄罗斯出口配额与出口税（2020-2021）", True),
    (2021, 2022, [RUSSIA, UKRAINE], "俄乌战争与黑海封锁（2022）", True),
    (2022, 2023, [RUSSIA, UKRAINE], "黑海粮食协议中止与乌克兰走廊（2023）", True),
    (2023, 2024, [AUSTRALIA, RUSSIA], "澳俄减产与 2024 数据口径变化（不可比）", False),
]


def structure_row(edges: pd.DataFrame, year: int, threshold: float) -> dict:
    m = matrix_for(edges, year)
    kept = m.where(m >= threshold, 0.0) if threshold > 0 else m
    totals = kept.sum(axis=0)
    imp = importer_metrics(kept)
    total = float(kept.to_numpy().sum())
    exporters = kept.sum(axis=1)
    ex_share = exporters / total if total else exporters * np.nan
    ru = kept.loc[[c for c in (RUSSIA, UKRAINE) if c in kept.index]].sum().sum()
    n_nodes = len(set(kept.index[kept.sum(axis=1) > 0]) | set(kept.columns[totals > 0]))
    n_edges = int(kept.gt(0).to_numpy().sum())
    pairs = kept.where(kept > 0).stack().index.tolist()
    g = nx.DiGraph()
    g.add_edges_from((int(e), int(i)) for e, i in pairs)
    weak = g.to_undirected()
    return {
        "year": year,
        "threshold_tonnes": threshold,
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "density": n_edges / (n_nodes * (n_nodes - 1)) if n_nodes > 1 else np.nan,
        "total_tonnes": total,
        "weighted_supplier_count": float(
            np.average(imp["supplier_count"], weights=imp["import_tonnes"])
        ),
        "weighted_hhi": float(np.average(imp["hhi"], weights=imp["import_tonnes"])),
        "median_supplier_count": float(imp["supplier_count"].median()),
        "share_importers_ge5_suppliers": float(
            np.average((imp["supplier_count"] >= 5).astype(float), weights=imp["import_tonnes"])
        ),
        "reciprocity": float(nx.reciprocity(g)) if n_edges else np.nan,
        "avg_clustering": float(nx.average_clustering(weak)) if n_nodes else np.nan,
        "exporter_hhi": float((ex_share**2).sum()),
        "effective_exporters": float(1.0 / (ex_share**2).sum()) if total else np.nan,
        "ru_ua_share": float(ru / total) if total else np.nan,
    }


def event_damage_row(edges: pd.DataFrame, y0: int, y1: int, shocked: list[int], label: str, comparable: bool) -> tuple[dict, pd.DataFrame]:
    m0, m1 = matrix_for(edges, y0), matrix_for(edges, y1)
    idx = m0.index.union(m1.index)
    col = m0.columns.union(m1.columns)
    m0 = m0.reindex(index=idx, columns=col, fill_value=0.0)
    m1 = m1.reindex(index=idx, columns=col, fill_value=0.0)
    shocked = [c for c in shocked if c in m0.index]
    agg, per = actual_absorption(m0, m1, shocked)
    total0, total1 = float(m0.to_numpy().sum()), float(m1.to_numpy().sum())
    loss_i = (m0.loc[shocked].sum(axis=0) - m1.loc[shocked].sum(axis=0)).clip(lower=0.0)
    expose_i = m0.loc[shocked].sum(axis=0) / m0.sum(axis=0).replace(0, np.nan)
    total_loss_i = (m0.sum(axis=0) - m1.sum(axis=0)).clip(lower=0.0)
    turn = edge_turnover(edges, y0, y1)
    names = edges.drop_duplicates("exporter_code").set_index("exporter_code")["exporter"]
    row = {
        "year_from": y0,
        "year_to": y1,
        "event": label,
        "comparable_trend": comparable,
        "source_exporters": "; ".join(names.get(c, str(c)) for c in shocked),
        "exposure_pre": float(m0.loc[shocked].sum().sum() / total0) if total0 else np.nan,
        "gross_loss_tonnes": agg["total_lost_tonnes"],
        "other_growth_tonnes": agg["total_growth_tonnes"],
        "absorbed_tonnes": agg["absorbed_tonnes"],
        "residual_tonnes": agg["residual_tonnes"],
        "absorption_rate": agg["absorption_rate"],
        "residual_share_of_pre_imports": agg["residual_share_of_imports"],
        "total_import_change": total1 / total0 - 1 if total0 else np.nan,
        "share_importers_total_loss_10pct": float(
            (total_loss_i / m0.sum(axis=0).replace(0, np.nan) > 0.10).mean()
        ),
        "share_importers_source_loss_10pct": float(
            (loss_i / m0.sum(axis=0).replace(0, np.nan) > 0.10).mean()
        ),
        "affected_importers": agg["affected_importers"],
        "new_edges": turn["new_edges"],
        "dropped_edges": turn["dropped_edges"],
        "edge_jaccard": turn["edge_jaccard"],
        "new_edge_volume_share": turn["new_edge_volume_share"],
        "dropped_edge_volume_share": turn["dropped_edge_volume_share"],
    }
    per = per.copy()
    per["year_from"] = y0
    per["year_to"] = y1
    per["event"] = label
    per["exposure_pre"] = expose_i.reindex(per["importer_code"]).to_numpy()
    per["importer"] = per["importer_code"].map(
        edges.drop_duplicates("importer_code").set_index("importer_code")["importer"]
    )
    return row, per


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    edges = load_edges()

    # 1. Annual structure, full and thresholded.
    structure = pd.DataFrame(
        [structure_row(edges, y, th) for y in YEARS for th in (0, 1_000, 10_000)]
    )
    structure.to_csv(OUT / "annual_structure.csv", index=False, encoding="utf-8-sig")

    # 2. Standardized stress series and trends.
    stress_rows = []
    for y in range(2011, 2024):
        m = matrix_for(edges, y)
        for threshold in (0, 1_000, 10_000):
            mt = m.where(m >= threshold, 0.0) if threshold > 0 else m
            for definition in ("ru_ua", "largest", "top3", "top20pct"):
                shocked = shock_set(mt, definition)
                for surge in (1.05, 1.10, 1.20):
                    agg, _ = stress_test(mt, shocked, surge=surge)
                    stress_rows.append(
                        {
                            "year": y,
                            "threshold_tonnes": threshold,
                            "stress": definition,
                            "surge": surge,
                            **agg,
                        }
                    )
    stress = pd.DataFrame(stress_rows)
    stress.to_csv(OUT / "stress_series.csv", index=False, encoding="utf-8-sig")

    trend_rows = []
    for (threshold, definition, surge), group in stress.groupby(
        ["threshold_tonnes", "stress", "surge"]
    ):
        for window, sub in (("2011_2023", group), ("2014_2023", group.loc[group["year"] >= 2014])):
            for metric in ("exposure_share", "rigid_flow_damage_rate", "own_damage_rate_tonnes"):
                stats = ols_trend(sub["year"].to_numpy(), sub[metric].to_numpy())
                trend_rows.append(
                    {
                        "threshold_tonnes": threshold,
                        "stress": definition,
                        "surge": surge,
                        "window": window,
                        "metric": metric,
                        **stats,
                    }
                )
    trends = pd.DataFrame(trend_rows)
    trends.to_csv(OUT / "stress_trends.csv", index=False, encoding="utf-8-sig")

    # 3. Realized event absorption and damage.
    event_rows, imp_rows = [], []
    for y0, y1, shocked, label, comparable in EVENTS:
        row, per = event_damage_row(edges, y0, y1, shocked, label, comparable)
        event_rows.append(row)
        imp_rows.append(per)
    events = pd.DataFrame(event_rows)
    events.to_csv(OUT / "event_damage.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    pd.concat(imp_rows, ignore_index=True).to_csv(
        OUT / "event_importer_absorption.csv", index=False, encoding="utf-8-sig"
    )

    # 4. Headline summary for the README.
    base = stress.loc[
        stress["threshold_tonnes"].eq(0)
        & stress["surge"].eq(1.10)
        & stress["stress"].isin(["ru_ua", "top20pct", "largest"])
    ]

    def struct_value(threshold: float, year: int, column: str) -> float:
        return float(
            structure.loc[
                structure["threshold_tonnes"].eq(threshold) & structure["year"].eq(year), column
            ].iloc[0]
        )

    def stress_value(definition: str, year: int) -> float:
        return float(
            base.loc[base["stress"].eq(definition) & base["year"].eq(year), "rigid_flow_damage_rate"].iloc[0]
        )

    summary = {
        "caliber": "importer-reported wheat, positive flows, self-loops removed",
        "years": [min(YEARS), max(YEARS)],
        "ru_ua_share": {
            str(y): struct_value(0, y, "ru_ua_share") for y in (2011, 2014, 2018, 2021, 2023)
        },
        "weighted_hhi": {
            str(y): struct_value(0, y, "weighted_hhi") for y in (2011, 2014, 2018, 2021, 2023)
        },
        "weighted_supplier_count_ge1000t": {
            str(y): struct_value(1000, y, "weighted_supplier_count")
            for y in (2011, 2014, 2018, 2021, 2023)
        },
        "stress_damage": {
            f"{definition}_{y}": stress_value(definition, y)
            for definition in ("ru_ua", "top20pct", "largest")
            for y in (2011, 2014, 2018, 2021, 2023)
        },
        "event_absorption": {
            f"{row.year_from}_{row.year_to}": {
                "event": row.event,
                "gross_loss_mt": row.gross_loss_tonnes / 1e6,
                "absorption_rate": row.absorption_rate,
                "comparable": bool(row.comparable_trend),
            }
            for row in events.itertuples()
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("== annual structure (full edges) ==")
    print(
        structure.query("threshold_tonnes == 0")[
            ["year", "n_nodes", "n_edges", "density", "weighted_hhi",
             "weighted_supplier_count", "ru_ua_share"]
        ].to_string(index=False)
    )
    print("\n== stress damage, full edges, surge 1.10 ==")
    print(
        base.pivot(index="year", columns="stress", values="rigid_flow_damage_rate")
        .round(3)
        .to_string()
    )
    print("\n== realized events ==")
    print(
        events[
            ["year_from", "year_to", "event", "gross_loss_tonnes", "absorption_rate",
             "residual_share_of_pre_imports", "total_import_change", "comparable_trend"]
        ].to_string(index=False, formatters={"gross_loss_tonnes": "{:,.0f}".format,
                                             "absorption_rate": "{:.3f}".format,
                                             "residual_share_of_pre_imports": "{:.3f}".format,
                                             "total_import_change": "{:+.2%}".format})
    )
    print("\n== key trends, full edges, surge 1.10, 2011-2023 ==")
    print(
        trends.query("threshold_tonnes == 0 and surge == 1.10 and window == '2011_2023'")
        [["stress", "metric", "slope", "p_value", "r2"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
