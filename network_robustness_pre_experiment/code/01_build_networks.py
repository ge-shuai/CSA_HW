"""Step 1: build yearly directed weighted wheat trade networks.

Outputs
-------
data/networks/wheat_edges_importer_2010_2024.csv
data/networks/wheat_edges_importer_priority_2010_2024.csv
data/processed/annual_network_metrics.csv
data/processed/importer_metrics.csv
data/processed/exporter_metrics.csv
data/processed/edge_turnover.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from common import (
    ROOT,
    YEARS,
    edge_turnover,
    exporter_metrics,
    importer_metrics,
    load_edges,
    matrix_for,
    network_metrics,
)

OUT_NET = ROOT / "data" / "networks"
OUT_PROC = ROOT / "data" / "processed"


def main() -> None:
    OUT_NET.mkdir(parents=True, exist_ok=True)
    OUT_PROC.mkdir(parents=True, exist_ok=True)

    edges = load_edges(reporting="importer_only")
    edges.to_csv(
        OUT_NET / "wheat_edges_importer_2010_2024.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.2f",
    )
    alt = load_edges(reporting="importer_priority")
    alt.to_csv(
        OUT_NET / "wheat_edges_importer_priority_2010_2024.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.2f",
    )

    annual = pd.DataFrame([network_metrics(edges, y) for y in YEARS])
    annual.to_csv(OUT_PROC / "annual_network_metrics.csv", index=False, encoding="utf-8-sig")

    imp_rows, exp_rows = [], []
    for y in YEARS:
        m = matrix_for(edges, y)
        imp = importer_metrics(m).reset_index()
        imp["year"] = y
        imp["importer"] = imp["importer_code"].map(
            edges.drop_duplicates("importer_code").set_index("importer_code")["importer"]
        )
        exp = exporter_metrics(m).reset_index()
        exp["year"] = y
        exp["exporter"] = exp["exporter_code"].map(
            edges.drop_duplicates("exporter_code").set_index("exporter_code")["exporter"]
        )
        imp_rows.append(imp)
        exp_rows.append(exp)
    pd.concat(imp_rows, ignore_index=True).to_csv(
        OUT_PROC / "importer_metrics.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(exp_rows, ignore_index=True).to_csv(
        OUT_PROC / "exporter_metrics.csv", index=False, encoding="utf-8-sig"
    )

    turnover = pd.DataFrame(
        [edge_turnover(edges, a, b) for a, b in zip(YEARS[:-1], YEARS[1:])]
    )
    turnover.to_csv(OUT_PROC / "edge_turnover.csv", index=False, encoding="utf-8-sig")

    print(f"edges: {len(edges):,} rows, {edges['year'].nunique()} years")
    print(f"annual metrics: {len(annual)} rows")
    print(annual[["year", "n_nodes", "n_edges", "total_tonnes", "weighted_importer_hhi",
                  "effective_exporters"]].to_string(index=False))


if __name__ == "__main__":
    main()
