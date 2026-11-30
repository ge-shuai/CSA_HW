"""Step 2a: descriptive scan for shock years.

This script does not impose an event calendar.  It prints year-over-year
changes in volumes, edge turnover, importer losses, and exporter declines so
that candidate shock years can be compared with known events.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import ROOT, YEARS, edge_turnover, load_edges, matrix_for

OUT = ROOT / "data" / "processed"


def main() -> None:
    edges = load_edges()
    rows = []
    for y0, y1 in zip(YEARS[:-1], YEARS[1:]):
        m0, m1 = matrix_for(edges, y0), matrix_for(edges, y1)
        idx = m0.index.union(m1.index)
        col = m0.columns.union(m1.columns)
        m0, m1 = m0.reindex(index=idx, columns=col, fill_value=0), m1.reindex(
            index=idx, columns=col, fill_value=0
        )
        i0, i1 = m0.sum(axis=0), m1.sum(axis=0)
        e0, e1 = m0.sum(axis=1), m1.sum(axis=1)
        both = (i0 > 0) & (i1 > 0)
        loss = (i0.loc[both] - i1.loc[both]).clip(lower=0)
        total0 = float(m0.to_numpy().sum())
        total1 = float(m1.to_numpy().sum())
        exp_loss = (e0 - e1).clip(lower=0)
        exp_gain = (e1 - e0).clip(lower=0)
        turn = edge_turnover(edges, y0, y1)
        rows.append(
            {
                "year_from": y0,
                "year_to": y1,
                "total_change": total1 / total0 - 1,
                "import_loss_share": float(loss.sum() / total0),
                "share_importers_loss_10pct": float(
                    (loss / i0.loc[both].replace(0, np.nan) > 0.10).mean()
                ),
                "share_importers_loss_25pct": float(
                    (loss / i0.loc[both].replace(0, np.nan) > 0.25).mean()
                ),
                "export_decline_share": float(exp_loss.sum() / total0),
                "export_growth_share": float(exp_gain.sum() / total1),
                "new_edges": turn["new_edges"],
                "dropped_edges": turn["dropped_edges"],
                "edge_jaccard": turn["edge_jaccard"],
                "dropped_edge_volume_share": turn["dropped_edge_volume_share"],
                "new_edge_volume_share": turn["new_edge_volume_share"],
            }
        )
    shocks = pd.DataFrame(rows)
    shocks.to_csv(OUT / "shock_candidates.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    print("== year-over-year network changes ==")
    print(
        shocks.to_string(
            index=False,
            formatters={
                "total_change": "{:+.2%}".format,
                "import_loss_share": "{:.2%}".format,
                "share_importers_loss_10pct": "{:.1%}".format,
                "share_importers_loss_25pct": "{:.1%}".format,
                "export_decline_share": "{:.2%}".format,
                "export_growth_share": "{:.2%}".format,
                "edge_jaccard": "{:.3f}".format,
                "dropped_edge_volume_share": "{:.2%}".format,
                "new_edge_volume_share": "{:.2%}".format,
            },
        )
    )

    # Top exporters by cumulative volume.
    all_m = edges.pivot_table(
        index=["year", "exporter_code"], values="trade_tonnes", aggfunc="sum"
    ).reset_index()
    names = edges.drop_duplicates("exporter_code").set_index("exporter_code")["exporter"]
    cum = all_m.groupby("exporter_code")["trade_tonnes"].sum().nlargest(18)
    print("\n== top 18 exporters by cumulative tonnes ==")
    for code, tonnes in cum.items():
        print(f"{int(code):>4} {names.get(code, '?'):<32} {tonnes/1e6:>8.1f} Mt")

    focus = [185, 230, 231, 33, 68, 10, 9, 100, 108]
    wide = all_m.pivot_table(index="year", columns="exporter_code", values="trade_tonnes", fill_value=0)
    wide = wide.reindex(columns=sorted(set(focus) | set(cum.head(12).index)), fill_value=0)
    print("\n== annual exports of selected exporters (Mt) ==")
    print((wide / 1e6).round(1).to_string())

    print("\n== largest exporter declines, year by year (Mt) ==")
    for y0, y1 in zip(YEARS[:-1], YEARS[1:]):
        e0 = wide.loc[y0]
        e1 = wide.loc[y1]
        delta = (e1 - e0).sort_values()
        top = delta.head(6)
        line = ", ".join(
            f"{names.get(int(c), c)} {v/1e6:+.1f}" for c, v in top.items()
        )
        print(f"{y0}->{y1}: {line}")


if __name__ == "__main__":
    main()
