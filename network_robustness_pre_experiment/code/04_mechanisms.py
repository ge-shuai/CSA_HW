"""Step 4: why did the network not become more robust?

Mechanism tables
----------------
1. Russia-Ukraine export destinations: did the pair become more concentrated
   on a few importers?
2. Importer response: did importers exposed to Russia-Ukraine diversify after
   shocks, relative to low-exposure importers?
3. Who bears the damage when Russia-Ukraine is removed?
4. How concentrated is the export growth that absorbs each event?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import ROOT, YEARS, importer_metrics, load_edges, matrix_for, stress_test

OUT = ROOT / "results" / "tables"
RUSSIA, UKRAINE = 185, 230
EVENTS = [
    (2010, 2011, [RUSSIA]),
    (2011, 2012, [231]),
    (2012, 2013, [9, 10]),
    (2013, 2014, [UKRAINE]),
    (2017, 2018, [10, 231]),
    (2018, 2019, [RUSSIA]),
    (2020, 2021, [RUSSIA]),
    (2021, 2022, [RUSSIA, UKRAINE]),
    (2022, 2023, [RUSSIA, UKRAINE]),
    (2023, 2024, [10, RUSSIA]),
]


def main() -> None:
    edges = load_edges()
    importer_names = edges.drop_duplicates("importer_code").set_index("importer_code")["importer"]
    exporter_names = edges.drop_duplicates("exporter_code").set_index("exporter_code")["exporter"]

    # 1. RU-UA destination structure.
    dest_rows = []
    for y in YEARS:
        m = matrix_for(edges, y)
        s = [c for c in (RUSSIA, UKRAINE) if c in m.index]
        ru = m.loc[s].sum(axis=0)
        ru = ru[ru > 0]
        if ru.empty:
            continue
        shares = ru / ru.sum()
        dest_rows.append(
            {
                "year": y,
                "total_tonnes": float(ru.sum()),
                "n_destinations": int(len(ru)),
                "destination_hhi": float((shares**2).sum()),
                "top1_share": float(shares.max()),
                "top5_share": float(shares.nlargest(5).sum()),
                "top10_share": float(shares.nlargest(10).sum()),
                "top1_importer": importer_names.get(int(shares.idxmax()), ""),
            }
        )
    dest = pd.DataFrame(dest_rows)
    dest.to_csv(OUT / "ru_ua_destinations.csv", index=False, encoding="utf-8-sig", float_format="%.6f")

    # 2. Importer response to shocks.
    panel_rows = []
    group_rows = []
    for y0, y1 in ((2011, 2013), (2017, 2019), (2021, 2023)):
        m0, m1 = matrix_for(edges, y0), matrix_for(edges, y1)
        common = m0.columns.intersection(m1.columns)
        m0, m1 = m0[common], m1[common]
        imp0, imp1 = importer_metrics(m0), importer_metrics(m1)
        tot0, tot1 = m0.sum(axis=0), m1.sum(axis=0)
        ru0 = m0.loc[[c for c in (RUSSIA, UKRAINE) if c in m0.index]].sum(axis=0)
        panel = pd.DataFrame(
            {
                "importer_code": common,
                "importer": [importer_names.get(int(c), "") for c in common],
                "imports_from": tot0.to_numpy(),
                "imports_to": tot1.to_numpy(),
                "ru_ua_share_from": (ru0 / tot0).to_numpy(),
                "hhi_from": imp0["hhi"].to_numpy(),
                "hhi_to": imp1["hhi"].to_numpy(),
                "suppliers_from": imp0["supplier_count"].to_numpy(),
                "suppliers_to": imp1["supplier_count"].to_numpy(),
            }
        )
        panel = panel.loc[(panel["imports_from"] > 1e5) & (panel["imports_to"] > 1e5)].copy()
        panel["hhi_change"] = panel["hhi_to"] - panel["hhi_from"]
        panel["supplier_change"] = panel["suppliers_to"] - panel["suppliers_from"]
        panel["import_growth"] = panel["imports_to"] / panel["imports_from"] - 1
        panel["group"] = np.select(
            [panel["ru_ua_share_from"].ge(0.05), panel["ru_ua_share_from"].lt(0.01)],
            ["exposed_ge5pct", "low_lt1pct"],
            default="middle_1to5pct",
        )
        panel["transition"] = f"{y0}_{y1}"
        panel_rows.append(panel)

        for group, sub in panel.groupby("group"):
            group_rows.append(
                {
                    "transition": f"{y0}_{y1}",
                    "group": group,
                    "n_importers": len(sub),
                    "mean_hhi_change": sub["hhi_change"].mean(),
                    "median_hhi_change": sub["hhi_change"].median(),
                    "mean_supplier_change": sub["supplier_change"].mean(),
                    "median_supplier_change": sub["supplier_change"].median(),
                    "mean_import_growth": sub["import_growth"].mean(),
                    "share_hhi_increased": (sub["hhi_change"] > 0).mean(),
                    "share_suppliers_decreased": (sub["supplier_change"] < 0).mean(),
                }
            )

    panel_all = pd.concat(panel_rows, ignore_index=True)
    panel_all.to_csv(OUT / "importer_response_panel.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    pd.DataFrame(group_rows).to_csv(
        OUT / "importer_response_groups.csv", index=False, encoding="utf-8-sig", float_format="%.6f"
    )

    # 3. Importer damage under a full RU-UA removal.
    damage_rows = []
    for y in (2011, 2014, 2016, 2018, 2021, 2022, 2023):
        m = matrix_for(edges, y)
        s = [c for c in (RUSSIA, UKRAINE) if c in m.index]
        agg, per = stress_test(m, s, surge=1.10)
        per = per.copy()
        per["year"] = y
        per["importer"] = per["importer_code"].map(importer_names)
        per["exposure_share"] = per["lost_tonnes"] / per["import_tonnes"].replace(0, np.nan)
        damage_rows.append(per)
    damage = pd.concat(damage_rows, ignore_index=True)
    damage.to_csv(OUT / "ru_ua_importer_damage.csv", index=False, encoding="utf-8-sig", float_format="%.6f")

    # 4. Concentration of the export growth that absorbed each event.
    growth_rows = []
    for y0, y1, shocked in EVENTS:
        m0, m1 = matrix_for(edges, y0), matrix_for(edges, y1)
        idx = m0.index.union(m1.index)
        m0 = m0.reindex(index=idx, fill_value=0.0)
        m1 = m1.reindex(index=idx, fill_value=0.0)
        growth = (m1.sum(axis=1) - m0.sum(axis=1)).clip(lower=0.0)
        growth.loc[[c for c in shocked if c in growth.index]] = 0.0
        growth = growth[growth > 0].sort_values(ascending=False)
        total = float(growth.sum())
        shares = growth / total if total else growth * np.nan
        growth_rows.append(
            {
                "year_from": y0,
                "year_to": y1,
                "growth_exporter_count": int(len(growth)),
                "growth_tonnes": total,
                "growth_hhi": float((shares**2).sum()) if total else np.nan,
                "growth_top1_share": float(shares.iloc[0]) if total else np.nan,
                "growth_top5_share": float(shares.head(5).sum()) if total else np.nan,
                "top1_exporter": exporter_names.get(int(growth.index[0]), "") if total else "",
                "top5_exporters": "; ".join(
                    exporter_names.get(int(c), str(c)) for c in growth.head(5).index
                )
                if total
                else "",
            }
        )
    pd.DataFrame(growth_rows).to_csv(
        OUT / "event_growth_concentration.csv", index=False, encoding="utf-8-sig", float_format="%.6f"
    )

    print("== RU-UA destination structure ==")
    print(
        dest[["year", "total_tonnes", "n_destinations", "destination_hhi",
              "top5_share", "top1_importer"]].to_string(
            index=False,
            formatters={"total_tonnes": "{:,.0f}".format, "destination_hhi": "{:.3f}".format,
                        "top5_share": "{:.2f}".format},
        )
    )
    print("\n== importer response, 2021->2023 ==")
    groups = pd.read_csv(OUT / "importer_response_groups.csv").query("transition == '2021_2023'")
    print(groups.round(4).to_string(index=False))
    print("\n== growth concentration ==")
    growth_table = pd.read_csv(OUT / "event_growth_concentration.csv")
    print(
        growth_table[["year_from", "year_to", "growth_tonnes", "growth_hhi",
                      "growth_top5_share", "top5_exporters"]].to_string(
            index=False,
            formatters={"growth_tonnes": "{:,.0f}".format, "growth_hhi": "{:.3f}".format,
                        "growth_top5_share": "{:.2f}".format},
        )
    )


if __name__ == "__main__":
    main()
