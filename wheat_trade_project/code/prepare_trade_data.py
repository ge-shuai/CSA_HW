"""Prepare reproducible wheat trade edge lists and a coverage audit."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import pandas as pd


PROJECT = Path(__file__).resolve().parent.parent
SOURCE = PROJECT / "data" / "source" / "faostat_trade_sample.parquet"
SOURCE_SHA256 = "e50e5e3a58bf82f82d77eeffd3301e370f2326c289db12bea6c68979701cfb45"
YEARS = (2021, 2022, 2023)
WHEAT_CODE = 15
RUSSIA_CODE = 185
PANEL_MIN_TONNES = 500_000
BILATERAL_KEY = ["year", "exporter_code", "importer_code"]
EDGE_COLUMNS = [
    "year",
    "exporter_code",
    "exporter",
    "importer_code",
    "importer",
    "trade_tonnes",
    "reported_by",
    "flag",
]


def load_wheat_records():
    if sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Unexpected source file SHA-256: {SOURCE}")

    source = pd.read_parquet(SOURCE).rename(columns={"value": "trade_tonnes"})
    wheat = source.loc[source["item_code"].eq(WHEAT_CODE) & source["year"].isin(YEARS)]
    if set(wheat["year"].unique()) != set(YEARS):
        raise ValueError("The wheat dataset must cover all three study years.")
    if wheat[EDGE_COLUMNS].isna().any().any():
        raise ValueError("A selected wheat record has a missing required field.")
    if not (wheat["item"].eq("Wheat") & wheat["measure"].eq("quantity") & wheat["unit"].eq("t")).all():
        raise ValueError("Expected wheat quantities in tonnes.")
    if not wheat["reported_by"].isin(["importer", "exporter"]).all():
        raise ValueError("Found an unknown reporting side.")
    if wheat["trade_tonnes"].isin([float("inf"), float("-inf")]).any():
        raise ValueError("Found a non-finite trade volume.")

    is_self_trade = wheat["exporter_code"].eq(wheat["importer_code"])
    records = wheat.loc[wheat["trade_tonnes"].gt(0) & ~is_self_trade, EDGE_COLUMNS].copy()
    if records.duplicated(BILATERAL_KEY + ["reported_by"]).any():
        raise ValueError("Found multiple reports from the same side for a year and bilateral edge.")

    areas = pd.concat(
        [
            records[["exporter_code", "exporter"]].set_axis(["code", "name"], axis=1),
            records[["importer_code", "importer"]].set_axis(["code", "name"], axis=1),
        ],
        ignore_index=True,
    ).drop_duplicates()
    if areas["code"].duplicated().any() or areas["name"].duplicated().any():
        raise ValueError("FAOSTAT area codes and names do not map one-to-one.")
    return wheat, records


def build_edges(records):
    importer = records.loc[records["reported_by"].eq("importer")]
    exporter = records.loc[records["reported_by"].eq("exporter")]
    importer_first = pd.concat([importer, exporter]).drop_duplicates(BILATERAL_KEY)
    return importer.sort_values(BILATERAL_KEY), exporter, importer_first.sort_values(BILATERAL_KEY)


def build_importer_panel(importer_edges):
    totals = (
        importer_edges.groupby(["importer_code", "importer", "year"])["trade_tonnes"]
        .sum()
        .unstack("year")
        .loc[:, list(YEARS)]
    )
    eligible = totals.loc[totals.notna().all(axis=1) & totals.ge(PANEL_MIN_TONNES).all(axis=1)]
    if eligible.empty:
        raise ValueError("The fixed importer panel is empty.")
    return eligible.rename(columns={year: f"import_tonnes_{year}" for year in YEARS}).reset_index()


def build_audit(wheat, importer, exporter, importer_first, panel):
    matched = importer[BILATERAL_KEY + ["trade_tonnes"]].merge(
        exporter[BILATERAL_KEY + ["trade_tonnes"]],
        on=BILATERAL_KEY,
        suffixes=("_importer", "_exporter"),
        validate="one_to_one",
    )
    audit_rows = []
    for year in YEARS:
        raw_year = wheat.loc[wheat["year"].eq(year)]
        incoming = importer.loc[importer["year"].eq(year)]
        outgoing = exporter.loc[exporter["year"].eq(year)]
        combined = importer_first.loc[importer_first["year"].eq(year)]
        matched_year = matched.loc[matched["year"].eq(year)]
        fallback = combined.loc[combined["reported_by"].eq("exporter")]
        russia_imports = incoming.loc[incoming["exporter_code"].eq(RUSSIA_CODE)]
        russia_exports = outgoing.loc[outgoing["exporter_code"].eq(RUSSIA_CODE)]
        incoming_total = incoming["trade_tonnes"].sum()
        panel_total = panel[f"import_tonnes_{year}"].sum()
        audit_rows.append(
            {
                "year": year,
                "source_report_rows": len(raw_year),
                "self_trade_rows": int(raw_year["exporter_code"].eq(raw_year["importer_code"]).sum()),
                "nonpositive_rows": int(raw_year["trade_tonnes"].le(0).sum()),
                "importer_reported_edges": len(incoming),
                "exporter_reported_edges": len(outgoing),
                "dual_reported_edges": len(matched_year),
                "dual_reported_edges_with_different_tonnes": int(
                    matched_year["trade_tonnes_importer"].ne(matched_year["trade_tonnes_exporter"]).sum()
                ),
                "importer_reported_importers": incoming["importer_code"].nunique(),
                "importer_reported_exporters": incoming["exporter_code"].nunique(),
                "importer_reported_tonnes": incoming_total,
                "importer_first_edges": len(combined),
                "importer_first_importers": combined["importer_code"].nunique(),
                "importer_first_exporters": combined["exporter_code"].nunique(),
                "importer_first_tonnes": combined["trade_tonnes"].sum(),
                "exporter_fallback_edges": len(fallback),
                "exporter_fallback_tonnes": fallback["trade_tonnes"].sum(),
                "fixed_panel_importers": len(panel),
                "fixed_panel_tonnes": panel_total,
                "fixed_panel_percent_of_importer_reported_tonnes": 100 * panel_total / incoming_total,
                "russia_edges_seen_by_importers": len(russia_imports),
                "russia_tonnes_seen_by_importers": russia_imports["trade_tonnes"].sum(),
                "russia_edges_reported_by_russia": len(russia_exports),
                "russia_tonnes_reported_by_russia": russia_exports["trade_tonnes"].sum(),
            }
        )
    return pd.DataFrame(audit_rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data" / "processed")
    args = parser.parse_args()

    wheat, records = load_wheat_records()
    importer, exporter, importer_first = build_edges(records)
    panel = build_importer_panel(importer)
    audit = build_audit(wheat, importer, exporter, importer_first, panel)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, table in {
        "trade_edges_importer.csv": importer,
        "trade_edges_importer_first.csv": importer_first,
        "importer_panel.csv": panel,
        "data_audit.csv": audit,
    }.items():
        table.to_csv(args.output_dir / filename, index=False, encoding="utf-8-sig", float_format="%.2f")
        print(f"{filename}: {len(table):,} rows")


if __name__ == "__main__":
    main()
