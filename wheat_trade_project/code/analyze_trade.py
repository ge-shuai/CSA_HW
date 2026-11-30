"""Run the two wheat trade experiments and their sensitivity checks."""

from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_trade_data import PANEL_MIN_TONNES, RUSSIA_CODE, YEARS


PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "data" / "processed"
REPORTING_FILES = {
    "importer": "trade_edges_importer.csv",
    "importer_first": "trade_edges_importer_first.csv",
}
ANCHOR = (RUSSIA_CODE, 230)  # Russia and Ukraine, identified by FAOSTAT area codes.
SHOCK_TONNES = 10_000_000
MATCH_TOLERANCE = 0.20
HIGH_CUTOFF = 0.10
TOP_COUNT = 10


def annual_metrics(matrix, panel):
    imports = matrix.loc[panel]
    totals = imports.sum(axis=1)
    shares = imports.div(totals, axis=0)
    return pd.DataFrame(
        {
            "import_tonnes": totals,
            "supplier_count": imports.gt(0).sum(axis=1),
            "hhi": shares.pow(2).sum(axis=1),
            "russia_ukraine_share": shares[list(ANCHOR)].sum(axis=1),
        }
    )


def cross_year_changes(annual):
    first, last = (annual.xs(year, level="year") for year in (YEARS[0], YEARS[-1]))
    changes = first[["hhi", "russia_ukraine_share"]].add_suffix("_2021").join(
        last[["hhi", "russia_ukraine_share"]].add_suffix("_2023")
    )
    changes["hhi_change"] = (last["hhi"] - first["hhi"]).round(12)
    changes["russia_ukraine_share_change"] = (
        last["russia_ukraine_share"] - first["russia_ukraine_share"]
    ).round(12)
    changes["diverged"] = changes["hhi_change"].lt(0) & changes["russia_ukraine_share_change"].gt(0)
    changes["diverged_above_thresholds"] = changes["hhi_change"].le(-0.02) & changes[
        "russia_ukraine_share_change"
    ].ge(0.05)
    return changes.reset_index()


def scenario_design(matrix):
    totals = matrix.sum(axis=0).sort_values(ascending=False, kind="stable")
    top_exporters = set(totals.head(20).index).difference(ANCHOR)
    pairs = [ANCHOR, *combinations(sorted(top_exporters), 2)]
    pair_tonnes = {pair: float(totals.loc[list(pair)].sum()) for pair in pairs}
    anchor_tonnes = pair_tonnes[ANCHOR]
    anchor_gaps = {pair: abs(tonnes / anchor_tonnes - 1) for pair, tonnes in pair_tonnes.items()}

    # The broad comparison uses the smaller of the two totals as a symmetric reference.
    designs = [(ANCHOR, pair, gap, False) for pair, gap in anchor_gaps.items() if pair != ANCHOR]
    for left, right in combinations(pairs[1:], 2):
        if set(left).isdisjoint(right):
            small, large = sorted([pair_tonnes[left], pair_tonnes[right]])
            designs.append((left, right, large / small - 1, True))
    return pairs, pair_tonnes, anchor_gaps, designs


def scenario_profiles(matrix, panel, pairs, pair_tonnes, shock_tonnes):
    imports = matrix.loc[panel]
    totals = imports.sum(axis=1)
    profiles = {}
    for pair in pairs:
        if pair_tonnes[pair] >= shock_tonnes:
            cut_rate = shock_tonnes / pair_tonnes[pair]
            profiles[pair] = imports.loc[:, list(pair)].sum(axis=1).mul(cut_rate).div(totals)
    return profiles


def compare_profiles(profiles, designs, anchor_gaps, tolerance, cutoff):
    top = {pair: set(profile.nlargest(TOP_COUNT).index) for pair, profile in profiles.items()}
    high = {pair: set(profile.index[profile.ge(cutoff)]) for pair, profile in profiles.items()}
    number_high = {pair: len(importers) for pair, importers in high.items()}
    rows = []
    for left, right, gap, other in designs:
        if gap > tolerance or left not in profiles or right not in profiles:
            continue
        shared = len(high[left] & high[right])
        union = number_high[left] + number_high[right] - shared
        rows.append(
            {
                "comparison": "other_pairs" if other else "russia_ukraine",
                "both_in_anchor_band": max(anchor_gaps[left], anchor_gaps[right]) <= tolerance,
                "exporter_left_1": left[0],
                "exporter_left_2": left[1],
                "exporter_right_1": right[0],
                "exporter_right_2": right[1],
                "scale_gap": gap,
                "shared_top_ten": len(top[left] & top[right]),
                "left_high_count": number_high[left],
                "right_high_count": number_high[right],
                "shared_high_count": shared,
                "high_union_count": union,
                "high_jaccard": shared / union if union else np.nan,
            }
        )
    return pd.DataFrame(rows)


def summarize_comparisons(comparisons):
    rows = []
    categories = {
        "russia_ukraine": comparisons["comparison"].eq("russia_ukraine"),
        "other_pairs": comparisons["comparison"].eq("other_pairs"),
        "other_pairs_near_anchor": comparisons["comparison"].eq("other_pairs")
        & comparisons["both_in_anchor_band"],
    }
    for category, mask in categories.items():
        selected = comparisons.loc[mask]
        rows.append(
            {
                "comparison": category,
                "comparison_count": len(selected),
                "no_top_ten_overlap": int(selected["shared_top_ten"].eq(0).sum()),
                "at_most_one_top_ten_overlap": int(selected["shared_top_ten"].le(1).sum()),
                "median_shared_top_ten": selected["shared_top_ten"].median() if len(selected) else np.nan,
                "nonempty_high_union_count": int(selected["high_union_count"].gt(0).sum()),
                "no_high_exposure_overlap": int(
                    (selected["high_union_count"].gt(0) & selected["shared_high_count"].eq(0)).sum()
                ),
                "median_high_jaccard": selected["high_jaccard"].dropna().median()
                if selected["high_jaccard"].notna().any()
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def anchor_exposure_table(profiles, pair_tonnes, anchor_gaps, importer_totals):
    tables = []
    for pair, profile in profiles.items():
        if anchor_gaps[pair] <= MATCH_TOLERANCE:
            tables.append(
                pd.DataFrame(
                    {
                        "exporter_1": pair[0],
                        "exporter_2": pair[1],
                        "baseline_export_tonnes": pair_tonnes[pair],
                        "export_cut_fraction": SHOCK_TONNES / pair_tonnes[pair],
                        "importer_code": profile.index,
                        "baseline_import_tonnes": importer_totals,
                        "direct_import_loss_tonnes": profile * importer_totals,
                        "direct_import_loss_share": profile,
                    }
                )
            )
    return pd.concat(tables, ignore_index=True)


def run_analysis(output):
    edge_tables = {policy: pd.read_csv(DATA / file) for policy, file in REPORTING_FILES.items()}
    published_panel = pd.read_csv(DATA / "importer_panel.csv")["importer_code"].tolist()
    areas = pd.concat(
        [
            edge_tables["importer_first"][["exporter_code", "exporter"]].set_axis(["code", "name"], axis=1),
            edge_tables["importer_first"][["importer_code", "importer"]].set_axis(["code", "name"], axis=1),
        ]
    ).drop_duplicates().set_index("code")["name"]

    panel_thresholds = (250_000, PANEL_MIN_TONNES, 1_000_000)
    primary_totals = edge_tables["importer"].groupby(["importer_code", "year"])["trade_tonnes"].sum().unstack()
    panels = {
        minimum: primary_totals.index[primary_totals.loc[:, list(YEARS)].ge(minimum).all(axis=1)].tolist()
        for minimum in panel_thresholds
    }
    if panels[PANEL_MIN_TONNES] != published_panel:
        raise ValueError("The reconstructed primary panel must match the data-preparation panel.")

    # Change one assumption at a time so differences can be traced to a single choice.
    sensitivity = [
        ("base", PANEL_MIN_TONNES, SHOCK_TONNES, MATCH_TOLERANCE, HIGH_CUTOFF),
        ("panel_250k", 250_000, SHOCK_TONNES, MATCH_TOLERANCE, HIGH_CUTOFF),
        ("panel_1m", 1_000_000, SHOCK_TONNES, MATCH_TOLERANCE, HIGH_CUTOFF),
        ("shock_5m", PANEL_MIN_TONNES, 5_000_000, MATCH_TOLERANCE, HIGH_CUTOFF),
        ("shock_15m", PANEL_MIN_TONNES, 15_000_000, MATCH_TOLERANCE, HIGH_CUTOFF),
        ("match_10pct", PANEL_MIN_TONNES, SHOCK_TONNES, 0.10, HIGH_CUTOFF),
        ("high_cutoff_5pct", PANEL_MIN_TONNES, SHOCK_TONNES, MATCH_TOLERANCE, 0.05),
        ("high_cutoff_15pct", PANEL_MIN_TONNES, SHOCK_TONNES, MATCH_TOLERANCE, 0.15),
    ]
    tables = {
        key: []
        for key in (
            "importer_metrics", "importer_changes", "divergence_sensitivity",
            "scenario_exposure", "scenario_comparisons", "scenario_sensitivity",
        )
    }
    for policy, edges in edge_tables.items():
        matrices = {
            year: edges.loc[edges["year"].eq(year)].pivot(
                index="importer_code", columns="exporter_code", values="trade_tonnes",
            ).fillna(0).sort_index(axis=1)
            for year in YEARS
        }
        for minimum, panel in panels.items():
            annual = pd.concat(
                {year: annual_metrics(matrix, panel) for year, matrix in matrices.items()},
                names=["year"],
            )
            changes = cross_year_changes(annual)
            diverged = changes.loc[changes["diverged"]]
            tables["divergence_sensitivity"].append(
                pd.DataFrame(
                    [{
                        "reporting": policy,
                        "panel_minimum_tonnes": minimum,
                        "panel_count": len(panel),
                        "divergence_count": len(diverged),
                        "divergence_above_thresholds_count": int(changes["diverged_above_thresholds"].sum()),
                        "median_hhi_change_among_divergent": diverged["hhi_change"].median(),
                        "median_pair_share_change_among_divergent": diverged["russia_ukraine_share_change"].median(),
                    }]
                )
            )
            if minimum == PANEL_MIN_TONNES:
                tables["importer_metrics"].append(annual.reset_index().assign(reporting=policy))
                tables["importer_changes"].append(changes.assign(reporting=policy))

        for year, matrix in matrices.items():
            pairs, pair_tonnes, anchor_gaps, designs = scenario_design(matrix)
            for label, minimum, shock, tolerance, cutoff in sensitivity:
                panel = panels[minimum]
                profiles = scenario_profiles(matrix, panel, pairs, pair_tonnes, shock)
                comparison = compare_profiles(profiles, designs, anchor_gaps, tolerance, cutoff)
                tables["scenario_sensitivity"].append(
                    summarize_comparisons(comparison).assign(
                        reporting=policy, year=year, variant=label, panel_count=len(panel),
                        shock_tonnes=shock, match_tolerance=tolerance, high_cutoff=cutoff,
                    )
                )
                if label == "base":
                    tables["scenario_comparisons"].append(comparison.assign(reporting=policy, year=year))
                    tables["scenario_exposure"].append(
                        anchor_exposure_table(profiles, pair_tonnes, anchor_gaps, matrix.loc[panel].sum(axis=1))
                        .assign(reporting=policy, year=year)
                    )

    output.mkdir(parents=True, exist_ok=True)
    for key, parts in tables.items():
        table = pd.concat(parts, ignore_index=True)
        if "importer_code" in table:
            table.insert(table.columns.get_loc("importer_code") + 1, "importer", table["importer_code"].map(areas))
        table.to_csv(output / f"{key}.csv", index=False, encoding="utf-8-sig", float_format="%.10f")
        print(f"{key}.csv: {len(table):,} rows")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "results" / "tables")
    run_analysis(parser.parse_args().output_dir)
