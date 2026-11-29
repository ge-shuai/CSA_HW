"""Reproduce the network summary and extra comparisons used in the presentation."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import pandas as pd

from analyze_trade import ANCHOR, DATA, PROJECT, SHOCK_TONNES


VISUAL_YEAR = 2023
BENCHMARK = (10, 33)  # Australia and Canada.
ALLOCATION_SHARES = (0.25, 0.50, 0.75)
TOP_IMPORTERS = 10


def network_statistics(edges):
    rows = []
    for year, flows in edges.groupby("year"):
        nodes = len(set(flows["exporter_code"]) | set(flows["importer_code"]))
        edge_count = len(flows)
        rows.append(
            {
                "year": year,
                "node_count": nodes,
                "edge_count": edge_count,
                "mean_in_degree": edge_count / nodes,
                "directed_density": edge_count / (nodes * (nodes - 1)),
                "reported_trade_tonnes": flows["trade_tonnes"].sum(),
            }
        )
    return pd.DataFrame(rows)


def calculate_losses(matrix, panel, pair, first_share=None):
    pair_edges = matrix.loc[:, list(pair)]
    exporter_tonnes = pair_edges.sum()
    if first_share is None:
        first_share = exporter_tonnes.iloc[0] / exporter_tonnes.sum()
    cut_tonnes = pd.Series(
        [first_share, 1 - first_share], index=exporter_tonnes.index
    ).mul(SHOCK_TONNES)
    if cut_tonnes.gt(exporter_tonnes).any():
        raise ValueError("The assigned cut exceeds an exporter's baseline trade.")

    losses = pair_edges.mul(cut_tonnes.div(exporter_tonnes), axis=1).sum(axis=1)
    if abs(losses.sum() - SHOCK_TONNES) > 1e-5:
        raise ValueError("The network must distribute exactly the assigned shock.")
    return pd.DataFrame(
        {
            "loss_tonnes": losses.loc[panel],
            "loss_share": losses.loc[panel].div(matrix.loc[panel].sum(axis=1)),
        }
    )


def rank_comparison(matrix, panel, importer_names):
    records = []
    for pair, scenario in [(ANCHOR, "russia_ukraine"), (BENCHMARK, "australia_canada")]:
        losses = calculate_losses(matrix, panel, pair)
        amount_rank = losses["loss_tonnes"].rank(method="first", ascending=False).astype(int)
        share_rank = losses["loss_share"].rank(method="first", ascending=False).astype(int)
        records.append(
            losses.assign(
                tonnes_rank=amount_rank,
                share_rank=share_rank,
                importer=importer_names.loc[losses.index],
                scenario=scenario,
            ).reset_index()
        )
    return pd.concat(records, ignore_index=True)


def allocation_comparison(matrix, panel):
    reference_profiles = {
        share: calculate_losses(matrix, panel, ANCHOR, share)["loss_share"]
        for share in ALLOCATION_SHARES
    }
    comparison_profiles = {
        share: calculate_losses(matrix, panel, BENCHMARK, share)["loss_share"]
        for share in ALLOCATION_SHARES
    }
    rows = []
    for reference_share, comparison_share in product(ALLOCATION_SHARES, repeat=2):
        reference = reference_profiles[reference_share]
        comparison = comparison_profiles[comparison_share]
        shared = set(reference.nlargest(TOP_IMPORTERS).index) & set(
            comparison.nlargest(TOP_IMPORTERS).index
        )
        rows.append(
            {
                "russia_share_of_pair_cut_tonnes": reference_share,
                "australia_share_of_pair_cut_tonnes": comparison_share,
                "shared_top_ten": len(shared),
                "shared_importers_above_10_percent": int(
                    (reference.ge(0.10) & comparison.ge(0.10)).sum()
                ),
                "egypt_loss_share_russia_ukraine": reference.loc[59],
                "egypt_loss_share_australia_canada": comparison.loc[59],
                "japan_loss_share_russia_ukraine": reference.loc[110],
                "japan_loss_share_australia_canada": comparison.loc[110],
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "results" / "tables")
    output = parser.parse_args().output_dir
    edges = pd.read_csv(DATA / "trade_edges_importer.csv")
    panel_rows = pd.read_csv(DATA / "importer_panel.csv")
    panel = panel_rows["importer_code"].sort_values().tolist()
    importer_names = panel_rows.set_index("importer_code")["importer"]
    latest = edges.loc[edges["year"].eq(VISUAL_YEAR)]
    matrix = latest.pivot(index="importer_code", columns="exporter_code", values="trade_tonnes").fillna(0)
    strongest = latest.sort_values(
        ["trade_tonnes", "exporter_code", "importer_code"], ascending=[False, True, True]
    ).head(15).copy()
    strongest.insert(0, "flow_rank", range(1, len(strongest) + 1))
    strongest["share_of_reported_year_tonnes"] = strongest["trade_tonnes"] / latest["trade_tonnes"].sum()

    output.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "annual_network_statistics": network_statistics(edges),
        "largest_2023_trade_edges": strongest,
        "scenario_2023_ratio_vs_tonnes": rank_comparison(matrix, panel, importer_names),
        "scenario_2023_allocation_sensitivity": allocation_comparison(matrix, panel),
    }.items():
        table.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.10f")
        print(f"{name}.csv: {len(table)} rows")


if __name__ == "__main__":
    main()
