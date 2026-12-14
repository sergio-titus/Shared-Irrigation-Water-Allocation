
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


BASE = Path("results/multiclimate_extension")

SOURCE = BASE / "reference_irrigation_analysis"

FLUX_DIR = SOURCE / "daily_water_flux"

OUTPUT_DIR = BASE / "agronomic_water_balance"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLIMATES = ["Cotonou", "Niamey", "Tunis"]

YEARS = [1998, 2001, 2004]

FIELDS = ["F1", "F2", "F3", "F4"]

SMT_VALUES = [100, 60, 0]

FLUX_COLUMNS = [
    "IrrDay",
    "Infl",
    "Runoff",
    "DeepPerc",
    "TileDrain",
    "CR",
    "GwIn",
    "Es",
    "EsPot",
    "Tr",
    "TrPot",
]


def safe_ratio(numerator, denominator):

    if abs(denominator) < 1e-12:
        return np.nan

    return 100.0 * numerator / denominator


def analyze_field(climate, year, field, smt):

    filename = (
        f"{climate}_{year}_{field}_"
        f"SMT{smt}.csv"
    )

    path = FLUX_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    raw = pd.read_csv(path)

    required = [
        "time_step_counter",
        "dap",
    ] + FLUX_COLUMNS

    missing = [
        column
        for column in required
        if column not in raw.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing columns in {filename}: {missing}"
        )

    # Exclude unfilled output rows.
    populated = (
        raw["time_step_counter"].ne(0)
        | raw["dap"].gt(0)
        | raw[FLUX_COLUMNS].fillna(0).ne(0).any(axis=1)
    )

    simulated = raw.loc[populated].copy()

    # Restrict flux comparisons to crop-growing days.
    active = simulated.loc[
        simulated["dap"] > 0
    ].copy()

    if active.empty:
        raise RuntimeError(
            f"No active crop records: {filename}"
        )

    if active["time_step_counter"].duplicated().any():
        raise RuntimeError(
            f"Duplicate active time steps: {filename}"
        )

    values = active[FLUX_COLUMNS].to_numpy(
        dtype=float
    )

    if not np.isfinite(values).all():
        raise RuntimeError(
            f"Non-finite flux values: {filename}"
        )

    totals = active[FLUX_COLUMNS].sum()

    irrigation = float(totals["IrrDay"])

    infiltration = float(totals["Infl"])

    runoff = float(totals["Runoff"])

    drainage = float(totals["DeepPerc"])

    evaporation = float(totals["Es"])

    potential_evaporation = float(totals["EsPot"])

    transpiration = float(totals["Tr"])

    potential_transpiration = float(totals["TrPot"])

    actual_et = evaporation + transpiration

    potential_et = (
        potential_evaporation
        + potential_transpiration
    )

    return {
        "Climate": climate,
        "Year": year,
        "Field": field,
        "SMT": smt,
        "Raw rows": len(raw),
        "Simulated rows": len(simulated),
        "Crop days": len(active),
        "Irrigation": irrigation,
        "All recorded irrigation":
            float(simulated["IrrDay"].sum()),
        "Infiltration": infiltration,
        "Runoff": runoff,
        "Deep percolation": drainage,
        "Tile drainage": float(totals["TileDrain"]),
        "Capillary rise": float(totals["CR"]),
        "Groundwater inflow": float(totals["GwIn"]),
        "Soil evaporation": evaporation,
        "Potential soil evaporation":
            potential_evaporation,
        "Transpiration": transpiration,
        "Potential transpiration":
            potential_transpiration,
        "Actual ET": actual_et,
        "Potential ET": potential_et,
        "Transpiration satisfaction (%)":
            safe_ratio(
                transpiration,
                potential_transpiration,
            ),
        "Transpiration share of ET (%)":
            safe_ratio(
                transpiration,
                actual_et,
            ),
    }


def merge_yield_results(flux_df):

    fields = pd.read_csv(
        SOURCE / "field_results.csv"
    )

    columns = [
        "Climate",
        "Year",
        "Field",
        "SMT",
        "Yield (tonne/ha)",
        "Irrigation (mm)",
        "Yield retention (%)",
    ]

    fields = fields[columns].copy()

    merged = flux_df.merge(
        fields,
        on=["Climate", "Year", "Field", "SMT"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not merged["_merge"].eq("both").all():
        raise RuntimeError(
            "Missing matching seasonal yield results."
        )

    merged = merged.drop(columns="_merge")

    merged["Irrigation difference"] = (
        merged["All recorded irrigation"]
        - merged["Irrigation (mm)"]
    )

    merged["Irrigation match"] = np.isclose(
        merged["All recorded irrigation"],
        merged["Irrigation (mm)"],
        atol=1e-5,
        rtol=1e-6,
    )

    return merged


def aggregate_climate_year(df):

    sums = [
        "Irrigation",
        "Irrigation (mm)",
        "Infiltration",
        "Runoff",
        "Deep percolation",
        "Tile drainage",
        "Capillary rise",
        "Groundwater inflow",
        "Soil evaporation",
        "Potential soil evaporation",
        "Transpiration",
        "Potential transpiration",
        "Actual ET",
        "Potential ET",
    ]

    aggregation = {
        column: "sum"
        for column in sums
    }

    aggregation["Yield (tonne/ha)"] = "mean"

    aggregation["Yield retention (%)"] = "mean"

    aggregation["Crop days"] = "mean"

    result = (
        df.groupby(
            ["Climate", "Year", "SMT"],
            as_index=False,
        )
        .agg(aggregation)
    )

    result["Transpiration satisfaction (%)"] = (
        100
        * result["Transpiration"]
        / result["Potential transpiration"]
        .replace(0, np.nan)
    )

    result["Transpiration share of ET (%)"] = (
        100
        * result["Transpiration"]
        / result["Actual ET"]
        .replace(0, np.nan)
    )

    return result


def compare_regimes(climate_year):

    records = []

    variables = [
        "Irrigation",
        "Infiltration",
        "Runoff",
        "Deep percolation",
        "Tile drainage",
        "Capillary rise",
        "Groundwater inflow",
        "Soil evaporation",
        "Transpiration",
        "Actual ET",
    ]

    for climate in CLIMATES:

        for year in YEARS:

            data = climate_year.loc[
                (climate_year["Climate"] == climate)
                & (climate_year["Year"] == year)
            ].set_index("SMT")

            reference = data.loc[100]

            for smt in [60, 0]:

                alternative = data.loc[smt]

                record = {
                    "Climate": climate,
                    "Year": year,
                    "Reference SMT": 100,
                    "Comparison SMT": smt,
                    "Reference yield":
                        reference["Yield (tonne/ha)"],
                    "Alternative yield":
                        alternative["Yield (tonne/ha)"],
                    "Yield retention (%)":
                        safe_ratio(
                            alternative["Yield (tonne/ha)"],
                            reference["Yield (tonne/ha)"],
                        ),
                }

                for variable in variables:

                    ref = float(reference[variable])

                    alt = float(alternative[variable])

                    difference = ref - alt

                    record[f"Reference {variable}"] = ref

                    record[f"Alternative {variable}"] = alt

                    record[f"Reduction in {variable}"] = (
                        difference
                    )

                    record[f"{variable} reduction (%)"] = (
                        safe_ratio(difference, ref)
                    )

                saved = record[
                    "Reduction in Irrigation"
                ]

                for variable in [
                    "Deep percolation",
                    "Soil evaporation",
                    "Runoff",
                    "Transpiration",
                ]:

                    record[
                        f"{variable} reduction / irrigation saved (%)"
                    ] = safe_ratio(
                        record[f"Reduction in {variable}"],
                        saved,
                    )

                records.append(record)

    return pd.DataFrame(records)


def generate_figures(summary):

    regimes = [0, 60, 100]

    labels = [
        "Rainfed",
        "SMT 60",
        "SMT 100",
    ]

    for climate in CLIMATES:

        data = (
            summary.loc[
                summary["Climate"] == climate
            ]
            .set_index("SMT")
            .reindex(regimes)
        )

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        bottom = np.zeros(len(regimes))

        components = [
            "Transpiration",
            "Soil evaporation",
            "Deep percolation",
            "Runoff",
            "Tile drainage",
        ]

        for component in components:

            values = data[component].to_numpy(
                dtype=float
            )

            ax.bar(
                labels,
                values,
                bottom=bottom,
                label=component,
            )

            bottom += values

        ax.set_ylabel(
            "Combined crop-period water flux (mm)"
        )

        ax.set_title(
            f"{climate}: water flux components"
        )

        ax.legend()

        ax.grid(
            axis="y",
            alpha=0.2,
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR
            / f"{climate.lower()}_water_flux.png",
            dpi=300,
        )

        plt.close(fig)

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    x = np.arange(len(CLIMATES))

    width = 0.25

    for i, smt in enumerate(regimes):

        data = (
            summary.loc[
                summary["SMT"] == smt
            ]
            .set_index("Climate")
            .reindex(CLIMATES)
        )

        ax.bar(
            x + (i - 1) * width,
            data["Transpiration satisfaction (%)"],
            width=width,
            label=labels[i],
        )

    ax.set_xticks(x, CLIMATES)

    ax.set_ylabel(
        "Transpiration satisfaction (%)"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "transpiration_satisfaction.png",
        dpi=300,
    )

    plt.close(fig)


def main():

    print("=" * 100)
    print("AGRONOMIC WATER FLUX ANALYSIS")
    print("=" * 100)

    records = []

    for climate in CLIMATES:

        for year in YEARS:

            for field in FIELDS:

                for smt in SMT_VALUES:

                    records.append(
                        analyze_field(
                            climate,
                            year,
                            field,
                            smt,
                        )
                    )

        print(f"{climate}: completed")

    fields = pd.DataFrame(records)

    assert len(fields) == 108

    assert not fields.duplicated(
        ["Climate", "Year", "Field", "SMT"]
    ).any()

    fields = merge_yield_results(fields)

    fields.to_csv(
        OUTPUT_DIR / "field_water_flux.csv",
        index=False,
    )

    print("\n" + "=" * 100)
    print("1. IRRIGATION RECONCILIATION")
    print("=" * 100)

    print(
        "Field simulations:",
        len(fields),
    )

    print(
        "Maximum absolute irrigation difference:",
        fields["Irrigation difference"].abs().max(),
    )

    print(
        "All irrigation totals match:",
        bool(fields["Irrigation match"].all()),
    )

    if not fields["Irrigation match"].all():

        print(
            fields.loc[
                ~fields["Irrigation match"],
                [
                    "Climate",
                    "Year",
                    "Field",
                    "SMT",
                    "All recorded irrigation",
                    "Irrigation (mm)",
                    "Irrigation difference",
                ],
            ].to_string(index=False)
        )

        raise RuntimeError(
            "Investigate irrigation reconciliation "
            "before interpreting water flux results."
        )

    climate_year = aggregate_climate_year(
        fields
    )

    summary = (
        climate_year.groupby(
            ["Climate", "SMT"],
            as_index=False,
        )
        .mean(numeric_only=True)
        .drop(columns="Year")
    )

    comparisons = compare_regimes(
        climate_year
    )

    comparison_summary = (
        comparisons.groupby(
            ["Climate", "Comparison SMT"],
            as_index=False,
        )
        .mean(numeric_only=True)
        .drop(columns="Year")
    )

    climate_year.to_csv(
        OUTPUT_DIR / "climate_year_water_flux.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "climate_water_flux_summary.csv",
        index=False,
    )

    comparisons.to_csv(
        OUTPUT_DIR / "paired_water_flux_comparisons.csv",
        index=False,
    )

    comparison_summary.to_csv(
        OUTPUT_DIR / "paired_water_flux_summary.csv",
        index=False,
    )

    print("\n" + "=" * 100)
    print("2. MEAN WATER FLUXES BY CLIMATE AND SMT")
    print("=" * 100)

    columns = [
        "Climate",
        "SMT",
        "Irrigation",
        "Infiltration",
        "Runoff",
        "Deep percolation",
        "Soil evaporation",
        "Transpiration",
        "Actual ET",
        "Transpiration satisfaction (%)",
        "Yield retention (%)",
    ]

    print(
        summary[columns]
        .round(3)
        .to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("3. WATER FLUX REDUCTIONS: SMT 100 VS SMT 60")
    print("=" * 100)

    reduction_columns = [
        "Climate",
        "Reduction in Irrigation",
        "Reduction in Deep percolation",
        "Reduction in Soil evaporation",
        "Reduction in Runoff",
        "Reduction in Transpiration",
        "Yield retention (%)",
    ]

    print(
        comparison_summary.loc[
            comparison_summary["Comparison SMT"] == 60,
            reduction_columns,
        ].round(3).to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("4. NIAMEY: YEAR-BY-YEAR WATER SAVINGS")
    print("=" * 100)

    niamey = comparisons.loc[
        (comparisons["Climate"] == "Niamey")
        & (comparisons["Comparison SMT"] == 60)
    ]

    columns = [
        "Year",
        "Reference Irrigation",
        "Alternative Irrigation",
        "Reduction in Irrigation",
        "Reduction in Deep percolation",
        "Reduction in Soil evaporation",
        "Reduction in Transpiration",
        "Yield retention (%)",
    ]

    print(
        niamey[columns]
        .round(3)
        .to_string(index=False)
    )

    generate_figures(summary)

    print("\n" + "=" * 100)
    print("FINAL INTEGRITY")
    print("=" * 100)

    print("Field water flux records:", len(fields))
    print("Climate-year summaries:", len(climate_year))
    print("Paired regime comparisons:", len(comparisons))
    print("Irrigation reconciliation: PASS")
    print("New AquaCrop simulations: NO")
    print("PPO training performed: NO")
    print("Protected test years accessed: NO")

    print("\nResults saved in:", OUTPUT_DIR)

    print("\nAGRONOMIC WATER FLUX ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
