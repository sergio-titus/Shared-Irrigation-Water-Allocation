
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from aquacrop import (
    AquaCropModel,
    Soil,
    Crop,
    InitialWaterContent,
    IrrigationManagement,
)

from multiclimate_optimization_core import (
    WEATHER_BY_CLIMATE,
    FIELD_CONFIGS,
    MAX_FIELD_IRRIGATION,
)


CLIMATES = ["Cotonou", "Niamey", "Tunis"]
YEARS = list(range(1984, 2019))
SMT_VALUES = [100, 90, 80, 70, 60, 50, 40, 0]

OUTPUT_DIR = (
    Path("results")
    / "multiclimate_extension"
    / "reference_irrigation_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REFERENCE_PATH = (
    Path("results")
    / "multiclimate_extension"
    / "reference"
    / "development_reference_fields.csv"
)


def run_field(climate, year, field, planting_date, smt):

    if year >= 2019:
        raise ValueError("Protected final test year.")

    weather = WEATHER_BY_CLIMATE[climate]

    weather = weather.loc[
        weather["Date"].dt.year == year
    ].copy()

    soil = Soil(soil_type="SandyLoam")

    crop = Crop(
        "Maize",
        planting_date=planting_date,
    )

    initial_water = InitialWaterContent(
        value=["FC"]
    )

    if smt == 0:

        irrigation = IrrigationManagement(
            irrigation_method=0
        )

    else:

        irrigation = IrrigationManagement(
            irrigation_method=1,
            SMT=[smt] * 4,
            MaxIrr=MAX_FIELD_IRRIGATION,
            MaxIrrSeason=10000,
        )

    model = AquaCropModel(
        sim_start_time=f"{year}/05/01",
        sim_end_time=f"{year}/10/31",
        weather_df=weather,
        soil=soil,
        crop=crop,
        initial_water_content=initial_water,
        irrigation_management=irrigation,
    )

    model.run_model(
        till_termination=True
    )

    results = model.get_simulation_results()

    if results is False or len(results) == 0:

        raise RuntimeError(
            f"Missing results: "
            f"{climate}, {year}, {field}, SMT={smt}"
        )

    row = results.iloc[0]

    crop_yield = float(
        row["Dry yield (tonne/ha)"]
    )

    irrigation_mm = float(
        row["Seasonal irrigation (mm)"]
    )

    if not np.isfinite(crop_yield):
        raise RuntimeError("Non-finite yield.")

    if not np.isfinite(irrigation_mm):
        raise RuntimeError("Non-finite irrigation.")

    if crop_yield < 0 or irrigation_mm < 0:
        raise RuntimeError("Negative simulation result.")

    season_weather = weather.loc[
        weather["Date"].dt.month.between(5, 10)
    ]

    rainfall = float(
        season_weather["Precipitation"].sum()
    )

    reference_et = float(
        season_weather["ReferenceET"].sum()
    )

    result = {
        "Climate": climate,
        "Year": year,
        "Field": field,
        "Planting date": planting_date,
        "SMT": smt,
        "Yield (tonne/ha)": crop_yield,
        "Irrigation (mm)": irrigation_mm,
        "May-October rainfall (mm)": rainfall,
        "May-October ET0 (mm)": reference_et,
        "Climatic water deficit (mm)":
            reference_et - rainfall,
    }

    flux = model.get_water_flux()

    if isinstance(flux, pd.DataFrame):

        if (
            year in [1998, 2001, 2004]
            and smt in [100, 60, 0]
        ):

            flux_output = OUTPUT_DIR / "daily_water_flux"

            flux_output.mkdir(
                parents=True,
                exist_ok=True,
            )

            filename = (
                f"{climate}_{year}_{field}_"
                f"SMT{smt}.csv"
            )

            flux.to_csv(
                flux_output / filename,
                index=False,
            )

    return result


def calculate_retention(df):

    reference = df.loc[
        df["SMT"] == 100,
        [
            "Climate",
            "Year",
            "Field",
            "Yield (tonne/ha)",
            "Irrigation (mm)",
        ]
    ].copy()

    reference = reference.rename(
        columns={
            "Yield (tonne/ha)":
                "Reference yield (tonne/ha)",
            "Irrigation (mm)":
                "Reference irrigation (mm)",
        }
    )

    df = df.merge(
        reference,
        on=["Climate", "Year", "Field"],
        how="left",
        validate="many_to_one",
    )

    assert (
        df["Reference yield (tonne/ha)"] > 0
    ).all()

    df["Yield retention (%)"] = (
        100
        * df["Yield (tonne/ha)"]
        / df["Reference yield (tonne/ha)"]
    )

    reference_irrigation = (
        df["Reference irrigation (mm)"]
        .replace(0, np.nan)
    )

    df["Reference irrigation applied (%)"] = (
        100
        * df["Irrigation (mm)"]
        / reference_irrigation
    )

    df["Irrigation saving (%)"] = (
        100
        - df["Reference irrigation applied (%)"]
    )

    return df


def aggregate_results(df):

    climate_year = (
        df.groupby(
            ["Climate", "Year", "SMT"],
            as_index=False,
        )
        .agg(
            Mean_yield=(
                "Yield (tonne/ha)", "mean"
            ),
            Total_yield=(
                "Yield (tonne/ha)", "sum"
            ),
            Total_reference_yield=(
                "Reference yield (tonne/ha)", "sum"
            ),
            Total_irrigation=(
                "Irrigation (mm)", "sum"
            ),
            Total_reference_irrigation=(
                "Reference irrigation (mm)", "sum"
            ),
            Mean_field_retention=(
                "Yield retention (%)", "mean"
            ),
            Worst_field_retention=(
                "Yield retention (%)", "min"
            ),
        )
    )

    climate_year["Yield retention (%)"] = (
        100
        * climate_year["Total_yield"]
        / climate_year["Total_reference_yield"]
    )

    climate_year["Reference irrigation applied (%)"] = (
        100
        * climate_year["Total_irrigation"]
        / climate_year["Total_reference_irrigation"]
        .replace(0, np.nan)
    )

    climate_year["Irrigation saving (%)"] = (
        100
        - climate_year[
            "Reference irrigation applied (%)"
        ]
    )

    summary = (
        climate_year.groupby(
            ["Climate", "SMT"],
            as_index=False,
        )
        .agg(
            Mean_yield=(
                "Mean_yield", "mean"
            ),
            Mean_irrigation=(
                "Total_irrigation", "mean"
            ),
            Mean_reference_irrigation=(
                "Total_reference_irrigation", "mean"
            ),
            Mean_yield_retention=(
                "Yield retention (%)", "mean"
            ),
            Minimum_year_retention=(
                "Yield retention (%)", "min"
            ),
            Mean_worst_field_retention=(
                "Worst_field_retention", "mean"
            ),
            Mean_irrigation_applied=(
                "Reference irrigation applied (%)",
                "mean"
            ),
            Mean_irrigation_saving=(
                "Irrigation saving (%)", "mean"
            ),
        )
    )

    return climate_year, summary


def generate_figures(summary):

    fig, ax = plt.subplots(figsize=(9, 6))

    for climate in CLIMATES:

        data = summary.loc[
            summary["Climate"] == climate
        ].sort_values(
            "Mean_irrigation_applied"
        )

        ax.plot(
            data["Mean_irrigation_applied"],
            data["Mean_yield_retention"],
            marker="o",
            label=climate,
        )

        for _, row in data.iterrows():

            label = (
                "Rainfed"
                if row["SMT"] == 0
                else f"SMT {int(row['SMT'])}"
            )

            ax.annotate(
                label,
                (
                    row["Mean_irrigation_applied"],
                    row["Mean_yield_retention"],
                ),
                fontsize=8,
                xytext=(4, 5),
                textcoords="offset points",
            )

    ax.axhline(
        98,
        linestyle="--",
        linewidth=1,
        label="98% yield retention",
    )

    ax.set_xlabel(
        "Reference irrigation applied (%)"
    )

    ax.set_ylabel(
        "Mean yield retention (%)"
    )

    ax.set_title(
        "Irrigation consumption and yield retention"
    )

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "irrigation_yield_tradeoff.png",
        dpi=300,
    )

    plt.close(fig)

    for metric, ylabel, filename in [

        (
            "Mean_irrigation",
            "Combined seasonal irrigation (mm)",
            "irrigation_by_smt.png",
        ),

        (
            "Mean_yield_retention",
            "Mean yield retention (%)",
            "yield_retention_by_smt.png",
        ),

    ]:

        fig, ax = plt.subplots(figsize=(9, 5))

        for climate in CLIMATES:

            data = summary.loc[
                summary["Climate"] == climate
            ].sort_values("SMT")

            ax.plot(
                data["SMT"],
                data[metric],
                marker="o",
                label=climate,
            )

        ax.set_xlabel(
            "Soil moisture target (%) — 0 denotes rainfed"
        )

        ax.set_ylabel(ylabel)

        ax.set_xticks(
            sorted(SMT_VALUES)
        )

        ax.legend()
        ax.grid(alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / filename,
            dpi=300,
        )

        plt.close(fig)


def main():

    start = time.time()

    records = []

    expected = (
        len(CLIMATES)
        * len(YEARS)
        * len(FIELD_CONFIGS)
        * len(SMT_VALUES)
    )

    print("=" * 90)
    print("REFERENCE IRRIGATION SENSITIVITY ANALYSIS")
    print("=" * 90)

    print("Development years:", min(YEARS), "-", max(YEARS))
    print("Expected simulations:", expected)

    for climate in CLIMATES:

        print(f"\nCLIMATE: {climate}")

        for year in YEARS:

            for smt in SMT_VALUES:

                for config in FIELD_CONFIGS:

                    result = run_field(
                        climate=climate,
                        year=year,
                        field=config["field"],
                        planting_date=config["planting_date"],
                        smt=smt,
                    )

                    records.append(result)

            print(
                f"{climate:8s} | "
                f"{year} | "
                f"Completed: "
                f"{len(records):4d}/{expected}",
                flush=True,
            )

    df = pd.DataFrame(records)

    assert len(df) == expected

    assert not df.duplicated(
        ["Climate", "Year", "Field", "SMT"]
    ).any()

    assert df["Year"].max() <= 2018

    df = calculate_retention(df)

    climate_year, summary = (
        aggregate_results(df)
    )

    df.to_csv(
        OUTPUT_DIR / "field_results.csv",
        index=False,
    )

    climate_year.to_csv(
        OUTPUT_DIR / "climate_year_results.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "climate_summary.csv",
        index=False,
    )

    generate_figures(summary)

    print("\n" + "=" * 90)
    print("REFERENCE IRRIGATION RESULTS")
    print("=" * 90)

    print(
        summary.round(3).to_string(
            index=False
        )
    )

    print("\n" + "=" * 90)
    print("NIAMEY: IRRIGATION AND YIELD RETENTION")
    print("=" * 90)

    niamey = summary.loc[
        summary["Climate"] == "Niamey",
        [
            "SMT",
            "Mean_yield",
            "Mean_irrigation",
            "Mean_yield_retention",
            "Mean_irrigation_applied",
            "Mean_irrigation_saving",
        ],
    ]

    print(
        niamey.round(3).to_string(
            index=False
        )
    )

    print("\n" + "=" * 90)
    print("CONFIGURATIONS RETAINING AT LEAST 98% MEAN YIELD")
    print("=" * 90)

    efficient = summary.loc[
        summary["Mean_yield_retention"] >= 98
    ].sort_values(
        ["Climate", "Mean_irrigation"]
    )

    print(
        efficient[
            [
                "Climate",
                "SMT",
                "Mean_yield_retention",
                "Minimum_year_retention",
                "Mean_irrigation_applied",
                "Mean_irrigation_saving",
            ]
        ].round(3).to_string(index=False)
    )

    print("\n" + "=" * 90)
    print("FINAL INTEGRITY")
    print("=" * 90)

    print("Completed simulations:", len(df))
    print("Expected simulations:", expected)
    print("Duplicate records: 0")
    print("Protected test years simulated: NO")
    print("PPO training performed: NO")

    print(
        "Runtime (seconds):",
        round(time.time() - start, 2),
    )

    print("\nResults saved in:", OUTPUT_DIR)

    print("\nREFERENCE IRRIGATION ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
