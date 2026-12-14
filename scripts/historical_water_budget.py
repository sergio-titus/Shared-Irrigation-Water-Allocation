
from pathlib import Path

import numpy as np
import pandas as pd


REFERENCE_PATH = (
    Path("results")
    / "multiclimate_extension"
    / "reference"
    / "development_reference_by_climate_year.csv"
)

FIELD_NAMES = ["F1", "F2", "F3", "F4"]
CLIMATES = ["Cotonou", "Niamey", "Tunis"]
DEVELOPMENT_YEARS = list(range(1984, 2019))

TOTAL_COLUMN = "Total reference irrigation (mm)"

FIELD_COLUMNS = [
    f"{field}_reference_irrigation"
    for field in FIELD_NAMES
]


def calculate_historical_budget(
    climate,
    historical_years,
    scarcity_fraction=0.40,
    estimator="median",
):
    years = sorted(set(int(y) for y in historical_years))

    if not years:
        raise ValueError("Historical years cannot be empty.")

    if any(y not in DEVELOPMENT_YEARS for y in years):
        raise ValueError(
            "Historical estimates must use development years only."
        )

    if climate not in CLIMATES:
        raise ValueError(f"Unknown climate: {climate}")

    if not 0 < scarcity_fraction <= 1:
        raise ValueError(
            "Scarcity fraction must be within (0, 1]."
        )

    if estimator not in ["mean", "median"]:
        raise ValueError(
            "Estimator must be 'mean' or 'median'."
        )

    df = pd.read_csv(REFERENCE_PATH)

    if df.duplicated(["Climate", "Year"]).any():
        raise RuntimeError(
            "Duplicate climate-year reference records."
        )

    if not df["Year"].isin(DEVELOPMENT_YEARS).all():
        raise RuntimeError(
            "Non-development years found in reference library."
        )

    data = df.loc[
        (df["Climate"] == climate)
        & (df["Year"].isin(years))
    ].copy()

    if set(data["Year"]) != set(years):
        raise RuntimeError(
            f"Incomplete historical reference data for {climate}."
        )

    columns = [TOTAL_COLUMN] + FIELD_COLUMNS
    values = data[columns].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise RuntimeError(
            "Invalid historical irrigation values."
        )

    if (values < 0).any():
        raise RuntimeError(
            "Negative historical irrigation demand."
        )

    if estimator == "median":
        estimates = data[columns].median()
    else:
        estimates = data[columns].mean()

    total_demand = float(estimates[TOTAL_COLUMN])

    field_demands = {
        field: float(
            estimates[f"{field}_reference_irrigation"]
        )
        for field in FIELD_NAMES
    }

    if total_demand <= 0:
        raise RuntimeError(
            "Historical total irrigation demand must be positive."
        )

    if any(value <= 0 for value in field_demands.values()):
        raise RuntimeError(
            "Field normalization demands must be positive."
        )

    seasonal_budget = scarcity_fraction * total_demand

    return {
        "climate": climate,
        "estimator": estimator,
        "historical_years": years,
        "historical_year_count": len(years),
        "scarcity_fraction": scarcity_fraction,
        "historical_total_irrigation": total_demand,
        "historical_field_irrigation": field_demands,
        "seasonal_budget": float(seasonal_budget),
    }


if __name__ == "__main__":

    periods = {
        "Fold 1": list(range(1984, 1998)),
        "Fold 2": list(range(1984, 2005)),
        "Fold 3": list(range(1984, 2012)),
        "Final training": DEVELOPMENT_YEARS,
    }

    rows = []

    for period, years in periods.items():

        for climate in CLIMATES:

            for fraction in [1.0, 0.6, 0.4]:

                result = calculate_historical_budget(
                    climate=climate,
                    historical_years=years,
                    scarcity_fraction=fraction,
                    estimator="median",
                )

                rows.append({
                    "Period": period,
                    "Climate": climate,
                    "First year": min(years),
                    "Last year": max(years),
                    "Historical years": len(years),
                    "Availability (%)": fraction * 100,
                    "Historical demand (mm)":
                        result["historical_total_irrigation"],
                    "Seasonal budget (mm)":
                        result["seasonal_budget"],
                })

    summary = pd.DataFrame(rows)

    print("\nHISTORICAL SEASONAL WATER BUDGETS\n")
    print(summary.round(2).to_string(index=False))

    output_dir = (
        Path("results")
        / "multiclimate_extension"
        / "historical_budget"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / "historical_budget_summary.csv"
    )

    summary.to_csv(output_path, index=False)

    print("\nConfigurations generated:", len(summary))
    print("Saved:", output_path)
    print("\nHISTORICAL BUDGET GENERATION COMPLETE")
