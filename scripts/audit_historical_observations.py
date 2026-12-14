
from pathlib import Path

import numpy as np
import pandas as pd

from multiclimate_optimization_core import (
    MultiClimateSharedWaterEnv,
    FIELD_NAMES,
)


CLIMATES = ["Cotonou", "Niamey", "Tunis"]

YEAR = 2004

HISTORICAL_YEARS = list(range(1984, 1998))

STATE_ATTRIBUTES = [
    "depletion",
    "taw",
    "growth_stage",
    "canopy_cover",
    "gdd_cum",
    "yield_form",
    "tr_ratio",
    "irr_cum",
]

FIELD_FEATURES = [
    "Depletion ratio",
    "Growth stage",
    "Canopy cover",
    "Growing degree days",
    "Yield formation",
    "Transpiration ratio",
    "Irrigation progress",
]

GLOBAL_FEATURES = [
    "Remaining budget",
    "Remaining time",
    "Budget pacing",
    "Climate indicator 1",
    "Climate indicator 2",
    "Climate indicator 3",
]

FEATURE_NAMES = [
    f"{field} - {feature}"
    for field in FIELD_NAMES
    for feature in FIELD_FEATURES
] + GLOBAL_FEATURES

OUTPUT_DIR = (
    Path("results")
    / "multiclimate_extension"
    / "observation_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def audit_climate(climate):

    env = MultiClimateSharedWaterEnv(
        years=[YEAR],
        climates=[climate],
        historical_years=HISTORICAL_YEARS,
        budget_estimator="median",
        seed=42,
    )

    try:

        observation, info = env.reset(seed=42)

        observations = [observation.copy()]
        attribute_records = []
        state_records = []
        water_records = []

        allocated = {
            field: 0.0
            for field in FIELD_NAMES
        }

        finished = False
        step = 0

        rng = np.random.default_rng(42)

        while not finished:

            for field in FIELD_NAMES:

                model = env.models[field]

                state = model._init_cond

                active = env._is_crop_active(model)

                record = {
                    "Climate": climate,
                    "Year": YEAR,
                    "Step": step,
                    "Field": field,
                    "Active": active,
                }

                for attribute in STATE_ATTRIBUTES:

                    exists = hasattr(state, attribute)

                    attribute_records.append({
                        "Climate": climate,
                        "Year": YEAR,
                        "Step": step,
                        "Field": field,
                        "Attribute": attribute,
                        "Exists": exists,
                        "Active": active,
                    })

                    value = getattr(
                        state,
                        attribute,
                        None,
                    )

                    record[attribute] = value

                state_records.append(record)

            action = rng.uniform(
                0.0,
                1.0,
                size=4,
            ).astype(np.float32)

            (
                observation,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action)

            observations.append(
                observation.copy()
            )

            for field in FIELD_NAMES:

                allocated[field] += float(
                    info["allocations"][field]
                )

            step += 1

            finished = terminated or truncated

            assert step <= 366

        assert terminated
        assert not truncated

        final = info["final_results"]

        for field in FIELD_NAMES:

            controller_irrigation = allocated[field]

            aquacrop_irrigation = float(
                final["irrigations"][field]
            )

            difference = (
                controller_irrigation
                - aquacrop_irrigation
            )

            water_records.append({
                "Climate": climate,
                "Year": YEAR,
                "Field": field,
                "Allocated irrigation (mm)":
                    controller_irrigation,
                "AquaCrop irrigation (mm)":
                    aquacrop_irrigation,
                "Difference (mm)": difference,
                "Absolute difference (mm)":
                    abs(difference),
                "Water accounting match":
                    np.isclose(
                        controller_irrigation,
                        aquacrop_irrigation,
                        atol=1e-5,
                        rtol=1e-6,
                    ),
            })

        obs = np.asarray(
            observations,
            dtype=float,
        )

        assert obs.shape[1] == 34

        feature_records = []

        for index, name in enumerate(FEATURE_NAMES):

            values = obs[:, index]

            feature_records.append({
                "Climate": climate,
                "Year": YEAR,
                "Feature index": index,
                "Feature": name,
                "Minimum": values.min(),
                "Maximum": values.max(),
                "Mean": values.mean(),
                "Std": values.std(),
                "Unique values":
                    len(np.unique(values)),
                "Constant":
                    bool(np.ptp(values) <= 1e-9),
            })

        print(f"\n{climate}: completed {step} days")

        return (
            attribute_records,
            state_records,
            feature_records,
            water_records,
        )

    finally:

        env.close()


def main():

    all_attributes = []
    all_states = []
    all_features = []
    all_water = []

    print("=" * 90)
    print("AQUACROP OBSERVATION AND WATER ACCOUNTING AUDIT")
    print("=" * 90)

    for climate in CLIMATES:

        attributes, states, features, water = (
            audit_climate(climate)
        )

        all_attributes.extend(attributes)
        all_states.extend(states)
        all_features.extend(features)
        all_water.extend(water)

    attributes_df = pd.DataFrame(all_attributes)

    states_df = pd.DataFrame(all_states)

    features_df = pd.DataFrame(all_features)

    water_df = pd.DataFrame(all_water)

    active_attributes = attributes_df.loc[
        attributes_df["Active"]
    ]

    attribute_summary = (
        active_attributes
        .groupby("Attribute")["Exists"]
        .agg(
            Checks="count",
            Available="sum",
        )
    )

    attribute_summary["Missing"] = (
        attribute_summary["Checks"]
        - attribute_summary["Available"]
    )

    print("\n" + "=" * 90)
    print("1. AQUACROP STATE ATTRIBUTE AVAILABILITY")
    print("=" * 90)

    print(attribute_summary.to_string())

    print("\n" + "=" * 90)
    print("2. OBSERVATION FEATURE STATISTICS")
    print("=" * 90)

    print(
        features_df.round(6).to_string(
            index=False
        )
    )

    print("\n" + "=" * 90)
    print("3. CONSTANT FIELD OBSERVATION FEATURES")
    print("=" * 90)

    constant_features = features_df.loc[
        features_df["Constant"]
        & (features_df["Feature index"] < 28)
    ]

    if constant_features.empty:

        print("No constant field features detected.")

    else:

        print(
            constant_features[
                [
                    "Climate",
                    "Feature",
                    "Minimum",
                    "Maximum",
                ]
            ].to_string(index=False)
        )

    print("\n" + "=" * 90)
    print("4. ACTUAL IRRIGATION WATER ACCOUNTING")
    print("=" * 90)

    print(
        water_df.round(8).to_string(
            index=False
        )
    )

    attributes_df.to_csv(
        OUTPUT_DIR / "attribute_availability.csv",
        index=False,
    )

    attribute_summary.to_csv(
        OUTPUT_DIR / "attribute_summary.csv"
    )

    states_df.to_csv(
        OUTPUT_DIR / "daily_aquacrop_states.csv",
        index=False,
    )

    features_df.to_csv(
        OUTPUT_DIR / "observation_statistics.csv",
        index=False,
    )

    water_df.to_csv(
        OUTPUT_DIR / "actual_water_accounting.csv",
        index=False,
    )

    print("\n" + "=" * 90)
    print("FINAL AUDIT SUMMARY")
    print("=" * 90)

    print(
        "Missing state attributes:",
        int(attribute_summary["Missing"].sum())
    )

    print(
        "Constant field features:",
        len(constant_features)
    )

    print(
        "Maximum irrigation discrepancy (mm):",
        water_df["Absolute difference (mm)"].max()
    )

    print(
        "All field irrigation accounting matches:",
        bool(
            water_df["Water accounting match"].all()
        )
    )

    print("PPO training performed: NO")
    print("Final test accessed by audit: NO")

    print("\nResults saved in:", OUTPUT_DIR)

    print("\nOBSERVATION AUDIT COMPLETE")


if __name__ == "__main__":
    main()
