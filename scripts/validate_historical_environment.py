
from pathlib import Path

import numpy as np
import pandas as pd

from multiclimate_optimization_core import (
    MultiClimateSharedWaterEnv,
)

from historical_water_budget import (
    calculate_historical_budget,
)


CLIMATES = ["Cotonou", "Niamey", "Tunis"]
VALIDATION_YEARS = [1998, 2001, 2004]
HISTORICAL_YEARS = list(range(1984, 1998))

SCARCITY_FRACTION = 0.40
DAILY_CAPACITY = 40.0
FIELD_CAPACITY = 25.0

TOLERANCE = 1e-6

OUTPUT_DIR = (
    Path("results")
    / "multiclimate_extension"
    / "historical_validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def validate_episode(climate, year, strategy):

    env = MultiClimateSharedWaterEnv(
        years=[year],
        climates=[climate],
        historical_years=HISTORICAL_YEARS,
        budget_estimator="median",
        seed=42,
    )

    observation, info = env.reset(seed=42)

    historical_config = calculate_historical_budget(
        climate=climate,
        historical_years=HISTORICAL_YEARS,
        scarcity_fraction=SCARCITY_FRACTION,
        estimator="median",
    )

    expected_budget = historical_config["seasonal_budget"]

    assert np.isclose(
        env.seasonal_budget,
        expected_budget,
    ), "Incorrect initial seasonal budget."

    initial_budget = float(env.seasonal_budget)

    previous_budget = initial_budget

    total_irrigation = 0.0
    total_reward = 0.0
    maximum_daily_irrigation = 0.0
    maximum_field_irrigation = 0.0

    steps = 0
    finished = False

    rng = np.random.default_rng(42)

    while not finished:

        if strategy == "Zero":

            action = np.zeros(4, dtype=np.float32)

        elif strategy == "Full request":

            action = np.ones(4, dtype=np.float32)

        elif strategy == "Random":

            action = rng.uniform(
                0.0, 1.0, size=4
            ).astype(np.float32)

        else:

            raise ValueError(f"Unknown strategy: {strategy}")

        (
            observation,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        assert observation.shape == (34,), (
            "Incorrect observation dimensions."
        )

        assert np.isfinite(observation).all(), (
            "Non-finite observation."
        )

        assert env.observation_space.contains(observation), (
            "Observation outside valid bounds."
        )

        assert np.isfinite(reward), (
            "Non-finite reward."
        )

        allocations = np.array(
            list(info["allocations"].values()),
            dtype=float,
        )

        daily_irrigation = float(allocations.sum())

        assert np.isfinite(allocations).all(), (
            "Invalid irrigation allocation."
        )

        assert np.all(allocations >= -TOLERANCE), (
            "Negative irrigation allocation."
        )

        assert np.all(
            allocations <= FIELD_CAPACITY + TOLERANCE
        ), "Individual field capacity exceeded."

        assert daily_irrigation <= (
            DAILY_CAPACITY + TOLERANCE
        ), "Shared daily capacity exceeded."

        assert np.isclose(
            daily_irrigation,
            info["total_today"],
        ), "Daily irrigation accounting mismatch."

        for field, allocation in info["allocations"].items():

            assert allocation <= (
                info["requests"][field] + TOLERANCE
            ), f"Allocation exceeds request for {field}."

        remaining_budget = float(info["remaining_budget"])

        assert remaining_budget >= -TOLERANCE, (
            "Negative remaining seasonal budget."
        )

        assert remaining_budget <= (
            previous_budget + TOLERANCE
        ), "Seasonal budget increased unexpectedly."

        assert np.isclose(
            previous_budget - remaining_budget,
            daily_irrigation,
            atol=TOLERANCE,
        ), "Daily budget accounting mismatch."

        assert np.isclose(
            info["seasonal_budget"],
            initial_budget,
        ), "Initial seasonal budget changed."

        total_irrigation += daily_irrigation
        total_reward += reward

        maximum_daily_irrigation = max(
            maximum_daily_irrigation,
            daily_irrigation,
        )

        maximum_field_irrigation = max(
            maximum_field_irrigation,
            allocations.max(),
        )

        previous_budget = remaining_budget
        steps += 1

        finished = terminated or truncated

        assert steps <= 366, (
            "Episode exceeded expected duration."
        )

    assert not truncated, (
        "Episode ended through truncation."
    )

    assert total_irrigation <= (
        initial_budget + TOLERANCE
    ), "Seasonal irrigation budget exceeded."

    assert np.isclose(
        total_irrigation + remaining_budget,
        initial_budget,
        atol=TOLERANCE,
    ), "Final water accounting mismatch."

    assert np.isclose(
        total_irrigation,
        env.total_allocated,
        atol=TOLERANCE,
    ), "Environment allocation accounting mismatch."

    assert info["final_results"] is not None, (
        "Missing terminal simulation results."
    )

    if strategy == "Zero":

        assert np.isclose(total_irrigation, 0.0), (
            "Zero action produced irrigation."
        )

    utilization = (
        100.0 * total_irrigation / initial_budget
    )

    result = {
        "Climate": climate,
        "Year": year,
        "Strategy": strategy,
        "Steps": steps,
        "Observation dimensions": 34,
        "Reference irrigation (mm)":
            env.total_reference_irrigation,
        "Historical budget (mm)": initial_budget,
        "Allocated irrigation (mm)": total_irrigation,
        "Remaining budget (mm)": remaining_budget,
        "Budget utilization (%)": utilization,
        "Maximum daily irrigation (mm)":
            maximum_daily_irrigation,
        "Maximum field irrigation (mm)":
            maximum_field_irrigation,
        "Cumulative reward": total_reward,
        "Passed": True,
    }

    env.close()

    return result


def main():

    print("=" * 90)
    print("HISTORICAL ENVIRONMENT: FULL-SEASON VALIDATION")
    print("=" * 90)

    results = []

    strategies = [
        "Zero",
        "Full request",
        "Random",
    ]

    for climate in CLIMATES:

        print(f"\nCLIMATE: {climate}")
        print("-" * 90)

        for year in VALIDATION_YEARS:

            for strategy in strategies:

                result = validate_episode(
                    climate,
                    year,
                    strategy,
                )

                results.append(result)

                print(
                    f"{year} | "
                    f"{strategy:12s} | "
                    f"Steps: {result['Steps']:3d} | "
                    f"Budget: "
                    f"{result['Historical budget (mm)']:8.2f} | "
                    f"Used: "
                    f"{result['Allocated irrigation (mm)']:8.2f} | "
                    f"Utilization: "
                    f"{result['Budget utilization (%)']:6.2f}% | "
                    f"PASS"
                )

    df = pd.DataFrame(results)

    output_path = (
        OUTPUT_DIR
        / "full_season_validation.csv"
    )

    df.to_csv(output_path, index=False)

    assert len(df) == 27
    assert df["Passed"].all()

    print("\n" + "=" * 90)
    print("FINAL INTEGRITY")
    print("=" * 90)

    print("Full-season episodes       : 27")
    print("Three climates             : PASS")
    print("34-dimensional observation : PASS")
    print("Finite observations        : PASS")
    print("Finite rewards             : PASS")
    print("Daily shared capacity      : PASS")
    print("Individual field capacity  : PASS")
    print("Seasonal budget constraint : PASS")
    print("Allocation water accounting: PASS")
    print("Terminal simulation results: PASS")
    print("Zero-action behaviour      : PASS")
    print("PPO training performed     : NO")
    print("2019-2025 test accessed    : NO")

    print("\nSaved:", output_path)

    print("\n" + "=" * 90)
    print("HISTORICAL ENVIRONMENT VALIDATION COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()
