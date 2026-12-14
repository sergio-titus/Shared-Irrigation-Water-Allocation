
from pathlib import Path
import time

import numpy as np
import pandas as pd

from revised_ppo_environment import (
    RevisedPPOEnv,
    MODES,
)

from multiclimate_optimization_core import (
    FIELD_NAMES,
    DAILY_SYSTEM_CAPACITY,
    MAX_FIELD_IRRIGATION,
)


CLIMATES = ["Cotonou", "Niamey", "Tunis"]

YEAR = 2004

HISTORICAL_YEARS = list(range(1984, 1998))

STRATEGIES = ["Zero", "Random", "Full"]

OUTPUT = Path(
    "results/multiclimate_extension/"
    "revised_ppo_validation"
)

OUTPUT.mkdir(parents=True, exist_ok=True)


def validate_episode(climate, mode, strategy):

    env = RevisedPPOEnv(
        years=[YEAR],
        climates=[climate],
        historical_years=HISTORICAL_YEARS,
        budget_estimator="median",
        seed=42,
        mode=mode,
    )

    rng = np.random.default_rng(42)

    try:

        obs, info = env.reset(seed=42)

        budget = float(env.seasonal_budget)

        used = 0.0
        cumulative_reward = 0.0
        early_irrigation = 0.0
        early_irrigation_events = 0
        steps = 0

        finished = False

        while not finished:

            requests = {}
            original_requests = {}
            admissible = {}

            for field in FIELD_NAMES:

                model = env.models[field]

                requests[field] = (
                    env._get_field_request(model)
                )

                original_requests[field] = (
                    super(
                        RevisedPPOEnv, env
                    )._get_field_request(model)
                )

                active = env._is_crop_active(model)

                if active:

                    state = model._init_cond

                    depletion = float(state.depletion)
                    taw = float(state.taw)

                    admissible[field] = (
                        min(
                            max(depletion, 0.0),
                            MAX_FIELD_IRRIGATION,
                        )
                        if taw > 1e-9
                        else 0.0
                    )

                else:

                    admissible[field] = 0.0

                assert requests[field] >= 0

                assert requests[field] <= (
                    admissible[field] + 1e-8
                )

                if mode == "D40":

                    assert np.isclose(
                        requests[field],
                        original_requests[field],
                    ), "D40 baseline mismatch."

                if mode == "Flexible":

                    assert np.isclose(
                        requests[field],
                        admissible[field],
                    ), "Flexible request mismatch."

                    assert requests[field] >= (
                        original_requests[field] - 1e-8
                    )

            if strategy == "Zero":

                action = np.zeros(
                    4, dtype=np.float32
                )

            elif strategy == "Full":

                action = np.ones(
                    4, dtype=np.float32
                )

            else:

                action = rng.uniform(
                    0.0, 1.0, size=4
                ).astype(np.float32)

            available = min(
                DAILY_SYSTEM_CAPACITY,
                env.remaining_budget,
            )

            previous_budget = env.remaining_budget

            (
                obs,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action)

            assert obs.shape == (34,)
            assert np.isfinite(obs).all()
            assert env.observation_space.contains(obs)
            assert np.isfinite(reward)

            daily = 0.0

            for field in FIELD_NAMES:

                irrigation = float(
                    info["allocations"][field]
                )

                assert irrigation >= -1e-8

                assert irrigation <= (
                    requests[field] + 1e-8
                )

                assert irrigation <= (
                    MAX_FIELD_IRRIGATION + 1e-8
                )

                daily += irrigation

                if (
                    irrigation > 1e-8
                    and original_requests[field] <= 1e-8
                ):

                    early_irrigation += irrigation
                    early_irrigation_events += 1

            assert daily <= available + 1e-8

            assert np.isclose(
                previous_budget - env.remaining_budget,
                daily,
                atol=1e-6,
            )

            used += daily
            cumulative_reward += reward

            assert env.remaining_budget >= -1e-8

            assert np.isclose(
                used + env.remaining_budget,
                budget,
                atol=1e-5,
            )

            steps += 1

            assert steps <= 366

            finished = terminated or truncated

        assert terminated and not truncated

        final = info["final_results"]

        assert final is not None

        assert np.isclose(
            final["total_irrigation"],
            used,
            atol=1e-5,
        )

        assert np.isclose(
            env.total_allocated,
            used,
            atol=1e-5,
        )

        if strategy == "Zero":
            assert np.isclose(used, 0.0)

        if mode == "D40":
            assert np.isclose(
                early_irrigation, 0.0
            )

        return {
            "Climate": climate,
            "Year": YEAR,
            "Mode": mode,
            "Strategy": strategy,
            "Steps": steps,
            "Budget": budget,
            "Irrigation": used,
            "Budget_use_pct": 100 * used / budget,
            "Yield_retention_pct":
                100 * final["total_yield_retention"],
            "Worst_field_retention_pct":
                100 * final["worst_retention"],
            "Jain": final["jain"],
            "Early_irrigation_mm":
                early_irrigation,
            "Early_irrigation_events":
                early_irrigation_events,
            "Cumulative_reward":
                cumulative_reward,
            "Passed": True,
        }

    finally:

        env.close()


def main():

    start = time.perf_counter()

    results = []

    print("=" * 90)
    print("REVISED PPO ENVIRONMENT VALIDATION")
    print("=" * 90)

    for climate in CLIMATES:

        for mode in MODES:

            for strategy in STRATEGIES:

                row = validate_episode(
                    climate,
                    mode,
                    strategy,
                )

                results.append(row)

                print(
                    f"{climate:8s} | "
                    f"{mode:8s} | "
                    f"{strategy:6s} | "
                    f"Irrigation: "
                    f"{row['Irrigation']:8.2f} | "
                    f"Early: "
                    f"{row['Early_irrigation_mm']:8.2f} | "
                    f"PASS",
                    flush=True,
                )

    df = pd.DataFrame(results)

    expected = (
        len(CLIMATES)
        * len(MODES)
        * len(STRATEGIES)
    )

    assert len(df) == expected
    assert df["Passed"].all()

    flexible = df.loc[
        df["Mode"] == "Flexible"
    ]

    assert (
        flexible["Early_irrigation_events"] > 0
    ).any(), "No early irrigation observed."

    df.to_csv(
        OUTPUT / "environment_validation.csv",
        index=False,
    )

    print("\nFULL VALIDATION RESULTS\n")

    print(df.round(4).to_string(index=False))

    print("\n" + "=" * 90)
    print("FINAL INTEGRITY")
    print("=" * 90)

    print("Completed episodes:", len(df))
    print("D40 request equivalence: PASS")
    print("Flexible action feasibility: PASS")
    print("Early irrigation capability: PASS")
    print("34-dimensional observations: PASS")
    print("Daily irrigation constraints: PASS")
    print("Seasonal water budget: PASS")
    print("AquaCrop irrigation accounting: PASS")
    print("Finite terminal rewards: PASS")
    print("PPO training performed: NO")
    print("2019-2025 simulated: NO")

    print(
        "Runtime:",
        round(time.perf_counter() - start, 2),
        "seconds",
    )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
