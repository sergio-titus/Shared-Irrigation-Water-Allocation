"""Development-only sensitivity of the shared irrigation request threshold."""
from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd
from multiclimate_optimization_core import (
    MultiClimateSharedWaterEnv, FIELD_NAMES, DAILY_SYSTEM_CAPACITY,
    MAX_FIELD_IRRIGATION, SCARCITY_FRACTION,
)

# The following four functions are copied from evaluate_all_controllers.py.
def current_requests(
    env,
):

    return {
        field_name:
            float(
                env._get_field_request(
                    env.models[
                        field_name
                    ]
                )
            )
        for field_name
        in FIELD_NAMES
    }

def equal_allocate(
    requests,
    available_today,
):

    allocation = {
        field:
            0.0
        for field
        in FIELD_NAMES
    }

    active = [
        field
        for field
        in FIELD_NAMES
        if (
            requests[
                field
            ]
            > 1e-9
        )
    ]

    remaining = float(
        available_today
    )

    while (
        active
        and remaining > 1e-9
    ):

        share = (
            remaining
            / len(
                active
            )
        )

        next_active = []

        amount_used = 0.0

        for field in active:

            unmet = (
                requests[
                    field
                ]
                - allocation[
                    field
                ]
            )

            amount = min(
                share,
                unmet,
            )

            allocation[
                field
            ] += amount

            remaining -= amount

            amount_used += amount

            if (
                requests[
                    field
                ]
                - allocation[
                    field
                ]
                > 1e-9
            ):

                next_active.append(
                    field
                )

        if amount_used <= 1e-9:

            break

        active = next_active

    return allocation

def priority_allocate(
    env,
    requests,
    available_today,
):

    priorities = {}

    for field in FIELD_NAMES:

        if (
            requests[
                field
            ]
            <= 1e-9
        ):

            priorities[
                field
            ] = -np.inf

            continue

        model = env.models[
            field
        ]

        state = (
            model._init_cond
        )

        depletion = float(
            getattr(
                state,
                "depletion",
                0.0,
            )
        )

        taw = float(
            getattr(
                state,
                "taw",
                0.0,
            )
        )

        if taw > 1e-9:

            depletion_ratio = (
                depletion
                / taw
            )

        else:

            depletion_ratio = 0.0

        priorities[
            field
        ] = float(
            depletion_ratio
        )

    ranked_fields = sorted(
        FIELD_NAMES,
        key=lambda field:
            priorities[
                field
            ],
        reverse=True,
    )

    allocation = {
        field:
            0.0
        for field
        in FIELD_NAMES
    }

    remaining = float(
        available_today
    )

    for field in ranked_fields:

        if remaining <= 1e-9:

            break

        request = float(
            requests[
                field
            ]
        )

        if request <= 1e-9:

            continue

        amount = min(
            request,
            remaining,
        )

        allocation[
            field
        ] = float(
            amount
        )

        remaining -= amount

    return allocation

def allocation_to_action(
    requests,
    allocations,
):

    action = np.zeros(
        4,
        dtype=np.float32,
    )

    for i, field in enumerate(
        FIELD_NAMES
    ):

        request = float(
            requests[
                field
            ]
        )

        allocation = float(
            allocations[
                field
            ]
        )

        if (
            allocation
            > request
            + 1e-8
        ):

            raise RuntimeError(
                f"Allocation exceeds request for "
                f"{field}."
            )

        if request > 1e-12:

            action[
                i
            ] = float(
                np.clip(
                    allocation
                    / request,
                    0.0,
                    1.0,
                )
            )

    return action

CLIMATES = ["Cotonou", "Niamey", "Tunis"]
FOLDS = [(1, 1997, 1998, 2004), (2, 2004, 2005, 2011),
         (3, 2011, 2012, 2018)]
THRESHOLDS = [0.20, 0.30, 0.40, 0.50, 0.60]
OUT = Path("results/multiclimate_extension/depletion_sensitivity")


class ThresholdEnv(MultiClimateSharedWaterEnv):
    def __init__(self, *args, threshold, **kwargs):
        self.threshold = float(threshold)
        if not 0 < self.threshold <= 1:
            raise ValueError("Invalid depletion threshold")
        super().__init__(*args, **kwargs)

    def _get_field_request(self, model):
        # Original request mechanism, with only the trigger changed.
        if not self._is_crop_active(model):
            return 0.0
        state = model._init_cond
        depletion = float(state.depletion)
        taw = float(state.taw)
        if taw <= 1e-9:
            return 0.0
        if depletion / taw >= self.threshold:
            return float(min(max(depletion, 0.0), MAX_FIELD_IRRIGATION))
        return 0.0


def run_episode(fold, cutoff, climate, year, threshold, controller):
    assert cutoff < year <= 2018
    env = ThresholdEnv(years=[year], climates=[climate], seed=42,
                       historical_years=list(range(1984, cutoff + 1)),
                       budget_estimator="median", threshold=threshold)
    try:
        obs, _ = env.reset(seed=42)
        budget = float(env.seasonal_budget)
        used = 0.0
        stage_counts = {}
        while True:
            for model in env.models.values():
                if env._is_crop_active(model):
                    stage = float(model._init_cond.growth_stage)
                    stage_counts[stage] = stage_counts.get(stage, 0) + 1
                    # Verify exact equivalence at the original trigger.
                    if threshold == 0.40:
                        assert np.isclose(env._get_field_request(model),
                                          super(ThresholdEnv, env)._get_field_request(model))
            requests = current_requests(env)
            available = min(DAILY_SYSTEM_CAPACITY, env.remaining_budget)
            if controller == "Equal":
                desired = equal_allocate(requests, available)
            else:
                desired = priority_allocate(env, requests, available)
            action = allocation_to_action(requests, desired)
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == (34,) and np.isfinite(obs).all()
            actual = np.array([info["allocations"][f] for f in FIELD_NAMES])
            planned = np.array([desired[f] for f in FIELD_NAMES])
            assert np.allclose(actual, planned, atol=1e-5, rtol=1e-6)
            assert actual.sum() <= available + 1e-6
            assert (actual >= -1e-8).all()
            used += actual.sum()
            assert np.isclose(used + env.remaining_budget, budget, atol=1e-5)
            assert env.step_count <= 366
            if terminated or truncated:
                assert terminated and not truncated
                break
        final = info["final_results"]
        assert final is not None
        assert np.isclose(used, final["total_irrigation"], atol=1e-5, rtol=1e-6)
        assert np.isclose(used, env.total_allocated, atol=1e-5)
        row = dict(Fold=fold, Climate=climate, Year=year, Controller=controller,
                   Threshold=threshold, Calibration_end=cutoff,
                   Budget=budget, Irrigation=used, Budget_use_pct=100*used/budget,
                   Reference_irrigation=env.total_reference_irrigation,
                   Mean_yield=final["total_yield"]/len(FIELD_NAMES),
                   Yield_retention_pct=100*final["total_yield_retention"],
                   Mean_field_retention_pct=100*final["mean_retention"],
                   Worst_field_retention_pct=100*final["worst_retention"],
                   Jain=final["jain"], Request_days=env.request_days,
                   Competition_days=env.competition_days,
                   Irrigation_days=env.irrigation_days,
                   Budget_exhaustion_step=env.budget_exhaustion_step,
                   Steps=env.step_count)
        for f in FIELD_NAMES:
            row[f+"_retention_pct"] = 100*final["retentions"][f]
            row[f+"_irrigation"] = final["irrigations"][f]
        for stage, count in stage_counts.items():
            row[f"Stage_{stage:g}_days"] = count
        return row
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="One year per climate, 40% trigger only")
    args = parser.parse_args()
    assert np.isclose(SCARCITY_FRACTION, 0.40), "Expected original 40% water availability"
    out = OUT / ("smoke" if args.smoke else "full")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    start = time.perf_counter()
    folds = [(1, 1997, 2004, 2004)] if args.smoke else FOLDS
    thresholds = [0.40] if args.smoke else THRESHOLDS
    expected = sum(last-first+1 for _, _, first,last in folds)*len(CLIMATES)*len(thresholds)*2
    print(f"Expected episodes: {expected}", flush=True)
    for fold, cutoff, first, last in folds:
        for climate in CLIMATES:
            for year in range(first, last+1):
                for threshold in thresholds:
                    for controller in ["Equal", "Priority"]:
                        rows.append(run_episode(fold, cutoff, climate, year, threshold, controller))
                pd.DataFrame(rows).to_csv(out / "episodes_partial.csv", index=False)
                print(f"Fold {fold} | {climate} | {year} | {len(rows)}/{expected}", flush=True)
    df = pd.DataFrame(rows)
    keys = ["Fold", "Climate", "Year", "Controller"]
    assert len(df) == expected and not df.duplicated(keys+["Threshold"]).any()
    assert (df.Year > df.Calibration_end).all() and df.Year.max() <= 2018
    assert df.groupby(["Fold", "Climate"]).Budget.nunique().eq(1).all()
    metrics = ["Yield_retention_pct", "Worst_field_retention_pct", "Jain", "Irrigation", "Budget_use_pct", "Competition_days"]
    base = df.loc[np.isclose(df.Threshold, 0.40), keys+metrics]
    paired = df.merge(base, on=keys, suffixes=("", "_D40"), validate="many_to_one")
    for metric in metrics:
        paired["Delta_"+metric] = paired[metric] - paired[metric+"_D40"]
    summary = df.groupby(["Climate", "Controller", "Threshold"], as_index=False)[metrics].mean()
    delta = paired.groupby(["Climate", "Controller", "Threshold"], as_index=False)[["Delta_"+m for m in metrics]].mean()
    df.to_csv(out / "episodes.csv", index=False)
    summary.to_csv(out / "climate_summary.csv", index=False)
    paired.to_csv(out / "paired_differences.csv", index=False)
    delta.to_csv(out / "paired_summary.csv", index=False)
    print("\nCLIMATE SUMMARY\n", summary.round(4).to_string(index=False))
    print("\nPAIRED DIFFERENCES VS D40\n", delta.round(4).to_string(index=False))
    stages = [c for c in df if c.startswith("Stage_")]
    print("\nACTIVE GROWTH STAGE COUNTS\n", df[stages].sum().to_string())
    print(f"\nCompleted episodes: {len(df)} / {expected}")
    print(f"Runtime: {time.perf_counter()-start:.2f} s")
    print("Development-only threshold sensitivity: PASS")
    print("PPO training: NO")
    print("Saved:", out)


if __name__ == "__main__":
    main()
