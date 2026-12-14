"""Stage-dependent depletion sensitivity, development years only."""
import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
from analyze_depletion_thresholds import (
    MultiClimateSharedWaterEnv, FIELD_NAMES, DAILY_SYSTEM_CAPACITY,
    MAX_FIELD_IRRIGATION, SCARCITY_FRACTION, CLIMATES, FOLDS,
    current_requests, equal_allocate, priority_allocate, allocation_to_action,
)

PROFILES = [(0.40,0.35,0.25,0.55), (0.50,0.40,0.30,0.60),
            (0.60,0.60,0.40,0.60)]
OUT = Path("results/multiclimate_extension/depletion_stage_sensitivity")
BASE = Path("results/multiclimate_extension/depletion_sensitivity/full/episodes.csv")

class StageEnv(MultiClimateSharedWaterEnv):
    def __init__(self, *args, profile, **kwargs):
        self.profile = tuple(profile)
        if len(self.profile) != 4 or not all(0 < x <= 1 for x in self.profile):
            raise ValueError("Invalid threshold profile")
        super().__init__(*args, **kwargs)

    def _get_field_request(self, model):
        if not self._is_crop_active(model):
            return 0.0
        state = model._init_cond
        stage = float(state.growth_stage)
        if stage not in (1, 2, 3, 4):
            raise RuntimeError(f"Unexpected active growth stage: {stage}")
        depletion, taw = float(state.depletion), float(state.taw)
        if taw <= 1e-9:
            return 0.0
        if depletion / taw >= self.profile[int(stage)-1]:
            return float(min(max(depletion, 0.0), MAX_FIELD_IRRIGATION))
        return 0.0

def run_episode(fold, cutoff, climate, year, profile, controller):
    assert cutoff < year <= 2018
    env = StageEnv(years=[year], climates=[climate], seed=42,
                       historical_years=list(range(1984, cutoff + 1)),
                       budget_estimator="median", profile=profile)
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
                    if profile == (0.40,) * 4:
                        assert np.isclose(env._get_field_request(model),
                                          super(StageEnv, env)._get_field_request(model))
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
                   Profile="/".join(str(round(100*x)) for x in profile), Calibration_end=cutoff,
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
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    assert np.isclose(SCARCITY_FRACTION, 0.40)
    out = OUT / ("smoke" if args.smoke else "full")
    out.mkdir(parents=True, exist_ok=True)
    folds = [(1,1997,2004,2004)] if args.smoke else FOLDS
    profiles = [(0.40,)*4] + PROFILES if args.smoke else PROFILES
    rows = []
    expected = sum(b-a+1 for _,_,a,b in folds)*3*2*len(profiles)
    start = time.perf_counter()
    for fold, cutoff, first, last in folds:
        for climate in CLIMATES:
            for year in range(first,last+1):
                for profile in profiles:
                    for controller in ("Equal", "Priority"):
                        rows.append(run_episode(fold, cutoff, climate, year, profile, controller))
                pd.DataFrame(rows).to_csv(out / "episodes_partial.csv", index=False)
                print(f"{fold} | {climate} | {year} | {len(rows)}/{expected}", flush=True)
    df = pd.DataFrame(rows)
    keys = ["Fold","Climate","Year","Controller"]
    metrics = ["Yield_retention_pct","Worst_field_retention_pct","Jain","Irrigation","Budget_use_pct","Competition_days"]
    assert len(df)==expected and not df.duplicated(keys+["Profile"]).any()
    assert (df.Year > df.Calibration_end).all() and df.Year.max()<=2018
    baseline = pd.read_csv(BASE)
    if args.smoke:
        check = df[df.Profile=="40/40/40/40"].merge(baseline[np.isclose(baseline.Threshold,.4)],on=keys,suffixes=("","_old"),validate="one_to_one")
        assert len(check)==6
        for m in metrics:
            assert np.allclose(check[m],check[m+"_old"],atol=1e-5), m
        print("D40 baseline reproduction: PASS")
    else:
        for threshold in (.4,.5,.6):
            old = baseline[np.isclose(baseline.Threshold,threshold)].copy()
            old["Profile"] = "/".join([str(round(threshold*100))]*4)
            df = pd.concat([df,old],ignore_index=True)
    base = df[df.Profile=="40/40/40/40"][keys+metrics]
    paired = df.merge(base,on=keys,suffixes=("","_D40"),validate="many_to_one")
    assert len(paired)==len(df)
    for m in metrics:
        paired["Delta_"+m]=paired[m]-paired[m+"_D40"]
    summary=df.groupby(["Climate","Controller","Profile"],as_index=False)[metrics].mean()
    macro=summary.groupby(["Controller","Profile"],as_index=False)[metrics].mean()
    df.to_csv(out/"episodes.csv",index=False)
    paired.to_csv(out/"paired_differences.csv",index=False)
    summary.to_csv(out/"climate_summary.csv",index=False)
    macro.to_csv(out/"macro_summary.csv",index=False)
    print("\nCLIMATE SUMMARY\n",summary.round(4).to_string(index=False))
    print("\nMACRO SUMMARY\n",macro.round(4).to_string(index=False))
    print(f"New episodes: {len(rows)}/{expected}; runtime {time.perf_counter()-start:.2f} s")
    print("Development-only stage sensitivity: PASS; PPO training: NO")

if __name__ == "__main__":
    main()
