"""Development-only comparison of two non-learning flexible schedulers."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from revised_ppo_environment import RevisedPPOEnv
from multiclimate_optimization_core import FIELD_NAMES, DAILY_SYSTEM_CAPACITY, SCARCITY_FRACTION
from analyze_depletion_thresholds import (
    CLIMATES, FOLDS, current_requests, priority_allocate, allocation_to_action,
)

OUT = Path('results/multiclimate_extension/budget_aware_comparison')
CONTROLLERS = ['Flexible-Greedy', 'BAA']


def schedule(env, controller):
    requests = current_requests(env)
    available = min(DAILY_SYSTEM_CAPACITY, env.remaining_budget)
    if controller == 'Flexible-Greedy':
        return requests, priority_allocate(env, requests, available), available

    # Fixed, exploratory heuristic. No realized seasonal reference is used.
    days_left = max(184 - env.step_count, 1)
    time_fraction = days_left / 184
    budget_fraction = env.remaining_budget / env.seasonal_budget
    pressure = 1 - budget_fraction / time_fraction
    threshold = float(np.clip(0.40 + 0.20 * pressure, 0.25, 0.65))
    quota = min(available, 2.0 * env.remaining_budget / days_left)
    eligible = {}
    scores = {}
    for field in FIELD_NAMES:
        eligible[field] = 0.0
        scores[field] = 0.0
        if requests[field] <= 1e-9:
            continue
        state = env.models[field]._init_cond
        ratio = float(state.depletion) / float(state.taw)
        stage = int(state.growth_stage)
        # Stage 3 receives a modest priority bonus; the exact profile is heuristic.
        trigger = max(0.20, threshold - (0.10 if stage == 3 else 0.0))
        if ratio >= trigger:
            eligible[field] = requests[field]
            scores[field] = ratio * (1.25 if stage == 3 else 1.0)
    allocation = dict.fromkeys(FIELD_NAMES, 0.0)
    remaining = quota
    for field in sorted(FIELD_NAMES, key=lambda f: scores[f], reverse=True):
        amount = min(eligible[field], max(remaining, 0.0))
        allocation[field] = amount
        remaining -= amount
    return requests, allocation, quota


def run_episode(fold, cutoff, climate, year, controller):
    assert cutoff < year <= 2018
    env = RevisedPPOEnv(years=[year], climates=[climate], seed=42,
                        historical_years=list(range(1984, cutoff+1)),
                        budget_estimator='median', mode='Flexible')
    try:
        obs, _ = env.reset(seed=42)
        budget = float(env.seasonal_budget)
        used = 0.0
        while True:
            requests, desired, quota = schedule(env, controller)
            action = allocation_to_action(requests, desired)
            obs, reward, terminated, truncated, info = env.step(action)
            actual = np.array([info['allocations'][f] for f in FIELD_NAMES])
            planned = np.array([desired[f] for f in FIELD_NAMES])
            assert np.allclose(actual, planned, atol=1e-5, rtol=1e-6)
            assert actual.sum() <= quota + 1e-5
            assert (actual >= -1e-8).all()
            assert obs.shape == (34,) and np.isfinite(obs).all()
            assert np.isfinite(reward)
            used += actual.sum()
            assert np.isclose(used + env.remaining_budget, budget, atol=1e-5)
            assert env.step_count <= 366
            if terminated or truncated:
                assert terminated and not truncated
                break
        final = info['final_results']
        assert np.isclose(used, final['total_irrigation'], atol=1e-5, rtol=1e-6)
        return dict(Fold=fold, Climate=climate, Year=year, Controller=controller,
                    Calibration_end=cutoff, Budget=budget, Irrigation=used,
                    Budget_use_pct=100*used/budget,
                    Yield_retention_pct=100*final['total_yield_retention'],
                    Worst_field_retention_pct=100*final['worst_retention'],
                    Jain=final['jain'], Budget_exhaustion_step=env.budget_exhaustion_step,
                    Irrigation_days=env.irrigation_days, Steps=env.step_count)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    assert np.isclose(SCARCITY_FRACTION, 0.40)
    folds = [(1,1997,2004,2004)] if args.smoke else FOLDS
    out = OUT / ('smoke' if args.smoke else 'full')
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = []
    expected = sum(last-first+1 for _,_,first,last in folds)*len(CLIMATES)*len(CONTROLLERS)
    for fold, cutoff, first, last in folds:
        for climate in CLIMATES:
            for year in range(first,last+1):
                for controller in CONTROLLERS:
                    rows.append(run_episode(fold,cutoff,climate,year,controller))
                pd.DataFrame(rows).to_csv(out/'episodes_partial.csv',index=False)
                print(f'{fold} | {climate} | {year} | {len(rows)}/{expected}',flush=True)
    df = pd.DataFrame(rows)
    assert len(df)==expected and not df.duplicated(['Climate','Year','Controller']).any()
    assert (df.Year > df.Calibration_end).all() and df.Year.max()<=2018
    metrics = ['Yield_retention_pct','Worst_field_retention_pct','Jain','Irrigation','Budget_use_pct']
    summary = df.groupby(['Climate','Controller'],as_index=False)[metrics].mean()
    macro = summary.groupby('Controller',as_index=False)[metrics].mean()
    df.to_csv(out/'episodes.csv',index=False)
    summary.to_csv(out/'climate_summary.csv',index=False)
    macro.to_csv(out/'macro_summary.csv',index=False)
    print('\nCLIMATE SUMMARY\n',summary.round(4).to_string(index=False))
    print('\nMACRO SUMMARY\n',macro.round(4).to_string(index=False))
    print(f'Completed: {len(df)}/{expected}; runtime: {time.perf_counter()-start:.2f} s')
    print('Water accounting and development-only checks: PASS')
    print('PPO training: NO')
    print('Saved:',out)


if __name__ == '__main__':
    main()
