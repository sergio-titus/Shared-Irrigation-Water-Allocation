"""Fold-1 PPO action-space pilot; original reward, no final-test access."""
import argparse
import json
from pathlib import Path
import time
import sys
import zipfile

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from revised_ppo_environment import RevisedPPOEnv
from multiclimate_optimization_core import configure_reward, get_reward_configuration

CLIMATES = ['Cotonou', 'Niamey', 'Tunis']
TRAIN = list(range(1984, 1998))
VALID = list(range(1998, 2005))
REWARD = dict(daily_stress_weight=0.0049575737779768,
              terminal_yield_weight=1.0,
              terminal_jain_weight=0.1489025972983975,
              terminal_wp_weight=0.1501306929871174,
              terminal_loss_weight=0.5952617301954728,
              terminal_worst_weight=0.0)
HP = dict(learning_rate=0.0002512430479863, n_steps=1024,
          batch_size=64, n_epochs=10, gamma=0.999, gae_lambda=0.95,
          clip_range=0.20, ent_coef=0.005, vf_coef=0.5,
          max_grad_norm=0.5, policy_kwargs={'net_arch': [128, 128]})


def make_env(years, mode, seed):
    return RevisedPPOEnv(years=years, climates=CLIMATES,
                         historical_years=TRAIN, budget_estimator='median',
                         mode=mode, seed=seed)


def evaluate(model, mode, seed, years, steps):
    env = make_env(years, mode, seed)
    rows = []
    try:
        for climate in CLIMATES:
            for year in years:
                obs, _ = env.reset(seed=seed, options={'climate': climate, 'year': year})
                reward_sum = 0.0
                used = 0.0
                day = 0
                while True:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    assert np.isfinite(obs).all() and np.isfinite(reward)
                    assert not truncated
                    today = float(info['total_today'])
                    assert -1e-8 <= today <= 40 + 1e-8
                    used += today
                    reward_sum += reward
                    day += 1
                    assert day <= 366
                    if terminated:
                        break
                f = info['final_results']
                assert np.isclose(used, f['total_irrigation'], atol=1e-5)
                assert np.isclose(used + env.remaining_budget, env.seasonal_budget, atol=1e-5)
                rows.append(dict(Fold=1, Mode=mode, Seed=seed, Timesteps=steps,
                                 Climate=climate, Year=year,
                                 Yield_retention_pct=100*f['total_yield_retention'],
                                 Worst_field_retention_pct=100*f['worst_retention'],
                                 Jain=f['jain'], Irrigation=used,
                                 Budget_use_pct=100*used/env.seasonal_budget,
                                 Reward=reward_sum))
    finally:
        env.close()
    return rows


def save_checkpoint(model, path):
    # SB3 collects optional legacy Gym metadata during serialization.
    # Ignore a versionless Gym module only for this metadata/save operation.
    legacy = sys.modules.get("gym")
    if legacy is None:
        try:
            import gym as legacy
        except ImportError:
            legacy = None
    malformed = legacy is not None and not hasattr(legacy, "__version__")
    if malformed:
        print(f"Checkpoint metadata: ignoring versionless gym module; "
              f"file={getattr(legacy, '__file__', None)!r}; "
              f"spec={getattr(legacy, '__spec__', None)!r}", flush=True)
        sys.modules["gym"] = None
    try:
        model.save(str(path))
    finally:
        if malformed:
            sys.modules["gym"] = legacy
    archive = path.with_suffix(".zip")
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None, "Corrupt checkpoint archive"
        assert "system_info.txt" in z.namelist()
    loaded = PPO.load(str(archive), device="cpu")
    original = model.policy.state_dict()
    restored = loaded.policy.state_dict()
    assert original.keys() == restored.keys()
    assert all(torch.equal(original[k], restored[k]) for k in original)
    print(f"Checkpoint save/reload verification: PASS ({archive.name})", flush=True)
    return loaded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    configure_reward(**REWARD)
    assert get_reward_configuration() == REWARD
    modes = ['Flexible'] if args.smoke else ['D40', 'Adapted', 'Flexible']
    seeds = [42] if args.smoke else [42, 43]
    horizons = [1024] if args.smoke else [8192, 16384]
    years = [2004] if args.smoke else VALID
    out = Path('results/multiclimate_extension/ppo_action_space_pilot') / ('smoke' if args.smoke else 'full')
    out.mkdir(parents=True, exist_ok=True)
    config = dict(modes=modes, seeds=seeds, horizons=horizons, train_years=TRAIN,
                  validation_years=years, reward=REWARD, hyperparameters=HP)
    (out/'configuration.json').write_text(json.dumps(config, indent=2))
    rows = []
    start = time.perf_counter()
    for mode in modes:
        for seed in seeds:
            env = Monitor(make_env(TRAIN, mode, seed))
            try:
                model = PPO('MlpPolicy', env, seed=seed, device='cpu', verbose=0, **HP)
                for horizon in horizons:
                    model.learn(total_timesteps=horizon-model.num_timesteps,
                                reset_num_timesteps=False, progress_bar=False)
                    assert model.num_timesteps == horizon
                    loaded = save_checkpoint(model, out/f'{mode}_seed{seed}_{horizon}')
                    rows.extend(evaluate(loaded, mode, seed, years, horizon))
                    del loaded
                    pd.DataFrame(rows).to_csv(out/'episodes_partial.csv', index=False)
                    print(f'{mode} | seed {seed} | {horizon} steps | validation complete', flush=True)
            finally:
                env.close()
    df = pd.DataFrame(rows)
    assert len(df) == len(modes)*len(seeds)*len(horizons)*len(years)*len(CLIMATES)
    assert not df.duplicated(['Mode','Seed','Timesteps','Climate','Year']).any()
    df.to_csv(out/'episodes.csv', index=False)
    metrics = ['Yield_retention_pct','Worst_field_retention_pct','Jain','Irrigation','Budget_use_pct','Reward']
    climate = df.groupby(['Mode','Timesteps','Climate'], as_index=False)[metrics].mean()
    macro = climate.groupby(['Mode','Timesteps'], as_index=False)[metrics].mean()
    climate.to_csv(out/'climate_summary.csv', index=False)
    macro.to_csv(out/'macro_summary.csv', index=False)
    print('\nCLIMATE SUMMARY\n', climate.round(4).to_string(index=False))
    print('\nMACRO SUMMARY\n', macro.round(4).to_string(index=False))
    print(f'Completed validation episodes: {len(df)}; runtime: {time.perf_counter()-start:.2f} s')
    print('Fold 1 only; original reward; no 2019-2025 simulations.')
    print('Saved:', out)

if __name__ == '__main__':
    main()
