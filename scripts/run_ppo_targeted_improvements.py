"""Fold-1 targeted PPO experiments; matched reward and action ablations."""
import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from run_ppo_action_space_pilot import (
    CLIMATES, TRAIN, VALID, REWARD, HP, make_env, save_checkpoint,
    configure_reward, get_reward_configuration,
)

BASE = Path('results/multiclimate_extension')
EXT = BASE / 'ppo_extended_horizon/full'
R1 = dict(REWARD, terminal_wp_weight=0.0)
VARIANTS = {
    'R3_WorstField': dict(R1, terminal_worst_weight=0.5),
    'R4_Symmetric': R1,
}
METRICS = ['Yield_retention_pct', 'Worst_field_retention_pct', 'Jain',
           'Irrigation', 'Budget_use_pct']
KEYS = ['Seed', 'Timesteps', 'Climate', 'Year']


class SymmetricActions(gym.ActionWrapper):
    """Map PPO's symmetric Box [-1,1] to physical request fractions [0,1]."""
    def __init__(self, env):
        super().__init__(env)
        assert env.action_space.shape == (4,)
        assert np.allclose(env.action_space.low, 0)
        assert np.allclose(env.action_space.high, 1)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

    def action(self, action):
        action = np.asarray(action, dtype=np.float32)
        assert action.shape == (4,) and np.isfinite(action).all()
        return ((np.clip(action, -1.0, 1.0) + 1.0) / 2.0).astype(np.float32)


def environment(years, seed, variant):
    env = make_env(years, 'Adapted', seed)
    if variant == 'R4_Symmetric':
        env = SymmetricActions(env)
    return env


def evaluate(model, variant, seed, years, horizon):
    env = environment(years, seed, variant)
    rows = []
    try:
        assert np.allclose(model.action_space.low, env.action_space.low)
        assert np.allclose(model.action_space.high, env.action_space.high)
        for climate in CLIMATES:
            for year in years:
                obs, _ = env.reset(seed=seed, options={'climate': climate, 'year': year})
                core = env.unwrapped
                used = reward_sum = 0.0
                days = 0
                while True:
                    action, _ = model.predict(obs, deterministic=True)
                    assert env.action_space.contains(action)
                    obs, reward, terminated, truncated, info = env.step(action)
                    assert not truncated and np.isfinite(obs).all() and np.isfinite(reward)
                    today = float(info['total_today'])
                    assert -1e-8 <= today <= 40 + 1e-8
                    used += today
                    reward_sum += reward
                    days += 1
                    assert days <= 366
                    if terminated:
                        break
                f = info['final_results']
                assert np.isclose(used, f['total_irrigation'], atol=1e-5)
                assert np.isclose(used + core.remaining_budget, core.seasonal_budget, atol=1e-5)
                rows.append(dict(Fold=1, Mode='Adapted', Variant=variant, Seed=seed,
                    Timesteps=horizon, Climate=climate, Year=year,
                    Yield_retention_pct=100*f['total_yield_retention'],
                    Worst_field_retention_pct=100*f['worst_retention'], Jain=f['jain'],
                    Irrigation=used, Budget_use_pct=100*used/core.seasonal_budget,
                    Reward=reward_sum))
    finally:
        env.close()
    return rows


def train_one(variant, seed, horizons, years, out, rows):
    configure_reward(**VARIANTS[variant])
    assert get_reward_configuration() == VARIANTS[variant]
    env = Monitor(environment(TRAIN, seed, variant))
    try:
        if variant == 'R4_Symmetric':
            wrapper = env.env
            for x, y in [(-1., 0.), (0., .5), (1., 1.)]:
                assert np.allclose(wrapper.action(np.full(4, x)), y)
        model = PPO('MlpPolicy', env, seed=seed, device='cpu', verbose=0, **HP)
        for horizon in horizons:
            # Match R1's checkpoint restart at 16,384, not at 32,768.
            if model.num_timesteps == 16384:
                source = out / f'{variant}_seed{seed}_16384.zip'
                env.close()
                env = Monitor(environment(TRAIN, seed, variant))
                model = PPO.load(str(source), env=env, device='cpu', force_reset=True)
                assert model.num_timesteps == 16384
            model.learn(total_timesteps=horizon-model.num_timesteps,
                        reset_num_timesteps=False, progress_bar=False)
            assert model.num_timesteps == horizon
            loaded = save_checkpoint(model, out / f'{variant}_seed{seed}_{horizon}')
            rows.extend(evaluate(loaded, variant, seed, years, horizon))
            del loaded
            pd.DataFrame(rows).to_csv(out/'episodes_partial.csv', index=False)
            print(f'{variant} | seed {seed} | {horizon} | validation complete', flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--variant', choices=['both', *VARIANTS], default='both')
    args = parser.parse_args()
    torch.set_num_threads(1)
    names = list(VARIANTS) if args.variant == 'both' else [args.variant]
    seeds = [42] if args.smoke else [42, 43]
    horizons = [1024] if args.smoke else [8192, 16384, 32768, 51200]
    years = [2004] if args.smoke else VALID
    out = BASE/'ppo_targeted_improvements'/('smoke' if args.smoke else 'full')/args.variant
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((EXT/'configuration.json').read_text())
    assert cfg['variants']['R1_NoWP'] == R1 and cfg['hyperparameters'] == HP
    assert cfg['train_years'] == TRAIN and cfg['validation_years'] == VALID
    assert cfg['seeds'] == [42,43] and cfg['source_horizon'] == 16384
    assert cfg['horizons'] == [32768,51200]
    (out/'configuration.json').write_text(json.dumps(dict(mode='Adapted',
        variants={n: VARIANTS[n] for n in names}, seeds=seeds, horizons=horizons,
        train_years=TRAIN, validation_years=years, hyperparameters=HP,
        action_spaces={'R3_WorstField':'[0,1] unchanged', 'R4_Symmetric':'[-1,1] affine mapping'},
        restart_at=16384, baseline='R1_NoWP from extended horizon'), indent=2))
    rows = []
    start = time.perf_counter()
    try:
        for variant in names:
            for seed in seeds:
                train_one(variant, seed, horizons, years, out, rows)
    finally:
        configure_reward(**REWARD)
    new = pd.DataFrame(rows)
    assert len(new) == len(names)*len(seeds)*len(horizons)*len(years)*len(CLIMATES)
    new.to_csv(out/'episodes_new.csv', index=False)
    df = new.copy()
    if not args.smoke:
        old = pd.read_csv(EXT/'episodes.csv')
        old = old.loc[(old.Variant == 'R1_NoWP') & old.Timesteps.isin(horizons)].copy()
        assert len(old) == len(seeds)*len(horizons)*len(years)*len(CLIMATES)
        paired = new.merge(old[KEYS+METRICS], on=KEYS, suffixes=('', '_R1'), validate='many_to_one')
        assert len(paired) == len(new)
        for m in METRICS:
            paired['Delta_'+m] = paired[m]-paired[m+'_R1']
        paired.to_csv(out/'paired_differences.csv', index=False)
        df = pd.concat([old,new], ignore_index=True)
    assert not df.duplicated(['Variant']+KEYS).any()
    df.to_csv(out/'episodes.csv', index=False)
    climate = df.groupby(['Variant','Timesteps','Climate'], as_index=False)[METRICS].mean()
    macro = climate.groupby(['Variant','Timesteps'], as_index=False)[METRICS].mean()
    seed_summary = df.groupby(['Variant','Timesteps','Seed'], as_index=False)[METRICS].mean()
    for name, table in [('climate_summary',climate),('macro_summary',macro),('seed_summary',seed_summary)]:
        table.to_csv(out/(name+'.csv'), index=False)
        print('\n'+name.upper().replace('_',' ')+'\n',table.round(4).to_string(index=False))
    print(f'New validation episodes: {len(new)}; runtime: {time.perf_counter()-start:.2f} s')
    print('Fold 1 only; no holdout simulation; raw rewards not compared across variants.')
    print('Saved:',out)


if __name__ == '__main__':
    main()
