"""Fold-1 continuation pilot: resume R0/R1 checkpoints, no holdout access."""
import argparse
import json
import time
from pathlib import Path
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from run_ppo_action_space_pilot import (CLIMATES, TRAIN, VALID, REWARD, HP,
    make_env, evaluate, save_checkpoint, configure_reward, get_reward_configuration)

BASE = Path('results/multiclimate_extension')
ABL = BASE / 'ppo_reward_ablation/full'
PILOT = BASE / 'ppo_action_space_pilot/full'
VARIANTS = {'R0_Original': REWARD, 'R1_NoWP': dict(REWARD, terminal_wp_weight=0.0)}
METRICS = ['Yield_retention_pct', 'Worst_field_retention_pct', 'Jain', 'Irrigation', 'Budget_use_pct']
START = 16384


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = BASE / 'ppo_extended_horizon' / ('smoke' if args.smoke else 'full')
    out.mkdir(parents=True, exist_ok=True)
    seeds = [42] if args.smoke else [42, 43]
    horizons = [START + 1024] if args.smoke else [32768, 51200]
    years = [2004] if args.smoke else VALID
    names = ['R0_Original'] if args.smoke else list(VARIANTS)
    old = pd.read_csv(ABL / 'episodes.csv')
    cfg0 = json.loads((PILOT / 'configuration.json').read_text())
    cfg1 = json.loads((ABL / 'configuration.json').read_text())
    assert cfg0['reward'] == REWARD and cfg0['hyperparameters'] == HP
    assert cfg1['variants']['R1_NoWP'] == VARIANTS['R1_NoWP']
    assert cfg1['hyperparameters'] == HP
    for cfg in (cfg0, cfg1):
        assert cfg['train_years'] == TRAIN and cfg['validation_years'] == VALID
        assert START in cfg['horizons'] and cfg['seeds'] == [42, 43]
    config = dict(mode='Adapted', variants={n: VARIANTS[n] for n in names},
        seeds=seeds, horizons=horizons, source_horizon=START, train_years=TRAIN,
        validation_years=years, hyperparameters=HP,
        continuation='Restore policy and optimizer; fresh environment and RNG initialization; not uninterrupted training')
    (out / 'configuration.json').write_text(json.dumps(config, indent=2))
    rows = []
    start = time.perf_counter()
    try:
        for name in names:
            configure_reward(**VARIANTS[name])
            assert get_reward_configuration() == VARIANTS[name]
            for seed in seeds:
                source = (PILOT / f'Adapted_seed{seed}_{START}.zip' if name == 'R0_Original'
                          else ABL / f'{name}_seed{seed}_{START}.zip')
                if not source.is_file():
                    raise FileNotFoundError(source)
                env = Monitor(make_env(TRAIN, 'Adapted', seed))
                try:
                    model = PPO.load(str(source), env=env, device='cpu', force_reset=True)
                    assert model.num_timesteps == START
                    print(f'Restored {source.name}: {model.num_timesteps} steps', flush=True)
                    for horizon in horizons:
                        model.learn(total_timesteps=horizon-model.num_timesteps,
                                    reset_num_timesteps=False, progress_bar=False)
                        assert model.num_timesteps == horizon
                        loaded = save_checkpoint(model, out / f'{name}_seed{seed}_{horizon}')
                        batch = evaluate(loaded, 'Adapted', seed, years, horizon)
                        for row in batch:
                            row['Variant'] = name
                        rows.extend(batch)
                        del loaded
                        pd.DataFrame(rows).to_csv(out / 'episodes_partial.csv', index=False)
                        print(f'{name} | seed {seed} | {horizon} | validation complete', flush=True)
                finally:
                    env.close()
    finally:
        configure_reward(**REWARD)
    new = pd.DataFrame(rows)
    assert len(new) == len(names)*len(seeds)*len(horizons)*len(years)*len(CLIMATES)
    new.to_csv(out / 'episodes_new.csv', index=False)
    previous = old.loc[old.Variant.isin(names) & old.Seed.isin(seeds) & old.Year.isin(years)].copy()
    df = pd.concat([previous, new], ignore_index=True)
    assert not df.duplicated(['Variant','Timesteps','Seed','Climate','Year']).any()
    df.to_csv(out / 'episodes.csv', index=False)
    climate = df.groupby(['Variant','Timesteps','Climate'], as_index=False)[METRICS].mean()
    macro = climate.groupby(['Variant','Timesteps'], as_index=False)[METRICS].mean()
    seed_summary = df.groupby(['Variant','Timesteps','Seed'], as_index=False)[METRICS].mean()
    for name, table in [('climate_summary', climate), ('macro_summary', macro), ('seed_summary', seed_summary)]:
        table.to_csv(out / (name + '.csv'), index=False)
        print('\n' + name.upper().replace('_',' ') + '\n', table.round(4).to_string(index=False))
    print(f'New validation episodes: {len(new)}; runtime: {time.perf_counter()-start:.2f} s')
    print('Checkpoint continuation; Fold 1 only; no 2019-2025 simulations.')
    print('Saved:', out)

if __name__ == '__main__':
    main()
