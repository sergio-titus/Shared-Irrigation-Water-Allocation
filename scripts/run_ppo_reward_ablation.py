"""Fold-1 reward ablation, using the validated PPO pilot helpers."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from run_ppo_action_space_pilot import (
    CLIMATES, TRAIN, VALID, REWARD, HP, make_env, evaluate,
    save_checkpoint, configure_reward, get_reward_configuration,
)

BASE = Path('results/multiclimate_extension')
MODE = 'Adapted'
VARIANTS = {
    'R1_NoWP': dict(REWARD, terminal_wp_weight=0.0),
    'R2_NoStress': dict(REWARD, daily_stress_weight=0.0),
}
METRICS = ['Yield_retention_pct', 'Worst_field_retention_pct',
           'Jain', 'Irrigation', 'Budget_use_pct']
KEYS = ['Seed', 'Timesteps', 'Climate', 'Year']


def conventional_comparison():
    constant = pd.read_csv(BASE/'depletion_sensitivity/full/episodes.csv')
    stage = pd.read_csv(BASE/'depletion_stage_sensitivity/full/episodes.csv')
    baa = pd.read_csv(BASE/'budget_aware_comparison/full/episodes.csv')
    frames = []
    for threshold in [0.4, 0.6]:
        data = constant.loc[np.isclose(constant.Threshold, threshold)].copy()
        data['Controller'] += f'-D{int(threshold*100)}'
        frames.append(data)
    profiles = {'Cotonou':'50/50/50/50', 'Niamey':'40/35/25/55', 'Tunis':'60/60/60/60'}
    data = stage.loc[stage.Profile == stage.Climate.map(profiles)].copy()
    data['Controller'] += '-Adapted'
    frames.extend([data, baa])
    data = pd.concat(frames, ignore_index=True)
    data = data.loc[(data.Fold == 1) & data.Year.isin(VALID)].copy()
    assert len(data) == 8*len(CLIMATES)*len(VALID)
    assert not data.duplicated(['Controller','Climate','Year']).any()
    return data.groupby(['Controller','Climate'], as_index=False)[METRICS].mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = BASE/'ppo_reward_ablation'/('smoke' if args.smoke else 'full')
    out.mkdir(parents=True, exist_ok=True)
    seeds = [42] if args.smoke else [42,43]
    horizons = [1024] if args.smoke else [8192,16384]
    years = [2004] if args.smoke else VALID
    variants = VARIANTS
    config = dict(mode=MODE, seeds=seeds, horizons=horizons, train_years=TRAIN,
                  validation_years=years, variants=variants, hyperparameters=HP)
    (out/'configuration.json').write_text(json.dumps(config, indent=2))
    rows = []
    start = time.perf_counter()
    try:
        for name, weights in variants.items():
            configure_reward(**weights)
            assert get_reward_configuration() == weights
            for seed in seeds:
                env = Monitor(make_env(TRAIN, MODE, seed))
                try:
                    model = PPO('MlpPolicy', env, seed=seed, device='cpu', verbose=0, **HP)
                    for horizon in horizons:
                        model.learn(total_timesteps=horizon-model.num_timesteps,
                                    reset_num_timesteps=False, progress_bar=False)
                        assert model.num_timesteps == horizon
                        loaded = save_checkpoint(model, out/f'{name}_seed{seed}_{horizon}')
                        batch = evaluate(loaded, MODE, seed, years, horizon)
                        for row in batch:
                            row['Variant'] = name
                        rows.extend(batch)
                        del loaded
                        pd.DataFrame(rows).to_csv(out/'episodes_partial.csv', index=False)
                        print(f'{name} | seed {seed} | {horizon} | validation complete', flush=True)
                finally:
                    env.close()
    finally:
        configure_reward(**REWARD)
    new = pd.DataFrame(rows)
    assert len(new) == len(variants)*len(seeds)*len(horizons)*len(years)*len(CLIMATES)
    new.to_csv(out/'episodes_new.csv', index=False)
    df = new.copy()
    if not args.smoke:
        pilot = BASE/'ppo_action_space_pilot/full'
        old_cfg = json.loads((pilot/'configuration.json').read_text())
        assert old_cfg['reward'] == REWARD and old_cfg['hyperparameters'] == HP
        assert old_cfg['train_years'] == TRAIN and old_cfg['validation_years'] == VALID
        assert old_cfg['seeds'] == seeds and old_cfg['horizons'] == horizons
        old = pd.read_csv(pilot/'episodes.csv')
        old = old.loc[old.Mode == MODE].copy()
        assert len(old) == len(seeds)*len(horizons)*len(years)*len(CLIMATES)
        old['Variant'] = 'R0_Original'
        df = pd.concat([old, new], ignore_index=True)
        reference = old[KEYS+METRICS]
        paired = new.merge(reference, on=KEYS, suffixes=('', '_R0'), validate='many_to_one')
        assert len(paired) == len(new)
        for metric in METRICS:
            paired['Delta_'+metric] = paired[metric]-paired[metric+'_R0']
        paired.to_csv(out/'paired_differences.csv', index=False)
        delta_cols = ['Delta_'+m for m in METRICS]
        print('\nPAIRED DIFFERENCES VS R0\n', paired.groupby(['Variant','Timesteps','Climate'])[delta_cols].mean().round(4).to_string())
        conv = conventional_comparison()
        conv.to_csv(out/'fold1_conventional_climate.csv', index=False)
        macro_conv = conv.groupby('Controller', as_index=False)[METRICS].mean()
        macro_conv.to_csv(out/'fold1_conventional_macro.csv', index=False)
        print('\nMATCHED FOLD-1 CONVENTIONAL MACRO\n', macro_conv.round(4).to_string(index=False))
    assert not df.duplicated(['Variant']+KEYS).any()
    df.to_csv(out/'episodes.csv', index=False)
    climate = df.groupby(['Variant','Timesteps','Climate'], as_index=False)[METRICS].mean()
    macro = climate.groupby(['Variant','Timesteps'], as_index=False)[METRICS].mean()
    seed_summary = df.groupby(['Variant','Timesteps','Seed'], as_index=False)[METRICS].mean()
    for name, table in [('climate_summary',climate),('macro_summary',macro),('seed_summary',seed_summary)]:
        table.to_csv(out/(name+'.csv'), index=False)
        print('\n'+name.upper().replace('_',' ')+'\n', table.round(4).to_string(index=False))
    print(f'New validation episodes: {len(new)}; total including reused R0: {len(df)}')
    print(f'Runtime: {time.perf_counter()-start:.2f} s')
    print('Fold 1 only; no 2019-2025 simulations. Raw rewards not compared across variants.')
    print('Saved:', out)

if __name__ == '__main__':
    main()
