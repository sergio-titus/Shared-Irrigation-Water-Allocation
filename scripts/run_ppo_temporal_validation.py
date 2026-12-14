"""Frozen R4 development validation. No new variants or holdout access."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from revised_ppo_environment import RevisedPPOEnv
from run_ppo_targeted_improvements import (
    CLIMATES, REWARD, HP, R1, METRICS, SymmetricActions,
    save_checkpoint, configure_reward, get_reward_configuration,
)
from evaluate_ppo_initialization import ConstantHalf

BASE = Path('results/multiclimate_extension')
FOLDS = {2: (list(range(1984, 2005)), list(range(2005, 2012))),
         3: (list(range(1984, 2012)), list(range(2012, 2019)))}
HORIZONS = [8192, 16384, 32768]
SEEDS = [42, 43]
KEYS = ['Fold', 'Seed', 'Climate', 'Year']


def environment(train, years, seed, symmetric=True):
    assert max(train) <= 2018 and max(years) <= 2018
    env = RevisedPPOEnv(years=years, climates=CLIMATES,
                        historical_years=train, budget_estimator='median',
                        mode='Adapted', seed=seed)
    return SymmetricActions(env) if symmetric else env


def evaluate(model, fold, train, years, seed, label, horizon, symmetric=True):
    env = environment(train, years, seed, symmetric)
    rows = []
    try:
        assert np.array_equal(model.action_space.low, env.action_space.low)
        assert np.array_equal(model.action_space.high, env.action_space.high)
        for climate in CLIMATES:
            for year in years:
                obs, _ = env.reset(seed=seed, options={'climate': climate, 'year': year})
                core = env.unwrapped
                used = reward_sum = 0.0
                for day in range(366):
                    action, _ = model.predict(obs, deterministic=True)
                    assert env.action_space.contains(action)
                    obs, reward, terminated, truncated, info = env.step(action)
                    assert not truncated and np.isfinite(obs).all() and np.isfinite(reward)
                    today = float(info['total_today'])
                    assert -1e-8 <= today <= 40 + 1e-8
                    used += today
                    reward_sum += reward
                    if terminated:
                        break
                else:
                    raise RuntimeError('Episode did not terminate')
                f = info['final_results']
                assert np.isclose(used, f['total_irrigation'], atol=1e-5)
                assert np.isclose(used + core.remaining_budget, core.seasonal_budget, atol=1e-5)
                assert core.remaining_budget >= -1e-6
                rows.append(dict(Fold=fold, Mode='Adapted', Variant=label, Seed=seed,
                    Timesteps=horizon, Climate=climate, Year=year,
                    Yield_retention_pct=100*f['total_yield_retention'],
                    Worst_field_retention_pct=100*f['worst_retention'], Jain=f['jain'],
                    Irrigation=used, Budget_use_pct=100*used/core.seasonal_budget,
                    Reward=reward_sum))
    finally:
        env.close()
    return rows


def run_fold(fold, train, years, seeds, horizons, out):
    rows = []
    for seed in seeds:
        env = Monitor(environment(train, train, seed))
        try:
            model = PPO('MlpPolicy', env, seed=seed, device='cpu', verbose=0, **HP)
            rows.extend(evaluate(model, fold, train, years, seed, 'R4_Untrained', 0))
            # Evaluation uses its own environment; fresh model restores seed before training.
            model = PPO('MlpPolicy', env, seed=seed, device='cpu', verbose=0, **HP)
            for horizon in horizons:
                if model.num_timesteps == 16384:
                    env.close()
                    env = Monitor(environment(train, train, seed))
                    model = PPO.load(str(out/f'fold{fold}_seed{seed}_16384.zip'),
                                     env=env, device='cpu', force_reset=True)
                model.learn(total_timesteps=horizon-model.num_timesteps,
                            reset_num_timesteps=False, progress_bar=False)
                assert model.num_timesteps == horizon
                loaded = save_checkpoint(model, out/f'fold{fold}_seed{seed}_{horizon}')
                rows.extend(evaluate(loaded, fold, train, years, seed, 'R4_Symmetric', horizon))
                del loaded
                pd.DataFrame(rows).to_csv(out/f'fold{fold}_partial.csv', index=False)
                print(f'Fold {fold} | seed {seed} | {horizon} | complete', flush=True)
        finally:
            env.close()
        physical = environment(train, train, seed, symmetric=False)
        try:
            constant = ConstantHalf(physical.action_space)
            rows.extend(evaluate(constant, fold, train, years, seed, 'Constant_50pct', 0, False))
        finally:
            physical.close()
    df = pd.DataFrame(rows)
    assert len(df) == len(seeds)*len(years)*len(CLIMATES)*(len(horizons)+2)
    df.to_csv(out/f'fold{fold}_episodes.csv', index=False)
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    out = BASE/'ppo_temporal_validation'/('smoke' if args.smoke else 'full')
    out.mkdir(parents=True, exist_ok=True)
    seeds = [42] if args.smoke else SEEDS
    horizons = [1024] if args.smoke else HORIZONS
    folds = [2] if args.smoke else [2, 3]
    source = BASE/'ppo_targeted_improvements/full/both'
    cfg = json.loads((source/'configuration.json').read_text())
    assert cfg['variants']['R4_Symmetric'] == R1 and cfg['hyperparameters'] == HP
    assert cfg['restart_at'] == 16384 and cfg['seeds'] == SEEDS
    (out/'configuration.json').write_text(json.dumps(dict(folds={f:FOLDS[f] for f in folds},
        smoke=args.smoke, seeds=seeds, horizons=horizons, reward=R1, hyperparameters=HP,
        mode='Adapted', budget_estimator='median', restart_at=16384,
        selection='highest three-fold mean yield retention; exact ties: worst-field retention then shorter horizon',
        caveat='adapted thresholds selected on development data; not independent outer validation'), indent=2))
    start = time.perf_counter()
    parts = []
    try:
        configure_reward(**R1)
        assert get_reward_configuration() == R1
        for fold in folds:
            train, valid = FOLDS[fold]
            parts.append(run_fold(fold, train, [valid[-1]] if args.smoke else valid, seeds, horizons, out))
    finally:
        configure_reward(**REWARD)
    new = pd.concat(parts, ignore_index=True)
    new.to_csv(out/'episodes_new.csv', index=False)
    df = new.copy()
    if not args.smoke:
        old = pd.read_csv(source/'episodes.csv')
        old = old.loc[(old.Variant=='R4_Symmetric') & old.Timesteps.isin(horizons)].copy()
        controls = pd.read_csv(BASE/'ppo_initialization_controls/full/episodes.csv')
        controls = controls.loc[controls.Variant.isin(['R4_Untrained','Constant_50pct'])].copy()
        assert len(old)==126 and len(controls)==84
        df = pd.concat([old, controls, new], ignore_index=True)
        assert len(df)==630 and set(df.Fold)=={1,2,3}
    assert not df.duplicated(KEYS+['Variant','Timesteps']).any()
    assert df.Year.max()<=2018
    df.to_csv(out/'episodes.csv', index=False)
    for name, keys in [('fold_summary',['Fold','Variant','Timesteps']),
                       ('climate_summary',['Variant','Timesteps','Climate']),
                       ('macro_summary',['Variant','Timesteps']),
                       ('seed_summary',['Variant','Timesteps','Seed'])]:
        summary = df.groupby(keys,as_index=False)[METRICS].mean()
        summary.to_csv(out/(name+'.csv'),index=False)
        if name in ['fold_summary','macro_summary']:
            print('\n'+name.upper()+'\n'+summary.round(4).to_string(index=False))
    paired=[]
    trained=df.loc[df.Variant=='R4_Symmetric']
    for label in ['R4_Untrained','Constant_50pct']:
        ctrl=df.loc[df.Variant==label,KEYS+METRICS]
        x=trained.merge(ctrl,on=KEYS,suffixes=('','_control'),validate='many_to_one')
        assert len(x)==len(trained)
        x['Control']=label
        for m in METRICS: x['Delta_'+m]=x[m]-x[m+'_control']
        paired.append(x[KEYS+['Timesteps','Control']+['Delta_'+m for m in METRICS]])
    paired=pd.concat(paired,ignore_index=True)
    paired.to_csv(out/'paired_differences.csv',index=False)
    summary=paired.groupby(['Timesteps','Control'],as_index=False)[['Delta_'+m for m in METRICS]].mean()
    summary.to_csv(out/'paired_summary.csv',index=False)
    print('\nPAIRED SUMMARY\n'+summary.round(4).to_string(index=False))
    if not args.smoke:
        rank=trained.groupby('Timesteps',as_index=False)[METRICS].mean().sort_values(
            ['Yield_retention_pct','Worst_field_retention_pct','Timesteps'],ascending=[False,False,True])
        rank.to_csv(out/'horizon_ranking.csv',index=False)
        print('\nHORIZON RANKING\n'+rank.round(4).to_string(index=False))
        print('Candidate horizon:',int(rank.iloc[0].Timesteps))
    print(f'New episodes: {len(new)}; total records: {len(df)}; runtime: {time.perf_counter()-start:.2f} s')
    print('Development validation only. No holdout simulations. No new PPO variants.')
    print('Saved:',out)

if __name__=='__main__':
    main()
