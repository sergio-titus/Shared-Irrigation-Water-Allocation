"""Fold-1 initialization controls: no learning, no holdout access."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from run_ppo_targeted_improvements import (
    CLIMATES, TRAIN, VALID, REWARD, HP, R1, METRICS,
    environment, evaluate, configure_reward, get_reward_configuration,
)

BASE = Path('results/multiclimate_extension')
SOURCE = BASE / 'ppo_targeted_improvements/full/both'
KEYS = ['Seed', 'Climate', 'Year']


class ConstantHalf:
    def __init__(self, action_space):
        self.action_space = action_space
    def predict(self, obs, deterministic=True):
        # Original physical action space [0,1].
        return np.full(self.action_space.shape, 0.5, dtype=np.float32), None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    seeds = [42] if args.smoke else [42, 43]
    years = [2004] if args.smoke else VALID
    out = BASE / 'ppo_initialization_controls' / ('smoke' if args.smoke else 'full')
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((SOURCE / 'configuration.json').read_text())
    assert cfg['variants']['R4_Symmetric'] == R1
    assert cfg['hyperparameters'] == HP and cfg['train_years'] == TRAIN
    assert cfg['validation_years'] == VALID and cfg['seeds'] == [42,43]
    (out/'configuration.json').write_text(json.dumps(dict(
        train_years=TRAIN, validation_years=years, seeds=seeds,
        reward=R1, hyperparameters=HP, mode='Adapted',
        new_training_steps=0, constant_physical_fraction=0.5,
        trained_reference='R4 and R1 at 8192; reused'), indent=2))
    start = time.perf_counter()
    rows = []
    try:
        configure_reward(**R1)
        assert get_reward_configuration() == R1
        for seed in seeds:
            for label, variant in [('R1_Untrained','R1_NoWP'),
                                   ('R4_Untrained','R4_Symmetric'),
                                   ('Constant_50pct','R1_NoWP')]:
                env = Monitor(environment(TRAIN, seed, variant))
                try:
                    if label == 'Constant_50pct':
                        model = ConstantHalf(env.action_space)
                    else:
                        model = PPO('MlpPolicy', env, seed=seed, device='cpu', verbose=0, **HP)
                        assert model.num_timesteps == 0
                    batch = evaluate(model, variant, seed, years, 0)
                    for row in batch:
                        row['Variant'] = label
                    rows.extend(batch)
                    if label != 'Constant_50pct':
                        assert model.num_timesteps == 0
                    print(f'{label} | seed {seed} | evaluation complete', flush=True)
                finally:
                    env.close()
    finally:
        configure_reward(**REWARD)
    new = pd.DataFrame(rows)
    assert len(new) == 3*len(seeds)*len(years)*len(CLIMATES)
    new.to_csv(out/'episodes_new.csv', index=False)
    old = pd.read_csv(SOURCE/'episodes.csv')
    old = old.loc[old.Variant.isin(['R1_NoWP','R4_Symmetric']) &
                  (old.Timesteps == 8192) & old.Seed.isin(seeds) & old.Year.isin(years)].copy()
    assert len(old) == 2*len(seeds)*len(years)*len(CLIMATES)
    old['Variant'] = old['Variant'].map({'R1_NoWP':'R1_Trained_8192','R4_Symmetric':'R4_Trained_8192'})
    df = pd.concat([new,old], ignore_index=True)
    assert not df.duplicated(['Variant']+KEYS).any()
    df.to_csv(out/'episodes.csv', index=False)
    climate = df.groupby(['Variant','Climate'],as_index=False)[METRICS].mean()
    macro = climate.groupby('Variant',as_index=False)[METRICS].mean()
    seed_summary = df.groupby(['Variant','Seed'],as_index=False)[METRICS].mean()
    for name, table in [('climate_summary',climate),('macro_summary',macro),('seed_summary',seed_summary)]:
        table.to_csv(out/(name+'.csv'),index=False)
        print('\n'+name.upper().replace('_',' ')+'\n'+table.round(4).to_string(index=False))
    paired=[]
    for a,b in [('R4_Trained_8192','R4_Untrained'),('R4_Trained_8192','Constant_50pct'),
                ('R4_Untrained','R1_Untrained'),('R1_Trained_8192','R1_Untrained')]:
        x=df.loc[df.Variant==a,KEYS+METRICS].merge(df.loc[df.Variant==b,KEYS+METRICS],on=KEYS,suffixes=('_A','_B'),validate='one_to_one')
        assert len(x)==len(seeds)*len(years)*len(CLIMATES)
        x['Comparison']=a+' minus '+b
        for m in METRICS:
            x['Delta_'+m]=x[m+'_A']-x[m+'_B']
        paired.append(x[['Comparison']+KEYS+['Delta_'+m for m in METRICS]])
    paired=pd.concat(paired,ignore_index=True)
    paired.to_csv(out/'paired_differences.csv',index=False)
    summary=paired.groupby('Comparison',as_index=False)[['Delta_'+m for m in METRICS]].mean()
    summary.to_csv(out/'paired_summary.csv',index=False)
    print('\nPAIRED SUMMARY\n'+summary.round(4).to_string(index=False))
    print(f'New episodes: {len(new)}; reused: {len(old)}; runtime: {time.perf_counter()-start:.2f} s')
    print('No PPO learning; Fold 1 only; no holdout simulations.')
    print('Saved:',out)

if __name__=='__main__':
    main()
