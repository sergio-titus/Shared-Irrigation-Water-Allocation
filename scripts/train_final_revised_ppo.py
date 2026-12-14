"""Final frozen R4 training only. No evaluation-year access or seed selection."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import multiclimate_optimization_core as core
from run_ppo_temporal_validation import environment, evaluate, BASE, CLIMATES, HP, R1, REWARD, save_checkpoint, configure_reward, get_reward_configuration

YEARS = list(range(1984, 2019))
SEEDS = [1103, 2207, 3319, 4421, 5527, 6637, 7741, 8849, 9967, 11071]
HORIZON = 8192

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    validation = BASE/'ppo_temporal_validation/full'
    ranking = pd.read_csv(validation/'horizon_ranking.csv')
    assert int(ranking.iloc[0].Timesteps) == HORIZON
    cfg = json.loads((validation/'configuration.json').read_text())
    assert cfg['reward'] == R1 and cfg['hyperparameters'] == HP
    assert cfg['mode'] == 'Adapted' and cfg['budget_estimator'] == 'median'
    assert np.isclose(core.SCARCITY_FRACTION, .4)
    out = BASE/'final_revised_ppo'/('smoke' if args.smoke else 'full')
    out.mkdir(parents=True, exist_ok=True)
    seeds = SEEDS[:1] if args.smoke else SEEDS
    steps = 1024 if args.smoke else HORIZON
    scripts = Path(__file__).resolve().parent
    sources = ['multiclimate_optimization_core.py','revised_ppo_environment.py','historical_water_budget.py','run_ppo_action_space_pilot.py','run_ppo_targeted_improvements.py','run_ppo_temporal_validation.py',Path(__file__).name]
    manifest = dict(variant='R4_Symmetric', mode='Adapted', years=YEARS, climates=CLIMATES,
        seeds=seeds, timesteps=steps, reward=R1, hyperparameters=HP, budget_estimator='median',
        training_scarcity=.4, evaluation_scarcity=[.4,.6,1.0], action_space=[-1,1],
        physical_action='(clip(z,-1,1)+1)/2', observation_dimensions=34,
        holdout_years=list(range(2019,2026)), holdout_access=False, seed_selection=False,
        smoke=args.smoke, source_sha256={n:sha(scripts/n) for n in sources},
        validation_ranking_sha256=sha(validation/'horizon_ranking.csv'))
    frozen = out/'training_manifest.json'
    if frozen.exists():
        assert json.loads(frozen.read_text()) == manifest, 'Manifest changed; do not mix runs.'
    else:
        write_json(frozen,manifest)
    start = time.perf_counter()
    records=[]
    try:
        configure_reward(**R1)
        assert get_reward_configuration()==R1
        for seed in seeds:
            checkpoint = out/f'R4_seed{seed}_{steps}.zip'
            receipt = out/f'R4_seed{seed}_{steps}.json'
            if checkpoint.exists() and receipt.exists():
                record=json.loads(receipt.read_text())
                assert record['SHA256']==sha(checkpoint) and record['Seed']==seed and record['Actual_timesteps']==steps
                loaded=PPO.load(str(checkpoint),device='cpu')
                assert loaded.num_timesteps==steps
                del loaded
                records.append(record)
                print(f'Seed {seed}: verified existing checkpoint',flush=True)
                continue
            env=Monitor(environment(YEARS,YEARS,seed))
            t=time.perf_counter()
            try:
                assert env.observation_space.shape==(34,)
                assert np.allclose(env.action_space.low,-1) and np.allclose(env.action_space.high,1)
                model=PPO('MlpPolicy',env,seed=seed,device='cpu',verbose=0,**HP)
                model.learn(total_timesteps=steps,reset_num_timesteps=False,progress_bar=False)
                assert model.num_timesteps==steps
                loaded=save_checkpoint(model,checkpoint.with_suffix(''))
                assert loaded.num_timesteps==steps
                if args.smoke:
                    rows=evaluate(loaded,0,YEARS,[2018],seed,'R4_Symmetric',steps)
                    pd.DataFrame(rows).to_csv(out/'smoke_development_episodes.csv',index=False)
                    print('Development smoke evaluation: PASS (3 episodes)')
                record=dict(Seed=seed,Actual_timesteps=steps,Runtime_s=time.perf_counter()-t,
                    Checkpoint=checkpoint.name,SHA256=sha(checkpoint),Holdout_used=False)
                write_json(receipt,record)
                records.append(record)
                del loaded,model
            finally:
                env.close()
            pd.DataFrame(records).to_csv(out/'training_summary.csv',index=False)
            print(f'Seed {seed}: complete ({len(records)}/{len(seeds)})',flush=True)
    finally:
        configure_reward(**REWARD)
    assert len(records)==len(seeds) and {r['Seed'] for r in records}==set(seeds)
    pd.DataFrame(records).to_csv(out/'training_summary.csv',index=False)
    print('\nTRAINING SUMMARY\n'+pd.DataFrame(records).drop(columns=['SHA256']).round(3).to_string(index=False))
    print(f'Completed {len(records)}/{len(seeds)} models; total timesteps: {steps*len(seeds)}; runtime: {time.perf_counter()-start:.2f} s')
    print('All seeds retained. No holdout access. No seed selection.')
    print('Saved:',out)

if __name__=='__main__':
    main()
