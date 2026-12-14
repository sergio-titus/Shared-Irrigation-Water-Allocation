"""Final evaluation only: preserve all frozen development source files."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import multiclimate_optimization_core as core
from revised_ppo_environment import RevisedPPOEnv
from run_ppo_targeted_improvements import SymmetricActions, R1, REWARD, HP
from run_ppo_temporal_validation import environment
from train_final_revised_ppo import SEEDS, HORIZON, YEARS, sha
from generate_revised_final_reference import verify_frozen_training, TEST
from analyze_depletion_thresholds import current_requests, equal_allocate, priority_allocate, allocation_to_action
from evaluate_budget_aware_controller import schedule

BASE=Path('results/multiclimate_extension')
REF=BASE/'final_revised_reference'
TRAIN=BASE/'final_revised_ppo/full'
RULES={'Rainfed':'Adapted','Equal-D40':'D40','Priority-D40':'D40',
       'Equal-D60':'D60','Priority-D60':'D60','Equal-Adapted':'Adapted',
       'Priority-Adapted':'Adapted','Constant-50%':'Adapted','BAA':'Flexible'}
FRACTIONS=[.4,.6,1.0]
FIELDS=core.FIELD_NAMES

class FinalEvaluationEnv(RevisedPPOEnv):
    """Only the reset and evaluation-year selection differ from the frozen core.
    Historical calibration is performed by the original constructor, on 1984-2018.
    Realized references are loaded only for retrospective terminal metrics.
    """
    def __init__(self, climate, year, fraction, mode, seed, reference):
        assert year in TEST and fraction in FRACTIONS and climate in core.CLIMATES
        super().__init__(years=YEARS, climates=[climate], seed=seed,
                         historical_years=YEARS, budget_estimator='median', mode=mode)
        self.years=[year]
        self.climate_year_pairs=[(climate,year)]
        self.test_pair=(climate,year)
        self.fraction=fraction
        self.test_reference=reference

    def _select_climate_year(self, options=None):
        if options is not None:
            assert (options['climate'],int(options['year']))==self.test_pair
        return self.test_pair

    def reset(self, seed=None, options=None):
        # Mirrors the frozen core reset; the field creation and reference lookup
        # are explicitly restricted to the evaluation pair.
        gym.Env.reset(self,seed=seed)
        if seed is not None:
            self.rng=np.random.default_rng(seed)
        self.current_climate,self.current_year=self._select_climate_year(options)
        r=self.test_reference
        self.reference_yields={f:float(r[f+'_reference_yield']) for f in FIELDS}
        self.reference_irrigation={f:float(r[f+'_reference_irrigation']) for f in FIELDS}
        self.total_reference_irrigation=sum(self.reference_irrigation.values())
        self.total_reference_yield=sum(self.reference_yields.values())
        h=self.historical_budget_configs[self.current_climate]
        self.historical_total_irrigation=h['historical_total_irrigation']
        self.historical_field_irrigation=h['historical_field_irrigation'].copy()
        self.seasonal_budget=float(self.fraction*self.historical_total_irrigation)
        self.remaining_budget=self.seasonal_budget
        self.models={}
        for cfg in core.FIELD_CONFIGS:
            model=core.AquaCropModel(sim_start_time=f'{self.current_year}/05/01',
                sim_end_time=f'{self.current_year}/10/31',
                weather_df=core.WEATHER_BY_CLIMATE[self.current_climate].copy(),
                soil=core.Soil(soil_type='SandyLoam'),
                crop=core.Crop('Maize',planting_date=cfg['planting_date']),
                initial_water_content=core.InitialWaterContent(value=['FC']),
                irrigation_management=core.IrrigationManagement(irrigation_method=5,depth=0,
                    MaxIrr=core.MAX_FIELD_IRRIGATION,MaxIrrSeason=10000))
            model._initialize()
            self.models[cfg['field']]=model
        self.total_allocated=0.0
        self.cumulative_request=0.0
        self.request_days=0
        self.competition_days=0
        self.irrigation_days=0
        self.step_count=0
        self.budget_exhaustion_step=None
        self.episode_finished=False
        self.episode_number+=1
        return self._get_observation(),dict(climate=self.current_climate,year=self.current_year,
            episode_number=self.episode_number,seasonal_budget=self.seasonal_budget,
            historical_total_irrigation=self.historical_total_irrigation,
            historical_years=self.historical_years.copy(),budget_estimator=self.budget_estimator)


def run_episode(label,seed,climate,year,fraction,reference,model=None):
    physical=FinalEvaluationEnv(climate,year,fraction,RULES.get(label,'Adapted'),seed,reference)
    env=SymmetricActions(physical) if model is not None else physical
    try:
        obs,_=env.reset(seed=seed)
        budget=physical.seasonal_budget
        assert np.isclose(budget, fraction*physical.historical_total_irrigation)
        assert obs.shape==(34,) and np.isfinite(obs).all()
        used=0.; decision_times=[]; field_water=dict.fromkeys(FIELDS,0.)
        for _ in range(366):
            t=time.perf_counter_ns()
            if model is not None:
                action,_=model.predict(obs,deterministic=True)
            elif label=='Rainfed':
                action=np.zeros(4,dtype=np.float32)
            elif label=='Constant-50%':
                action=np.full(4,.5,dtype=np.float32)
            else:
                if label=='BAA':
                    q,allocation,_=schedule(physical,'BAA')
                else:
                    q=current_requests(physical)
                    capacity=min(core.DAILY_SYSTEM_CAPACITY,physical.remaining_budget)
                    allocation=(equal_allocate(q,capacity) if label.startswith('Equal')
                                else priority_allocate(physical,q,capacity))
                action=allocation_to_action(q,allocation)
            decision_times.append((time.perf_counter_ns()-t)/1000)
            assert env.action_space.contains(np.asarray(action,dtype=np.float32))
            obs,reward,terminated,truncated,info=env.step(action)
            assert not truncated and np.isfinite(obs).all() and np.isfinite(reward)
            today=float(info['total_today'])
            assert -1e-8<=today<=core.DAILY_SYSTEM_CAPACITY+1e-6
            for f in FIELDS:
                v=float(info['allocations'][f]); q=float(info['requests'][f])
                assert -1e-8<=v<=min(q,core.MAX_FIELD_IRRIGATION)+1e-5
                field_water[f]+=v
            used+=today
            assert physical.remaining_budget>=-1e-6
            assert np.isclose(used+physical.remaining_budget,budget,atol=1e-5,rtol=0)
            if terminated: break
        else: raise RuntimeError('Episode failed to terminate')
        final=info['final_results']
        assert np.isclose(used,final['total_irrigation'],atol=1e-5,rtol=0)
        for f in FIELDS:
            assert np.isclose(field_water[f],final['irrigations'][f],atol=1e-5,rtol=0)
        if label=='Rainfed': assert abs(used)<1e-8
        row=dict(Controller=label,Seed=seed,Climate=climate,Year=year,Scarcity_fraction=fraction,
            Budget=budget,Irrigation=used,Budget_use_pct=100*used/budget,
            Reference_irrigation=physical.total_reference_irrigation,
            Reference_yield=physical.total_reference_yield,Total_yield=final['total_yield'],
            Yield_retention_pct=100*final['total_yield_retention'],
            Worst_field_retention_pct=100*final['worst_retention'],Jain=final['jain'],
            Water_productivity=final['water_productivity'],Squared_loss=final['squared_loss'],
            Irrigation_pct_reference=100*used/physical.total_reference_irrigation,
            Budget_exhaustion_step=physical.budget_exhaustion_step,Steps=physical.step_count,
            Decision_mean_us=float(np.mean(decision_times)),Decision_median_us=float(np.median(decision_times)))
        for f in FIELDS:
            row.update({f+'_yield':final['yields'][f],f+'_irrigation':final['irrigations'][f],
                        f+'_retention_pct':100*final['retentions'][f]})
        assert np.isfinite([row[k] for k in ['Yield_retention_pct','Worst_field_retention_pct','Jain','Irrigation']]).all()
        return row
    finally: env.close()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); args=p.parse_args()
    torch.set_num_threads(1)
    frozen=verify_frozen_training()
    integrity=json.loads((REF/'integrity.json').read_text())
    assert all(integrity[k]==v for k,v in frozen.items())
    refpath=REF/'final_test_reference_by_climate_year.csv'
    assert sha(refpath)==integrity['reference_sha256']
    assert sha(REF/'final_test_reference_fields.csv')==integrity['fields_sha256']
    refs=pd.read_csv(refpath).set_index(['Climate','Year'],verify_integrity=True)
    assert set(refs.index)=={(c,y) for c in core.CLIMATES for y in TEST}
    years=TEST[:1] if args.smoke else TEST
    seeds=SEEDS[:1] if args.smoke else SEEDS
    fractions=[.4] if args.smoke else FRACTIONS
    out=BASE/'final_revised_evaluation'/('smoke' if args.smoke else 'full')
    out.mkdir(parents=True,exist_ok=True)
    config=dict(**frozen,reference_sha256=sha(refpath),evaluation_source_sha256=sha(Path(__file__)),
        years=years,seeds=seeds,fractions=fractions,calibration_years=YEARS,rule_modes=RULES,
        learned='R4_Symmetric',horizon=HORIZON,untrained='same seeds and initialization; no learning',
        decision_latency='action selection only; excludes env.step and simulation; rules may include request computation',
        deterministic_rule_seed=42,offline_benchmark='separate evaluation',smoke=args.smoke)
    cfg=out/'configuration.json'
    if cfg.exists(): assert json.loads(cfg.read_text())==config,'Configuration changed; use a new output directory.'
    else: cfg.write_text(json.dumps(config,indent=2),encoding='utf-8')
    rows=[]; start=time.perf_counter()
    partial=out/'episodes_partial.csv'
    if partial.exists(): rows=pd.read_csv(partial).to_dict('records')
    def key(r): return (r['Controller'],int(r['Seed']),r['Climate'],int(r['Year']),float(r['Scarcity_fraction']))
    done={key(r) for r in rows}; assert len(done)==len(rows)
    def batch(label,seed,model=None):
        for fraction in fractions:
            for climate in core.CLIMATES:
                for year in years:
                    k=(label,seed,climate,year,fraction)
                    if k in done: continue
                    rows.append(run_episode(label,seed,climate,year,fraction,refs.loc[(climate,year)],model))
                    done.add(k)
                tmp=out/'episodes_partial.tmp'
                pd.DataFrame(rows).to_csv(tmp,index=False); tmp.replace(partial)
        print(f'{label} | seed {seed}: complete ({len(rows)} records)',flush=True)
    try:
        core.configure_reward(**R1)
        assert core.get_reward_configuration()==R1
        for label in RULES: batch(label,42)
        for seed in seeds:
            init_env=Monitor(environment(YEARS,YEARS,seed))
            try:
                model=PPO('MlpPolicy',init_env,seed=seed,device='cpu',verbose=0,**HP)
                assert model.num_timesteps==0
                batch('R4-Untrained',seed,model)
                assert model.num_timesteps==0
            finally: init_env.close()
            del model
            model=PPO.load(str(TRAIN/f'R4_seed{seed}_{HORIZON}.zip'),device='cpu')
            assert model.num_timesteps==HORIZON and model.observation_space.shape==(34,)
            assert np.allclose(model.action_space.low,-1) and np.allclose(model.action_space.high,1)
            batch('R4-Trained',seed,model)
            del model
    finally: core.configure_reward(**REWARD)
    df=pd.DataFrame(rows)
    expected={(label,seed,c,y,f) for label,ss in [(r,[42]) for r in RULES]+[('R4-Untrained',seeds),('R4-Trained',seeds)] for seed in ss for c in core.CLIMATES for y in years for f in fractions}
    assert done==expected and len(df)==len(expected)
    df.to_csv(out/'episodes.csv',index=False)
    metrics=['Yield_retention_pct','Worst_field_retention_pct','Jain','Irrigation','Budget_use_pct','Irrigation_pct_reference']
    annual=df.groupby(['Controller','Scarcity_fraction','Climate','Year'],as_index=False)[metrics].mean()
    annual.to_csv(out/'climate_year_summary.csv',index=False)
    climate=annual.groupby(['Controller','Scarcity_fraction','Climate'],as_index=False)[metrics].mean()
    macro=annual.groupby(['Controller','Scarcity_fraction'],as_index=False)[metrics].mean()
    climate.to_csv(out/'climate_summary.csv',index=False); macro.to_csv(out/'macro_summary.csv',index=False)
    print('\nCLIMATE SUMMARY\n'+climate.round(4).to_string(index=False))
    print('\nMACRO SUMMARY\n'+macro.round(4).to_string(index=False))
    print(f'Completed {len(df)}/{len(expected)} episodes; runtime: {time.perf_counter()-start:.2f} s')
    print('No training or seed selection. Historical budgets only. Offline benchmark pending.')
    print('Saved:',out)

if __name__=='__main__': main()
