"""Replay existing fold-1 policies in Tunis; no training or holdout access."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from run_ppo_action_space_pilot import make_env, configure_reward, REWARD, VALID
from analyze_depletion_thresholds import current_requests, priority_allocate, allocation_to_action
from multiclimate_optimization_core import FIELD_NAMES, DAILY_SYSTEM_CAPACITY

BASE = Path('results/multiclimate_extension')
SOURCE = BASE / 'ppo_extended_horizon/full'
VARIANTS = {'R0_Original': REWARD, 'R1_NoWP': dict(REWARD, terminal_wp_weight=0.0)}
HORIZON = 51200
EPS = 1e-8


def replay(name, seed, year, model, expected):
    env = make_env(VALID, 'Adapted', seed)
    daily, fields = [], []
    try:
        obs, _ = env.reset(seed=seed, options={'climate': 'Tunis', 'year': year})
        budget = float(env.seasonal_budget)
        exhausted = np.nan
        step = 0
        while True:
            step += 1
            before = float(env.remaining_budget)
            capacity = min(DAILY_SYSTEM_CAPACITY, before)
            requests = current_requests(env)
            if model is None:
                action = allocation_to_action(requests, priority_allocate(env, requests, capacity))
                raw = np.full(4, np.nan)
            else:
                with torch.no_grad():
                    tensor, _ = model.policy.obs_to_tensor(obs)
                    raw = model.policy.get_distribution(tensor).mode().cpu().numpy().reshape(4)
                action, _ = model.predict(obs, deterministic=True)
                assert not model.policy.squash_output, 'Unexpected squashed action policy'
                assert np.allclose(action, np.clip(raw, 0, 1), atol=1e-6)
            states = []
            for i, field in enumerate(FIELD_NAMES):
                m = env.models[field]
                s = m._init_cond
                active = env._is_crop_active(m)
                taw = float(s.taw)
                q = float(requests[field])
                states.append(dict(Variant=name, Seed=seed, Year=year, Step=step, Field=field,
                    Active=active, Stage=int(s.growth_stage) if active else 0,
                    DAP=float(s.dap), Depletion_ratio=float(s.depletion)/taw if active and taw>EPS else np.nan,
                    Budget_before=before, Available=capacity, Request=q, Raw_action=float(raw[i]),
                    Clipped_action=float(action[i]), Desired=q*float(action[i])))
            obs, reward, terminated, truncated, info = env.step(action)
            assert not truncated and np.isfinite(obs).all() and np.isfinite(reward)
            used = float(info['total_today'])
            assert used <= capacity+1e-6
            assert np.isclose(before-env.remaining_budget, used, atol=1e-6)
            if np.isnan(exhausted) and env.remaining_budget <= 1e-6:
                exhausted = step
            total_request = sum(requests.values())
            desired = sum(s['Desired'] for s in states)
            feasible = min(total_request, capacity)
            for s in states:
                a = float(info['allocations'][s['Field']])
                assert -EPS <= a <= s['Request']+1e-6
                s.update(Allocation=a, Policy_withheld=s['Request']-s['Desired'],
                    Projection_reduction=s['Desired']-a,
                    Eligible=s['Request']>EPS and capacity>EPS,
                    Budget_after=float(env.remaining_budget),
                    Total_request=total_request)
                daily.append(s)
            if terminated:
                break
            assert step < 366
        f = info['final_results']
        actual = dict(Yield_retention_pct=100*f['total_yield_retention'],
                      Worst_field_retention_pct=100*f['worst_retention'], Jain=f['jain'],
                      Irrigation=f['total_irrigation'], Budget_use_pct=100*f['total_irrigation']/budget)
        for k,v in actual.items():
            assert np.isclose(v, float(expected[k]), atol=1e-4, rtol=1e-6), (name, seed, year, k, v, expected[k])
        d = pd.DataFrame(daily)
        for field in FIELD_NAMES:
            sub = d[d.Field==field]
            eligible = sub[sub.Eligible]
            assert np.isclose(sub.Allocation.sum(), f['irrigations'][field], atol=1e-5)
            q = eligible.Request.sum()
            fields.append(dict(Variant=name, Seed=seed, Year=year, Field=field,
                Retention_pct=100*f['retentions'][field], Irrigation=f['irrigations'][field],
                Eligible_days=len(eligible), Mean_raw_action=eligible.Raw_action.mean(),
                Mean_clipped_action=eligible.Clipped_action.mean(),
                Zero_action_pct=100*(eligible.Clipped_action<=EPS).mean(),
                Raw_negative_pct=100*(eligible.Raw_action<0).mean() if model is not None else np.nan,
                Raw_above_one_pct=100*(eligible.Raw_action>1).mean() if model is not None else np.nan,
                Request_satisfaction_pct=100*eligible.Allocation.sum()/q if q>EPS else np.nan,
                Unserved_request_after_exhaustion=sub.loc[sub.Budget_before<=EPS,'Request'].sum(),
                Budget_exhaustion_step=exhausted))
        by_day = d.groupby('Step').agg(Request=('Request','sum'), Desired=('Desired','sum'), Allocation=('Allocation','sum'), Available=('Available','first'))
        feasible = np.minimum(by_day.Request, by_day.Available)
        actual.update(Variant=name, Seed=seed, Year=year, Budget_exhaustion_step=exhausted,
            Feasible_daily_unused_mm=float((feasible-by_day.Allocation).clip(lower=0).sum()),
            Days_with_unused_feasible_capacity=int(((feasible-by_day.Allocation)>1e-6).sum()),
            Days_projected=int(((by_day.Desired-by_day.Allocation)>1e-6).sum()))
        return daily, fields, actual
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    out = BASE / 'ppo_field_diagnostics' / ('smoke' if args.smoke else 'full')
    out.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(SOURCE/'episodes.csv')
    rules = pd.read_csv(BASE/'depletion_stage_sensitivity/full/episodes.csv')
    rules = rules[(rules.Climate=='Tunis') & (rules.Fold==1) & (rules.Controller=='Priority') & (rules.Profile=='60/60/60/60')]
    years = [2003] if args.smoke else VALID
    seeds = [42] if args.smoke else [42,43]
    daily, fields, episodes = [], [], []
    try:
        for name in ['Priority-Adapted', *VARIANTS]:
            configure_reward(**VARIANTS.get(name, REWARD))
            for seed in ([42] if name=='Priority-Adapted' else seeds):
                model = None if name=='Priority-Adapted' else PPO.load(str(SOURCE/f'{name}_seed{seed}_{HORIZON}.zip'),device='cpu')
                if model is not None: assert model.num_timesteps==HORIZON
                for year in years:
                    ref = rules[rules.Year==year] if model is None else old[(old.Variant==name)&(old.Seed==seed)&(old.Year==year)&(old.Climate=='Tunis')&(old.Timesteps==HORIZON)]
                    assert len(ref)==1
                    d,f,e = replay(name,seed,year,model,ref.iloc[0])
                    daily.extend(d); fields.extend(f); episodes.append(e)
                    print(f'{name} | {seed} | {year} | reproduction PASS',flush=True)
    finally:
        configure_reward(**REWARD)
    d,f,e = pd.DataFrame(daily),pd.DataFrame(fields),pd.DataFrame(episodes)
    assert len(e)==len(years)*(1+2*len(seeds))
    assert len(f)==4*len(e)
    d.to_csv(out/'daily_actions.csv',index=False)
    f.to_csv(out/'field_episodes.csv',index=False)
    e.to_csv(out/'episodes.csv',index=False)
    metrics=['Retention_pct','Irrigation','Eligible_days','Mean_raw_action','Mean_clipped_action','Zero_action_pct','Raw_negative_pct','Raw_above_one_pct','Request_satisfaction_pct','Unserved_request_after_exhaustion']
    summary=f.groupby(['Variant','Field'],as_index=False)[metrics].mean()
    stage=d[d.Active].groupby(['Variant','Seed','Year','Field','Stage'],as_index=False)[['Request','Desired','Allocation']].sum()
    stage_summary=stage.groupby(['Variant','Field','Stage'],as_index=False)[['Request','Desired','Allocation']].mean()
    worst=f.loc[f.groupby(['Variant','Seed','Year']).Retention_pct.idxmin()]
    worst_counts=worst.groupby(['Variant','Field']).size().unstack(fill_value=0)
    ep_summary=e.groupby('Variant',as_index=False)[['Yield_retention_pct','Worst_field_retention_pct','Budget_use_pct','Budget_exhaustion_step','Feasible_daily_unused_mm','Days_with_unused_feasible_capacity','Days_projected']].mean()
    for name,table in [('field_summary',summary),('stage_summary',stage_summary),('episode_summary',ep_summary),('worst_field_counts',worst_counts.reset_index())]:
        table.to_csv(out/f'{name}.csv',index=False)
        print('\n'+name.upper()+'\n'+table.round(4).to_string(index=False))
    print(f'Completed {len(e)} replays; previous episode metrics reproduced: PASS; no PPO training; no holdout years.')
    print('Saved:',out)

if __name__=='__main__':
    main()
