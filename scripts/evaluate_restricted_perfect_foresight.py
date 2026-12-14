"""Evaluation-only four-block weighted allocation benchmark at historical 40% budget.
Finite search, not a global optimum. No operational policy is updated.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
import multiclimate_optimization_core as core
from evaluate_final_revised_controllers import FinalEvaluationEnv, BASE, REF, FIELDS, R1, REWARD
from generate_revised_final_reference import verify_frozen_training, TEST
from train_final_revised_ppo import sha
from analyze_depletion_thresholds import current_requests, allocation_to_action

FRACTION = .4
MODE = 'Adapted'
SEED = 5671
BLOCKS = 4
BLOCK_HORIZON = 153  # same block convention as original benchmark
BOUNDS = [(0.05, 5.0)] * 16
POP = 3
ITERATIONS = 1  # fixed modest search budget: at most 96 candidate evaluations per case
EPS = 1e-10


def weights_matrix(x):
    w = np.asarray(x, dtype=float).reshape(4, 4).copy()
    return w / w.mean(axis=1, keepdims=True)


def water_fill(requests, cap, weights):
    q = np.array([requests[f] for f in FIELDS], dtype=float)
    a = np.zeros(4)
    remaining = max(0., float(cap))
    for _ in range(4):
        active = q-a > EPS
        if remaining <= EPS or not active.any():
            break
        share = np.zeros(4)
        share[active] = remaining * weights[active] / weights[active].sum()
        add = np.minimum(share, np.maximum(0., q-a))
        a += add
        remaining -= add.sum()
    assert np.all(a <= q+1e-7) and a.sum() <= cap+1e-7
    assert np.isclose(a.sum(), min(cap, q.sum()), atol=1e-7, rtol=0)
    return dict(zip(FIELDS, a))


def run_case(climate, year, reference, x):
    w = weights_matrix(x)
    env = FinalEvaluationEnv(climate, year, FRACTION, MODE, 42, reference)
    used = 0.; err = 0.
    try:
        obs, _ = env.reset(seed=42)
        budget = env.seasonal_budget
        assert np.isclose(budget, FRACTION * env.historical_total_irrigation)
        for step in range(366):
            q = current_requests(env)
            cap = min(core.DAILY_SYSTEM_CAPACITY, env.remaining_budget)
            block = min(3, step*BLOCKS//BLOCK_HORIZON)
            a = water_fill(q, cap, w[block])
            action = allocation_to_action(q, a)
            obs, reward, terminated, truncated, info = env.step(action)
            assert not truncated and np.isfinite(obs).all() and np.isfinite(reward)
            err = max(err, max(abs(info['allocations'][f]-a[f]) for f in FIELDS))
            assert err < 1e-5
            today = float(info['total_today'])
            assert -1e-8 <= today <= cap+1e-5
            used += today
            assert np.isclose(used+env.remaining_budget,budget,atol=1e-5,rtol=0)
            if terminated:
                break
        else:
            raise RuntimeError('Episode failed to terminate')
        r = info['final_results']
        assert np.isclose(used,r['total_irrigation'],atol=1e-5,rtol=0)
        row = dict(Controller='Restricted-PF-Adapted', Seed=42, Climate=climate, Year=year,
            Scarcity_fraction=FRACTION, Budget=budget, Irrigation=used,
            Budget_use_pct=100*used/budget, Reference_irrigation=env.total_reference_irrigation,
            Reference_yield=env.total_reference_yield, Total_yield=r['total_yield'],
            Yield_retention_pct=100*r['total_yield_retention'],
            Worst_field_retention_pct=100*r['worst_retention'], Jain=r['jain'],
            Water_productivity=r['water_productivity'], Squared_loss=r['squared_loss'],
            Irrigation_pct_reference=100*used/env.total_reference_irrigation,
            Budget_exhaustion_step=env.budget_exhaustion_step, Steps=env.step_count,
            Max_allocation_error_mm=err)
        for f in FIELDS:
            row.update({f+'_yield':r['yields'][f], f+'_irrigation':r['irrigations'][f],
                        f+'_retention_pct':100*r['retentions'][f]})
        assert np.isfinite([row[k] for k in ['Yield_retention_pct','Worst_field_retention_pct','Jain','Irrigation']]).all()
        return row, w
    finally:
        env.close()


def atomic_csv(df, path):
    tmp = path.with_suffix('.tmp')
    df.to_csv(tmp,index=False)
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); args=p.parse_args()
    frozen=verify_frozen_training()
    refpath=REF/'final_test_reference_by_climate_year.csv'
    integrity=json.loads((REF/'integrity.json').read_text())
    assert all(integrity[k]==v for k,v in frozen.items())
    assert sha(refpath)==integrity['reference_sha256']
    refs=pd.read_csv(refpath).set_index(['Climate','Year'],verify_integrity=True)
    cases=[(c,y) for c in core.CLIMATES for y in TEST]
    assert set(cases)==set(refs.index)
    evalpath=BASE/'final_revised_evaluation/full/episodes.csv'
    operational=pd.read_csv(evalpath)
    assert len(operational)==1827 and not operational.duplicated(['Controller','Seed','Climate','Year','Scarcity_fraction']).any()
    assert set(operational.Year)==set(TEST)
    if args.smoke: cases=cases[:1]
    out=BASE/'final_revised_offline'/('smoke' if args.smoke else 'full')
    out.mkdir(parents=True,exist_ok=True)
    config=dict(**frozen, reference_sha256=sha(refpath), operational_sha256=sha(evalpath),
        evaluation_source_sha256=sha(Path(__file__).with_name('evaluate_final_revised_controllers.py')),
        source_sha256=sha(Path(__file__)), cases=[list(k) for k in cases], fraction=FRACTION,
        mode=MODE, block_horizon=BLOCK_HORIZON, blocks=BLOCKS, bounds=[list(b) for b in BOUNDS],
        optimizer='differential_evolution', seed=SEED, popsize=POP, maxiter=0 if args.smoke else ITERATIONS,
        tol=0., atol=0., polish=False, objective='maximize total yield retention',
        initialization='Latin hypercube with equal weights candidate x0',
        interpretation='restricted finite-search hindsight comparator, not upper bound or global optimum')
    cp=out/'configuration.json'
    if cp.exists(): assert json.loads(cp.read_text())==config,'Configuration changed'
    else: cp.write_text(json.dumps(config,indent=2))
    partial=out/'cases_partial.csv'
    rows=pd.read_csv(partial).to_dict('records') if partial.exists() else []
    done={(r['Climate'],int(r['Year'])) for r in rows}
    assert len(done)==len(rows) and done.issubset(set(cases))
    start=time.perf_counter()
    core.configure_reward(**R1)
    try:
        for climate,year in cases:
            if (climate,year) in done: continue
            t=time.perf_counter(); ref=refs.loc[(climate,year)]
            best=None; best_w=None; n=0
            def objective(x):
                nonlocal best,best_w,n
                row,w=run_case(climate,year,ref,x); n+=1
                if best is None or row['Yield_retention_pct']>best['Yield_retention_pct']:
                    best,best_w=row,w
                return -row['Yield_retention_pct']
            # Explicit equal-weight candidate is retained even if the search finds no improvement.
            equal_y=-objective(np.ones(16))
            equal_row=best.copy()
            eq=operational[(operational.Controller=='Equal-Adapted') & (operational.Climate==climate) &
                           (operational.Year==year) & (operational.Scarcity_fraction==FRACTION)]
            assert len(eq)==1
            for metric in ['Yield_retention_pct','Worst_field_retention_pct','Irrigation']:
                assert np.isclose(equal_row[metric],float(eq.iloc[0][metric]),atol=1e-4,rtol=0), f'Equal control mismatch: {metric}'
            result=differential_evolution(objective,BOUNDS,seed=SEED,popsize=POP,
                maxiter=config['maxiter'],tol=0.,atol=0.,polish=False,x0=np.ones(16),workers=1,
                updating='immediate',strategy='best1bin',mutation=(.5,1.),recombination=.7)
            assert best['Yield_retention_pct']>=equal_y-1e-8
            best.update(Equal_seed_yield_pct=equal_y, Search_evaluations=n, DE_success=bool(result.success),
                        Search_runtime_s=time.perf_counter()-t)
            for b in range(4):
                for j,f in enumerate(FIELDS): best[f'Block{b+1}_{f}_weight']=best_w[b,j]
            rows.append(best); atomic_csv(pd.DataFrame(rows),partial)
            print(f'{climate} {year}: {n} candidates | yield {best["Yield_retention_pct"]:.4f}% | equal {equal_y:.4f}% ({len(rows)}/{len(cases)})',flush=True)
    finally: core.configure_reward(**REWARD)
    df=pd.DataFrame(rows); assert len(df)==len(cases)
    atomic_csv(df,out/'episodes.csv')
    metrics=['Yield_retention_pct','Worst_field_retention_pct','Jain','Irrigation','Budget_use_pct','Irrigation_pct_reference']
    annual=operational[operational.Scarcity_fraction==FRACTION].groupby(['Controller','Climate','Year'],as_index=False)[metrics].mean()
    annual=annual.merge(df[['Climate','Year']],on=['Climate','Year'],validate='many_to_one')
    combined=pd.concat([annual,df[['Controller','Climate','Year']+metrics]],ignore_index=True)
    atomic_csv(combined,out/'matched_climate_year.csv')
    climate=combined.groupby(['Controller','Climate'],as_index=False)[metrics].mean()
    macro=combined.groupby('Controller',as_index=False)[metrics].mean()
    atomic_csv(climate,out/'climate_summary.csv'); atomic_csv(macro,out/'macro_summary.csv')
    paired=annual.merge(df[['Climate','Year']+metrics],on=['Climate','Year'],suffixes=('_Operational','_PF'),validate='many_to_one')
    for m in metrics: paired['Delta_'+m]=paired[m+'_Operational']-paired[m+'_PF']
    atomic_csv(paired,out/'paired_differences.csv')
    print('\nMACRO SUMMARY — 40% historical budget\n'+macro.round(4).to_string(index=False))
    print('\nOFFLINE CLIMATE SUMMARY\n'+climate[climate.Controller=='Restricted-PF-Adapted'].round(4).to_string(index=False))
    print(f'Completed {len(df)}/{len(cases)} offline cases; runtime: {time.perf_counter()-start:.2f} s')
    print('Restricted finite search only. No policy training, no controller selection, no global optimality claim.')
    print('Saved:',out)

if __name__=='__main__': main()
