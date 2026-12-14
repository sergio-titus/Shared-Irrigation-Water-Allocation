"""Frozen final evaluation, part A: retrospective SMT100 references only."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from aquacrop import AquaCropModel, Soil, Crop, InitialWaterContent, IrrigationManagement
import multiclimate_optimization_core as core
from train_final_revised_ppo import SEEDS, HORIZON, YEARS, sha

BASE = Path('results/multiclimate_extension')
TRAIN = BASE / 'final_revised_ppo/full'
OUT = BASE / 'final_revised_reference'
TEST = list(range(2019, 2026))

def verify_frozen_training():
    manifest = json.loads((TRAIN/'training_manifest.json').read_text())
    assert manifest['variant'] == 'R4_Symmetric'
    assert manifest['years'] == YEARS and manifest['seeds'] == SEEDS
    assert manifest['timesteps'] == HORIZON and manifest['smoke'] is False
    assert manifest['holdout_access'] is False and manifest['seed_selection'] is False
    assert manifest['holdout_years'] == TEST
    scripts = Path(__file__).resolve().parent
    for name, digest in manifest['source_sha256'].items():
        assert sha(scripts/name) == digest, f'Frozen source changed: {name}'
    assert sha(BASE/'ppo_temporal_validation/full/horizon_ranking.csv') == manifest['validation_ranking_sha256']
    summary = pd.read_csv(TRAIN/'training_summary.csv')
    assert len(summary) == len(SEEDS) and set(summary.Seed) == set(SEEDS)
    assert (summary.Actual_timesteps == HORIZON).all()
    assert summary.Holdout_used.astype(str).str.lower().eq('false').all()
    hashes = {}
    for seed in SEEDS:
        name = f'R4_seed{seed}_{HORIZON}'
        receipt = json.loads((TRAIN/(name+'.json')).read_text())
        digest = sha(TRAIN/(name+'.zip'))
        assert receipt['SHA256'] == digest
        assert receipt['Seed'] == seed and receipt['Actual_timesteps'] == HORIZON
        assert receipt['Holdout_used'] is False
        assert summary.loc[summary.Seed==seed,'SHA256'].iloc[0] == digest
        hashes[name+'.zip'] = digest
    return dict(training_manifest_sha256=sha(TRAIN/'training_manifest.json'), checkpoint_sha256=hashes)

def main():
    start = time.perf_counter()
    frozen = verify_frozen_training()
    print('Frozen training sources and ten checkpoints: PASS')
    OUT.mkdir(parents=True, exist_ok=True)
    config = dict(**frozen, years=TEST, climates=core.CLIMATES, fields=core.FIELD_CONFIGS,
                  reference='SMT100', soil='SandyLoam', crop='Maize', initial_water='FC',
                  max_daily_field_irrigation=25, max_seasonal_field_irrigation=10000,
                  reference_use='Retrospective evaluation only; never historical budget or observation normalization')
    path = OUT/'configuration.json'
    if path.exists():
        assert json.loads(path.read_text()) == config, 'Existing reference configuration differs.'
    else:
        path.write_text(json.dumps(config,indent=2),encoding='utf-8')
    fields=[]
    annual=[]
    for climate in core.CLIMATES:
        weather=core.WEATHER_BY_CLIMATE[climate]
        for year in TEST:
            days=pd.date_range(f'{year}-05-01',f'{year}-10-31')
            selected=weather.loc[weather.Date.between(days[0],days[-1])]
            assert not selected.Date.duplicated().any()
            assert set(selected.Date)==set(days), f'Missing weather: {climate} {year}'
            assert np.isfinite(selected[['MinTemp','MaxTemp','Precipitation','ReferenceET']].to_numpy()).all()
            row={'Climate':climate,'Year':year,'Split':'Final_test'}
            for cfg in core.FIELD_CONFIGS:
                field=cfg['field']
                model=AquaCropModel(sim_start_time=f'{year}/05/01',sim_end_time=f'{year}/10/31',
                    weather_df=weather.copy(),soil=Soil(soil_type='SandyLoam'),
                    crop=Crop('Maize',planting_date=cfg['planting_date']),
                    initial_water_content=InitialWaterContent(value=['FC']),
                    irrigation_management=IrrigationManagement(irrigation_method=1,SMT=[100]*4,MaxIrr=25,MaxIrrSeason=10000))
                model.run_model(till_termination=True)
                result=model.get_simulation_results()
                assert isinstance(result,pd.DataFrame) and len(result)==1
                y=float(result.iloc[0]['Dry yield (tonne/ha)'])
                i=float(result.iloc[0]['Seasonal irrigation (mm)'])
                assert np.isfinite([y,i]).all() and y>=0 and i>=0
                fields.append(dict(Climate=climate,Year=year,Field=field,Planting_date=cfg['planting_date'],Reference_yield_t_ha=y,Reference_irrigation_mm=i))
                row[field+'_reference_yield']=y
                row[field+'_reference_irrigation']=i
            row['Total reference yield (tonne/ha)']=sum(row[f+'_reference_yield'] for f in core.FIELD_NAMES)
            row['Total reference irrigation (mm)']=sum(row[f+'_reference_irrigation'] for f in core.FIELD_NAMES)
            assert row['Total reference yield (tonne/ha)']>0
            annual.append(row)
            print(f'{climate} {year}: reference complete',flush=True)
    f=pd.DataFrame(fields); a=pd.DataFrame(annual)
    assert len(f)==84 and len(a)==21 and not a.duplicated(['Climate','Year']).any()
    assert not f.duplicated(['Climate','Year','Field']).any()
    f.to_csv(OUT/'final_test_reference_fields.csv',index=False)
    a.to_csv(OUT/'final_test_reference_by_climate_year.csv',index=False)
    summary=a.groupby('Climate',as_index=False).agg(Years=('Year','size'),Mean_reference_yield=('Total reference yield (tonne/ha)','mean'),Mean_reference_irrigation=('Total reference irrigation (mm)','mean'))
    summary.to_csv(OUT/'climate_summary.csv',index=False)
    integrity=dict(**frozen, reference_sha256=sha(OUT/'final_test_reference_by_climate_year.csv'), fields_sha256=sha(OUT/'final_test_reference_fields.csv'), climate_years=len(a), field_seasons=len(f), ppo_training=False, controller_evaluation=False)
    (OUT/'integrity.json').write_text(json.dumps(integrity,indent=2),encoding='utf-8')
    print('\nCLIMATE SUMMARY\n'+summary.round(4).to_string(index=False))
    print(f'Completed {len(f)}/84 reference simulations; runtime: {time.perf_counter()-start:.2f} s')
    print('No training; no controller evaluation; development reference unchanged.')
    print('Saved:',OUT)

if __name__=='__main__':
    main()
