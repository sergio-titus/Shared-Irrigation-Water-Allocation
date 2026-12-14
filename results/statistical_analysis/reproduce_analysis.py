#!/usr/bin/env python3
"""Reproduce the archive-only statistical audit, tables, and figures.
Requires Python 3.10+, numpy, pandas, matplotlib.
Does not run AquaCrop, train PPO, or perform optimization.
"""
from pathlib import Path
import argparse, zipfile, os, pandas as pd, numpy as np
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results', type=Path, default=Path('revision_results_complete.zip'))
parser.add_argument('--scripts', type=Path, default=Path('revision_scripts_complete.zip'))
parser.add_argument('--out', type=Path, default=Path('revision_statistical_analysis'))
args=parser.parse_args()
rz=zipfile.ZipFile(args.results)
sz=zipfile.ZipFile(args.scripts)

def readz(z,s):
    matches=[n for n in z.namelist() if n.replace('\\','/').endswith(s)]
    assert len(matches)==1,(s,matches)
    return z.read(matches[0])
def csv(s): return pd.read_csv(__import__('io').BytesIO(readz(rz,s)))
e=csv('final_revised_evaluation/full/episodes.csv')
o=csv('final_revised_offline/full/episodes.csv')

import json, hashlib
def js(s): return json.loads(readz(rz,s))
m=js('final_revised_ppo/full/training_manifest.json')

# audit data and hashes
sha=lambda b: hashlib.sha256(b).hexdigest()
integrity=js('final_revised_reference/integrity.json')
offcfg=js('final_revised_offline/full/configuration.json')
evcfg=js('final_revised_evaluation/full/configuration.json')
checks=[]
def check(name,passed,detail=''):
    checks.append(dict(Check=name,Passed=bool(passed),Detail=str(detail)))
for n,h in m['source_sha256'].items():
    check('Frozen source '+n,sha(readz(sz,'scripts/'+n))==h)
for n,h in integrity['checkpoint_sha256'].items():
    b=readz(rz,'final_revised_ppo/full/'+n)
    check('Checkpoint '+n,sha(b)==h and zipfile.ZipFile(__import__('io').BytesIO(b)).testzip() is None)
for n,s,h in [
('Training manifest','final_revised_ppo/full/training_manifest.json',integrity['training_manifest_sha256']),
('Validation ranking','ppo_temporal_validation/full/horizon_ranking.csv',m['validation_ranking_sha256']),
('Final reference','final_revised_reference/final_test_reference_by_climate_year.csv',integrity['reference_sha256']),
('Final field references','final_revised_reference/final_test_reference_fields.csv',integrity['fields_sha256']),
('Operational episode file','final_revised_evaluation/full/episodes.csv',offcfg['operational_sha256'])]:
    check(n,sha(readz(rz,s))==h)
check('Final evaluation source',sha(readz(sz,'scripts/evaluate_final_revised_controllers.py'))==offcfg['evaluation_source_sha256']==evcfg['evaluation_source_sha256'])
check('Offline evaluation source',sha(readz(sz,'scripts/evaluate_restricted_perfect_foresight.py'))==offcfg['source_sha256'])
d=csv('reference/development_reference_by_climate_year.csv')
r=csv('final_revised_reference/final_test_reference_by_climate_year.csv')
seeds=m['seeds']; climates=m['climates']; years=list(range(2019,2026)); fractions=[.4,.6,1.]
rules=list(evcfg['rule_modes'])
key=['Controller','Seed','Climate','Year','Scarcity_fraction']
expected={(l,s,c,y,f) for l in rules+['R4-Trained','R4-Untrained'] for s in (seeds if l.startswith('R4') else [42]) for c in climates for y in years for f in fractions}
check('Operational episode keys',len(e)==1827 and not e.duplicated(key).any() and set(e[key].itertuples(index=False,name=None))==expected)
check('Offline episode keys',len(o)==21 and not o.duplicated(key).any() and set(o[['Climate','Year']].itertuples(index=False,name=None))=={(c,y) for c in climates for y in years} and o.Scarcity_fraction.eq(.4).all())
check('Historical reference grid',len(d)==105 and set(d[['Climate','Year']].itertuples(index=False,name=None))=={(c,y) for c in climates for y in range(1984,2019)})
check('Final reference grid',len(r)==21 and set(r[['Climate','Year']].itertuples(index=False,name=None))=={(c,y) for c in climates for y in years})
a=pd.concat([e,o],ignore_index=True)
def diffcheck(name,x,y,tol=1e-6):
    err=np.max(np.abs(np.asarray(x)-np.asarray(y)))
    check(name,np.isfinite(err) and err<=tol, f'max abs difference {err:.3g}')
historical=d.groupby('Climate')['Total reference irrigation (mm)'].median()
diffcheck('Historical budgets',a.Budget,a.Climate.map(historical)*a.Scarcity_fraction)
diffcheck('Field irrigation accounting',a.Irrigation,a[[f'F{i}_irrigation' for i in range(1,5)]].sum(axis=1))
diffcheck('Field yield aggregation',a.Total_yield,a[[f'F{i}_yield' for i in range(1,5)]].sum(axis=1))
diffcheck('Yield retention',a.Yield_retention_pct,100*a.Total_yield/a.Reference_yield)
diffcheck('Worst-field retention',a.Worst_field_retention_pct,a[[f'F{i}_retention_pct' for i in range(1,5)]].min(axis=1))
diffcheck('Budget utilization',a.Budget_use_pct,100*a.Irrigation/a.Budget)
diffcheck('Realized reference irrigation fraction',a.Irrigation_pct_reference,100*a.Irrigation/a.Reference_irrigation)
check('Nonnegative and within seasonal budget',((a.Irrigation>=-1e-8)&(a.Irrigation<=a.Budget+1e-5)).all())
check('Rainfed zero irrigation',e.loc[e.Controller=='Rainfed','Irrigation'].eq(0).all())
ar=a.merge(r,on=['Climate','Year'],validate='many_to_one')
diffcheck('Reference yield joined',ar.Reference_yield,ar['Total reference yield (tonne/ha)'])
diffcheck('Reference irrigation joined',ar.Reference_irrigation,ar['Total reference irrigation (mm)'])
for i in range(1,5):
    diffcheck(f'F{i} retention',ar[f'F{i}_retention_pct'],100*ar[f'F{i}_yield']/ar[f'F{i}_reference_yield'])
ret=a[[f'F{i}_retention_pct' for i in range(1,5)]].to_numpy()/100

diffcheck('Jain index',a.Jain,ret.sum(1)**2/(4*(ret**2).sum(1)))
diffcheck('Squared yield loss',a.Squared_loss,((1-np.clip(ret,0,1))**2).mean(1))
diffcheck('Irrigation water productivity',a.Water_productivity,np.divide(a.Total_yield,a.Irrigation,out=np.zeros(len(a)),where=a.Irrigation>1e-12))
metrics=['Yield_retention_pct','Worst_field_retention_pct','Jain','Irrigation','Budget_use_pct','Irrigation_pct_reference']
groupkeys=['Controller','Scarcity_fraction','Climate','Year']
annual=a.groupby(groupkeys,as_index=False)[metrics].mean()
macro=annual.groupby(['Controller','Scarcity_fraction'],as_index=False)[metrics].mean()
oldmacro=csv('final_revised_evaluation/full/macro_summary.csv')
diffcheck('Operational macro summaries',macro[macro.Controller!='Restricted-PF-Adapted'].sort_values(['Controller','Scarcity_fraction'])[metrics],oldmacro.sort_values(['Controller','Scarcity_fraction'])[metrics])
check('All evaluated metrics finite',np.isfinite(a[metrics]).all().all())
check('Offline equal-weight inclusion', (o.Yield_retention_pct>=o.Equal_seed_yield_pct-1e-8).all(), f"search evaluations {o.Search_evaluations.sum()}")

assert all(c['Passed'] for c in checks), 'Archive integrity audit failed.'
w=csv('weather/may_october_climate_summary.csv')
tunis=w[(w.Site=='Tunis') & w.Year.isin(years)]

from itertools import product
out=args.out
out.mkdir(exist_ok=True)
tables=out/'tables'; tables.mkdir(exist_ok=True)
figs=out/'figures'; figs.mkdir(exist_ok=True)
pd.DataFrame(checks).to_csv(tables/'integrity_audit.csv',index=False)
annual.to_csv(tables/'climate_year_metrics.csv',index=False)
macro.to_csv(tables/'macro_summary.csv',index=False)
clim=annual.groupby(['Controller','Scarcity_fraction','Climate'],as_index=False)[metrics].mean()
clim.to_csv(tables/'climate_summary.csv',index=False)
des=[]
for (c,f),g in annual.groupby(['Controller','Scarcity_fraction']):
    for metric in metrics:
        v=g[metric]
        des.append([c,f,metric,len(v),v.mean(),v.std(ddof=1),v.median(),v.quantile(.25),v.quantile(.75),v.min(),v.max()])
pd.DataFrame(des,columns=['Controller','Scarcity_fraction','Metric','N_climate_years','Mean','SD','Median','Q1','Q3','Min','Max']).to_csv(tables/'descriptive_statistics.csv',index=False)
# contrasts defined for this retrospective analysis, not preregistered
contrasts=[('R4-Trained','R4-Untrained'),('R4-Trained','Constant-50%'),('R4-Trained','Priority-Adapted'),('R4-Trained','Priority-D60'),('R4-Trained','Equal-Adapted'),
           ('Priority-Adapted','Priority-D40'),('Equal-Adapted','Equal-D40'),('Priority-Adapted','Priority-D60'),
           ('Restricted-PF-Adapted','Priority-Adapted'),('Restricted-PF-Adapted','Equal-Adapted')]
statmetrics=['Yield_retention_pct','Worst_field_retention_pct','Jain','Irrigation','Budget_use_pct']
rng=np.random.default_rng(20261214)
bootidx=rng.integers(0,7,size=(50000,7))
signs=np.array(list(product([-1,1],repeat=7)))
def holm(pvalues):
    x=np.asarray(pvalues); n=len(x); order=np.argsort(x)
    adj=np.empty(n); adj[order]=np.minimum(1,np.maximum.accumulate((n-np.arange(n))*x[order]))
    return adj
rows=[]; differences=[]
for left,right in contrasts:
    for f in fractions:
        if left.startswith('Restricted') and f!=.4: continue
        aa=annual[(annual.Controller==left)&(annual.Scarcity_fraction==f)]
        bb=annual[(annual.Controller==right)&(annual.Scarcity_fraction==f)]
        q=aa.merge(bb,on=['Climate','Year','Scarcity_fraction'],suffixes=('_A','_B'),validate='one_to_one')
        assert len(q)==21
        for metric in statmetrics:
            delta=q[metric+'_A']-q[metric+'_B']
            dd=q[['Climate','Year']].assign(Difference=delta)
            annualdelta=dd.groupby('Year').Difference.mean().reindex(years).to_numpy()
            assert len(annualdelta)==7
            mean=annualdelta.mean()
            ci=np.quantile(annualdelta[bootidx].mean(axis=1),[.025,.975])
            null=(signs*annualdelta).mean(axis=1)
            pv=np.mean(np.abs(null)>=abs(mean)-1e-12)
            rows.append(dict(A=left,B=right,Scarcity_fraction=f,Metric=metric,N_climate_years=21,N_year_blocks=7,Mean_difference=mean,Median_climate_year_difference=delta.median(),SD_year_difference=annualdelta.std(ddof=1),CI95_low=ci[0],CI95_high=ci[1],P_exact_signflip=pv,Climate_year_positive=int((delta>1e-8).sum()),Climate_year_zero=int((abs(delta)<=1e-8).sum()),Climate_year_negative=int((delta<-1e-8).sum())))
            differences.append(dd.assign(A=left,B=right,Scarcity_fraction=f,Metric=metric))
stats=pd.DataFrame(rows)
stats['P_Holm_within_metric']=stats.groupby('Metric').P_exact_signflip.transform(holm)
stats.to_csv(tables/'paired_statistics.csv',index=False)
pd.concat(differences,ignore_index=True).to_csv(tables/'paired_climate_year_differences.csv',index=False)
# per-climate effect, descriptive not p-tests
pd.concat(differences,ignore_index=True).groupby(['A','B','Scarcity_fraction','Metric','Climate']).Difference.agg(['mean','median','std','min','max','count']).reset_index().to_csv(tables/'paired_climate_effects.csv',index=False)

# seed-level summaries and within-case seed variation
se=e[e.Controller.str.startswith('R4')].copy()
seedmacro=se.groupby(['Controller','Scarcity_fraction','Seed'],as_index=False)[metrics].mean()
seedmacro.to_csv(tables/'ppo_seed_macro_summary.csv',index=False)
seedrange=seedmacro.groupby(['Controller','Scarcity_fraction'])[metrics].agg(['mean','std','min','max'])
seedrange.columns=['_'.join(x) for x in seedrange.columns]
seedrange.reset_index().to_csv(tables/'ppo_seed_variability.csv',index=False)
seedpair=se[se.Controller=='R4-Trained'].merge(se[se.Controller=='R4-Untrained'],on=['Scarcity_fraction','Seed','Climate','Year'],suffixes=('_trained','_untrained'),validate='one_to_one')
for metric in metrics: seedpair['Delta_'+metric]=seedpair[metric+'_trained']-seedpair[metric+'_untrained']
seedpair[['Scarcity_fraction','Seed','Climate','Year']+['Delta_'+m for m in metrics]].to_csv(tables/'ppo_matched_seed_differences.csv',index=False)
print(seedrange[[('Yield_retention_pct_'+k) for k in ['std','min','max']]+[('Worst_field_retention_pct_'+k) for k in ['std','min','max']]].round(4))
# timing: mean and median of per-episode mean/median (not pooled daily latency)
lat=e.groupby(['Controller','Scarcity_fraction'],as_index=False).agg(Episodes=('Seed','size'),Median_episode_median_us=('Decision_median_us','median'),Q1_episode_median_us=('Decision_median_us',lambda x:x.quantile(.25)),Q3_episode_median_us=('Decision_median_us',lambda x:x.quantile(.75)),Mean_episode_mean_us=('Decision_mean_us','mean'),Max_episode_mean_us=('Decision_mean_us','max'))
lat.to_csv(tables/'decision_latency_summary.csv',index=False)
print(lat[lat.Scarcity_fraction==.4].round(3).to_string(index=False))
# irrigation-only WP undefined when I=0; seed average before climate-year aggregation
wp=a.copy()
wp['WP_defined']=wp.Irrigation>1e-12
wp['WP_ratio']=wp.Water_productivity.where(wp.WP_defined)
# use paired rainfed incremental metric on equal-area aggregate basis, convert t/ha/mm to kg/m3 factor 100
rain=e[e.Controller=='Rainfed'][['Climate','Year','Scarcity_fraction','Total_yield']].rename(columns={'Total_yield':'Rainfed_yield'})
wp=wp.merge(rain,on=['Climate','Year','Scarcity_fraction'],validate='many_to_one')
wp['Incremental_WP_kg_m3']=np.where(wp.WP_defined,100*(wp.Total_yield-wp.Rainfed_yield)/wp.Irrigation.replace(0,np.nan),np.nan)
wp['Gross_WP_kg_m3']=100*wp.WP_ratio
wpannual=wp.groupby(groupkeys,as_index=False).agg(Irrigation=('Irrigation','mean'),Total_yield=('Total_yield','mean'),Rainfed_yield=('Rainfed_yield','mean'),Gross_WP_kg_m3=('Gross_WP_kg_m3','mean'),Incremental_WP_kg_m3=('Incremental_WP_kg_m3','mean'),Positive_seed_count=('WP_defined','sum'),Seed_records=('Seed','size'))
wpannual.to_csv(tables/'water_productivity_climate_year.csv',index=False)
wprows=[]
for (c,f,cl),g in wpannual.groupby(['Controller','Scarcity_fraction','Climate']):
    v=g.Gross_WP_kg_m3.dropna(); z=g.Incremental_WP_kg_m3.dropna()
    water=g.Irrigation.sum()
    wprows.append(dict(Controller=c,Scarcity_fraction=f,Climate=cl,N_years=len(g),Years_positive_irrigation=len(v),Median_gross_WP_kg_m3=v.median(),Q1_gross_WP_kg_m3=v.quantile(.25),Q3_gross_WP_kg_m3=v.quantile(.75),Median_incremental_WP_kg_m3=z.median(),Gross_ratio_of_sums_kg_m3=100*g.Total_yield.sum()/water if water>0 else np.nan,Incremental_ratio_of_sums_kg_m3=100*(g.Total_yield-g.Rainfed_yield).sum()/water if water>0 else np.nan))
pd.DataFrame(wprows).to_csv(tables/'water_productivity_by_climate.csv',index=False)
# dry-year weather and actual performance; weather dryness defined May-Oct rain/ET0, not model season
histw=w[(w.Site=='Tunis')&w.Year.between(1984,2018)]
dry=tunis.copy().sort_values('SeasonRain_ET0_ratio')
dry['Dryness_rank_2019_2025']=np.arange(1,8)
dry['Historical_percentile_pct']=dry.SeasonRain_ET0_ratio.map(lambda x:100*(histw.SeasonRain_ET0_ratio<=x).mean())
td=annual[(annual.Climate=='Tunis')&(annual.Scarcity_fraction==.4)]
for mtr in ['Yield_retention_pct','Worst_field_retention_pct','Budget_use_pct']:
    v=td.pivot(index='Year',columns='Controller',values=mtr).add_prefix(mtr+'__').reset_index()
    dry=dry.merge(v,on='Year',validate='one_to_one')
dry.to_csv(tables/'tunis_dry_year_analysis.csv',index=False)
print(dry[['Year','SeasonRain_mm','SeasonET0_mm','SeasonRain_ET0_ratio','Historical_percentile_pct','Yield_retention_pct__Priority-Adapted','Yield_retention_pct__R4-Trained','Worst_field_retention_pct__Priority-Adapted','Worst_field_retention_pct__R4-Trained']].round(3).to_string(index=False))
# check yearly best PF vs other controllers
pf=annual[annual.Controller=='Restricted-PF-Adapted'].set_index(['Climate','Year'])
allop=annual[(annual.Scarcity_fraction==.4)&(annual.Controller!='Restricted-PF-Adapted')]
comp=allop.join(pf[['Yield_retention_pct']].rename(columns={'Yield_retention_pct':'PF_yield'}),on=['Climate','Year'])
print("operational > PF",comp[comp.Yield_retention_pct>comp.PF_yield+1e-8][['Controller','Climate','Year','Yield_retention_pct','PF_yield']].to_string(index=False))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130,'savefig.dpi':450,'svg.fonttype':'none','axes.linewidth':.8,'xtick.major.size':3,'ytick.major.size':3})
# consistent colorblind-friendly palette
colors={'Priority-Adapted':'#0072B2','Equal-Adapted':'#56B4E9','R4-Trained':'#D55E00','R4-Untrained':'#CC79A7','Constant-50%':'#009E73','Priority-D60':'#E69F00','Equal-D60':'#8C6D31','Priority-D40':'#666666','Equal-D40':'#999999','BAA':'#6A51A3','Rainfed':'#242424','Restricted-PF-Adapted':'#332288'}
short={'Priority-Adapted':'Priority-A','Equal-Adapted':'Equal-A','R4-Trained':'PPO trained','R4-Untrained':'PPO untrained','Constant-50%':'Constant-50%','Priority-D60':'Priority-D60','Equal-D60':'Equal-D60','Priority-D40':'Priority-D40','Equal-D40':'Equal-D40','BAA':'BAA','Rainfed':'Rainfed','Restricted-PF-Adapted':'Restricted PF'}
clcolors=dict(zip(climates,['#009E73','#E69F00','#0072B2']))
fig_index=[]
def finish(fig,name,caption):
    fig.savefig(figs/(name+'.png'),bbox_inches='tight',pad_inches=.08,dpi=450,facecolor='white')
    fig.savefig(figs/(name+'.svg'),bbox_inches='tight',pad_inches=.08,facecolor='white')
    fig_index.append((name,caption))
    plt.close(fig)
def grid(ax,axis='y'):
    ax.grid(axis=axis,color='#dedede',lw=.5,zorder=0)
def panel(ax,t): ax.set_title(t,loc='left',fontweight='medium')
def legend_top(fig,handles,ncol=3):
    fig.legend(handles=handles,loc='upper center',ncol=ncol,frameon=False,bbox_to_anchor=(.5,1.01))
sel=['Priority-Adapted','Priority-D60','Constant-50%','R4-Trained','R4-Untrained','Restricted-PF-Adapted']
# Fig 1 reference sensitivity
ref=csv('reference_irrigation_analysis/climate_summary.csv')
fig,axs=plt.subplots(1,2,figsize=(7.3,3.1),layout='constrained')
for c in climates:
    g=ref[ref.Climate==c].sort_values('SMT')
    axs[0].plot(np.arange(len(g)),g.Mean_yield_retention,'o-',label=c,c=clcolors[c],ms=3)
    axs[1].plot(np.arange(len(g)),g.Mean_irrigation_applied,'o-',label=c,c=clcolors[c],ms=3)
for ax in axs:
    ax.set_xticks(range(8),['RF','40','50','60','70','80','90','100'])
    ax.set_xlabel('Soil moisture target (%)')
    ax.set_ylim(-3,105); grid(ax)
axs[0].set_ylabel('Yield retention (%)'); axs[1].set_ylabel('Irrigation relative to SMT100 (%)')
panel(axs[0],'a  Yield response');panel(axs[1],'b  Irrigation requirement')
axs[0].legend(frameon=False,loc='lower right')
finish(fig,'F01_reference_sensitivity','Independent AquaCrop reference sensitivity, 1984–2018 (35 years per climate, four staggered fields). RF denotes rainfed; SMT100 is the realized full-irrigation reference. Ratios are means of climate-year ratios.')
# Fig 2 depletion threshold
thr=csv('depletion_sensitivity/full/climate_summary.csv')
fig,axs=plt.subplots(2,3,figsize=(7.5,4.8),layout='constrained',sharex=True)
for j,c in enumerate(climates):
    for i,met in enumerate(['Yield_retention_pct','Budget_use_pct']):
        ax=axs[i,j]
        for rule,ls,mark in [('Equal','-','o'),('Priority','--','s')]:
            g=thr[(thr.Climate==c)&(thr.Controller==rule)].sort_values('Threshold')
            ax.plot(g.Threshold*100,g[met],linestyle=ls,marker=mark,ms=3.5,c='#0072B2' if rule=='Equal' else '#D55E00',label=rule)
        ax.set_xticks([20,30,40,50,60]); grid(ax)
        if i==0: panel(ax,c); ax.set_ylim(35,103)
        if i==1: ax.set_xlabel('Depletion trigger (%)'); ax.set_ylim(-3,105)
        if j==0: ax.set_ylabel('Yield retention (%)' if i==0 else 'Budget use (%)')
axs[0,0].legend(loc='lower left',frameon=False)
finish(fig,'F02_depletion_sensitivity','Development validation (1998–2018, expanding historical windows), 40% historical budget. The threshold is a depletion/TAW trigger, not an SMT target.')
# Fig 3 learning and initialization
init=csv('ppo_initialization_controls/full/macro_summary.csv').set_index('Variant')
tem=csv('ppo_temporal_validation/full/macro_summary.csv')
fig,axs=plt.subplots(1,2,figsize=(7.3,3.2),layout='constrained')
xx=np.arange(2); width=.32
for j,(met,label) in enumerate([('Yield_retention_pct','Yield'),('Worst_field_retention_pct','Worst field')]):
    ax=axs[j]
    u=[init.loc['R1_Untrained',met],init.loc['R4_Untrained',met]]
    t=[init.loc['R1_Trained_8192',met],init.loc['R4_Trained_8192',met]]
    ax.bar(xx-width/2,u,width,label='Untrained',color='#777777')
    ax.bar(xx+width/2,t,width,label='8,192 steps',color='#D55E00')
    ax.axhline(init.loc['Constant_50pct',met],color='#009E73',ls='--',lw=1.3,label='Constant-50%')
    ax.set_xticks(xx,['Original [0,1]','Symmetric [−1,1]'])
    ax.set_ylim(0,105); ax.set_ylabel('Retention (%)'); grid(ax)
    panel(ax,('a  ' if j==0 else 'b  ')+label)
axs[0].legend(loc='lower left',frameon=False)
finish(fig,'F03_initialization_control','Initialization controls on Fold 1 (1998–2004), two seeds. Original action range [0,1] versus symmetric [−1,1] mapped to [0,1], both with R1 reward and adapted request thresholds.')
# Fig4 temporal validation
fold=csv('ppo_temporal_validation/full/fold_summary.csv')
fig,axs=plt.subplots(1,2,figsize=(7.3,3.1),layout='constrained')
for ax,met,tt in zip(axs,['Yield_retention_pct','Worst_field_retention_pct'],['a  Yield','b  Worst field']):
    for variant,lab,c,marker in [('Constant_50pct','Constant-50%','#009E73','s'),('R4_Untrained','Untrained PPO','#CC79A7','^'),('R4_Symmetric','Trained PPO','#D55E00','o')]:
        g=fold[(fold.Variant==variant)&((fold.Timesteps==8192) if variant=='R4_Symmetric' else (fold.Timesteps==0))]
        ax.plot(g.Fold,g[met],marker=marker,ls='-',lw=1.3,ms=4,c=c,label=lab)
    ax.set_xticks([1,2,3],['1998–04','2005–11','2012–18'])
    ax.set_xlabel('Validation period'); ax.set_ylabel('Retention (%)'); grid(ax); panel(ax,tt)
axs[0].legend(frameon=False,loc='lower right')
finish(fig,'F04_temporal_validation','Three expanding-window development folds at 40% budget, two seeds. Trained PPO at selected 8,192 timesteps; thresholds selected using development results.')
# Fig5 final comparison by water scenarios all operational controller performance
order=macro[macro.Scarcity_fraction==.4].sort_values('Yield_retention_pct',ascending=True).Controller.tolist()
fig,axs=plt.subplots(1,3,figsize=(10.3,4.7),layout='constrained',sharey=True)
for ax,f in zip(axs,fractions):
    g=macro[macro.Scarcity_fraction==f].set_index('Controller')
    for i,c in enumerate(order):
        if c not in g.index: continue
        ax.plot(g.loc[c,'Yield_retention_pct'],i,'o',c=colors[c],ms=5,zorder=3)
        ax.plot(g.loc[c,'Worst_field_retention_pct'],i,'s',mfc='none',mec=colors[c],ms=5,zorder=3)
        ax.hlines(i,g.loc[c,'Worst_field_retention_pct'],g.loc[c,'Yield_retention_pct'],color=colors[c],alpha=.65,lw=1)
    ax.set_yticks(np.arange(len(order)),[short[c] for c in order])
    ax.set_xlim(55,101);ax.set_xlabel('Retention (%)');grid(ax,'x')
    panel(ax,f'{int(f*100)}% historical budget')
axs[0].legend(handles=[Line2D([0],[0],marker='o',color='black',ls='none',label='Aggregate yield'),Line2D([0],[0],marker='s',mfc='none',mec='black',ls='none',label='Worst field')],frameon=False,loc='lower right')
finish(fig,'F05_final_controller_comparison','Final test (2019–2025): mean retention across 21 climate-year cases per budget, PPO averaged over ten seeds first. PF evaluated at 40% only.')
# Fig6 tradeoff 40% and 60/100
fig,axs=plt.subplots(1,3,figsize=(10.4,3.3),layout='constrained',sharey=True)
plotset=['Priority-Adapted','Equal-Adapted','R4-Trained','R4-Untrained','Constant-50%','Priority-D60','Priority-D40','BAA','Restricted-PF-Adapted']
marks=['o','s','D','^','v','P','X','<','*']
for ax,f in zip(axs,fractions):
    g=macro[macro.Scarcity_fraction==f].set_index('Controller')
    for c,mk in zip(plotset,marks):
        if c in g.index:
            ax.scatter(g.loc[c,'Irrigation_pct_reference'],g.loc[c,'Yield_retention_pct'],c=colors[c],marker=mk,s=40,edgecolors='white',linewidth=.4,label=short[c],zorder=3)
    ax.set_xlabel('Irrigation / realized reference (%)');ax.set_ylim(89,100)
    grid(ax);panel(ax,f'{int(f*100)}% budget')
axs[0].set_ylabel('Yield retention (%)')
# legend outside bottom using constrained layout workaround
handles=[Line2D([0],[0],marker=mk,linestyle='none',color=colors[c],label=short[c],markersize=5) for c,mk in zip(plotset,marks)]
# set separate legend for plot group above using manual subplots adjustment
fig.set_layout_engine(None);fig.subplots_adjust(left=.07,right=.99,bottom=.18,top=.73,wspace=.23)
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1.03),ncol=5,frameon=False)
finish(fig,'F06_water_yield_tradeoff','Final test trade-off among selected irrigating controllers. Irrigation percentages are relative to realized fully irrigated reference, averaged as climate-year ratios. Rainfed and some duplicate rule variants omitted for legibility.')
# Fig7 climate-specific 40%
fig,axs=plt.subplots(1,3,figsize=(10.0,3.5),layout='constrained',sharey=True)
ord2=['Priority-D60','Constant-50%','R4-Trained','R4-Untrained','Equal-Adapted','Priority-Adapted','Restricted-PF-Adapted']
for ax,c in zip(axs,climates):
    g=clim[(clim.Scarcity_fraction==.4)&(clim.Climate==c)].set_index('Controller')
    for i,k in enumerate(ord2):
        v=g.loc[k,'Yield_retention_pct']; z=g.loc[k,'Worst_field_retention_pct']
        ax.hlines(i,z,v,color=colors[k],lw=1)
        ax.plot(v,i,'o',c=colors[k],ms=5);ax.plot(z,i,'s',mfc='none',mec=colors[k],ms=5)
    ax.set_yticks(range(len(ord2)),[short[x] for x in ord2]);ax.set_xlim(55,101);ax.set_xlabel('Retention (%)');grid(ax,'x');panel(ax,c)
axs[0].legend(handles=[Line2D([0],[0],marker='o',color='black',ls='none',label='Yield'),Line2D([0],[0],marker='s',mfc='none',mec='black',ls='none',label='Worst field')],frameon=False,loc='lower left')
finish(fig,'F07_climate_specific_final','Selected controllers at the 40% historical budget, by climate. Means over seven years; PPO seed means are computed first.')
# Fig8 Tunis dry years
fig,axs=plt.subplots(2,1,figsize=(7.3,5.0),layout='constrained',sharex=True,gridspec_kw={'height_ratios':[1,1.6]})
dw=dry.sort_values('Year')
axs[0].bar(dw.Year,dw.SeasonRain_ET0_ratio,color='#56B4E9')
axs[0].axhline(histw.SeasonRain_ET0_ratio.median(),ls='--',c='#444444',label='1984–2018 median')
axs[0].set_ylabel('Rain / ET₀');grid(axs[0]);panel(axs[0],'a  May–October climatic water availability');axs[0].legend(frameon=False)
for c in ['Priority-Adapted','R4-Trained','Constant-50%','Restricted-PF-Adapted']:
    axs[1].plot(dw.Year,dw['Yield_retention_pct__'+c],'o-',ms=4,lw=1.4,c=colors[c],label=short[c])
axs[1].set_ylabel('Yield retention (%)');axs[1].set_xlabel('Evaluation year');axs[1].set_xticks(years);axs[1].set_ylim(60,100);grid(axs[1]);panel(axs[1],'b  Agricultural performance, 40% budget');axs[1].legend(ncol=2,frameon=False,loc='lower right')
finish(fig,'F08_tunis_dry_years','Tunis, 2019–2025. May–October precipitation divided by reference evapotranspiration is a descriptive dryness index; it does not capture crop-stage timing. Retention values are paired with the same years.')
# Fig9 paired effects
fig,axs=plt.subplots(1,2,figsize=(8.1,4.5),layout='constrained',sharey=True)
pairs=['R4-Untrained','Constant-50%','Priority-Adapted']
items=[(b,f) for b in pairs for f in fractions]
for ax,met,tt in zip(axs,statmetrics[:2],['a  Yield retention','b  Worst-field retention']):
    sub=stats[(stats.A=='R4-Trained')&(stats.Metric==met)].set_index(['B','Scarcity_fraction'])
    for i,(b,f) in enumerate(items):
        rr=sub.loc[(b,f)]
        x=rr.Mean_difference
        ax.errorbar(x,i,xerr=[[x-rr.CI95_low],[rr.CI95_high-x]],fmt='o',c=colors[b],ms=4,capsize=2,lw=1)
    ax.axvline(0,ls='--',c='#777777',lw=.8);ax.set_yticks(range(len(items)),[f'{short[b]} · {int(f*100)}%' for b,f in items])
    ax.invert_yaxis() if ax is axs[0] else None
    ax.set_xlabel('Trained PPO − comparator (pp)');grid(ax,'x');panel(ax,tt)
finish(fig,'F09_paired_ppo_effects','Paired mean effects for trained PPO against three controls. Error bars are unadjusted 95% percentile bootstrap intervals resampling seven calendar-year blocks (50,000 resamples), conditional on fixed sites and evaluated seeds. These are exploratory, not equivalence bounds.')
# Fig 10 stages & action
stage=csv('ppo_field_diagnostics/full/corrected_stage_allocations.csv')
fd=csv('ppo_field_diagnostics/full/field_policy_diagnostics.csv')
fig,axs=plt.subplots(1,2,figsize=(7.6,3.3),layout='constrained')
vv=['Priority-Adapted','R0_Original','R1_NoWP']; lab=['Priority-A','PPO R0','PPO R1']; col=['#0072B2','#777777','#D55E00']
x=np.arange(4); ww=.25
for j,(v,l,c) in enumerate(zip(vv,lab,col)):
    g=stage[stage.Variant==v].sort_values('Stage')
    axs[0].bar(x+(j-1)*ww,g.Mean_allocation,ww,color=c,label=l)
axs[0].set_xticks(x,['Initial','Develop.','Mid','Late']);axs[0].set_ylabel('Combined irrigation (mm)');panel(axs[0],'a  Irrigation timing');grid(axs[0]);axs[0].legend(frameon=False)
for j,(v,l,c) in enumerate(zip(vv[1:],lab[1:],col[1:])):
    g=fd[fd.Variant==v].sort_values('Field')
    axs[1].bar(x+(j-.5)*.34,g.Raw_negative_pct,.34,color=c,label=l)
axs[1].set_xticks(x,['F1','F2','F3','F4']);axs[1].set_ylabel('Negative raw actions (%)');panel(axs[1],'b  Action clipping');grid(axs[1]);axs[1].legend(frameon=False)
finish(fig,'F10_policy_diagnostics','Tunis Fold-1 replays at 51,200 steps, original action representation. Stage allocations use zero-filled stage means; clipping frequencies are means of eligible field-episode frequencies. These are descriptive diagnostics, not causal estimates.')
print('Saved',len(fig_index),'figures,',sum(f.stat().st_size for f in figs.iterdir())/1e6,'MB')
# create supplementary tables for all development investigations
supp=out/'development_tables'; supp.mkdir(exist_ok=True)
sources={
'reference_sensitivity.csv':'reference_irrigation_analysis/climate_summary.csv',
'reference_reproducibility.csv':'reference_irrigation_analysis/reference_reproducibility.csv',
'water_flux_comparison.csv':'agronomic_water_balance/paired_water_flux_summary.csv',
'constant_depletion_sensitivity.csv':'depletion_sensitivity/full/climate_summary.csv',
'stage_threshold_sensitivity.csv':'depletion_stage_sensitivity/full/climate_summary.csv',
'stage_threshold_macro.csv':'depletion_stage_sensitivity/full/macro_summary.csv',
'budget_exhaustion.csv':'depletion_sensitivity/full/budget_exhaustion_summary.csv',
'budget_aware_comparison.csv':'budget_aware_comparison/full/climate_summary.csv',
'ppo_action_space.csv':'ppo_action_space_pilot/full/macro_summary.csv',
'ppo_reward_ablation.csv':'ppo_reward_ablation/full/macro_summary.csv',
'ppo_extended_horizon.csv':'ppo_extended_horizon/full/macro_summary.csv',
'ppo_targeted_improvements.csv':'ppo_targeted_improvements/full/both/macro_summary.csv',
'ppo_field_clipping.csv':'ppo_field_diagnostics/full/field_policy_diagnostics.csv',
'ppo_growth_stage_allocation.csv':'ppo_field_diagnostics/full/corrected_stage_allocations.csv',
'ppo_initialization.csv':'ppo_initialization_controls/full/macro_summary.csv',
'ppo_temporal_validation.csv':'ppo_temporal_validation/full/fold_summary.csv',
'ppo_temporal_validation_macro.csv':'ppo_temporal_validation/full/macro_summary.csv',
'ppo_training_summary.csv':'final_revised_ppo/full/training_summary.csv',
}
for n,s in sources.items():
    (supp/n).write_bytes(readz(rz,s))
# actual caption index
pd.DataFrame(fig_index,columns=['Figure','Caption']).to_csv(out/'figure_captions.csv',index=False)
(out/'figure_captions.md').write_text('# Figure captions\n\n'+'\n\n'.join(f'**{n.replace("_"," ")}.** {cap}' for n,cap in fig_index),encoding='utf-8')
# Reference and baseline diagnostic table
refs=r[['Climate','Year','Total reference yield (tonne/ha)','Total reference irrigation (mm)']].copy()
refs['Historical_median_irrigation_mm']=refs.Climate.map(historical)
for f in fractions:
    refs[f'Historical_budget_{int(f*100)}pct_mm']=f*refs.Historical_median_irrigation_mm
refs.to_csv(tables/'final_reference_and_budgets.csv',index=False)
# PF search diagnostic
o[['Climate','Year','Search_evaluations','DE_success','Search_runtime_s','Equal_seed_yield_pct','Yield_retention_pct']].to_csv(tables/'offline_search_diagnostics.csv',index=False)

print(f"Audit: {sum(c['Passed'] for c in checks)}/{len(checks)}; output: {out}")
