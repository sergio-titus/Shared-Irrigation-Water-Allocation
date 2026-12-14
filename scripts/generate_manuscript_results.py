"""Produce the three-controller manuscript tables and plots from archived results."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/statistical_analysis/tables'
OUT = ROOT / 'results/manuscript'
OUT.mkdir(parents=True, exist_ok=True)
NAMES = {'Equal-Adapted': 'Equal', 'Priority-Adapted': 'Priority', 'R4-Trained': 'PPO'}
BUDGETS = [.4, .6, 1.]
METRICS = ['Yield_retention_pct', 'Worst_field_retention_pct', 'Jain', 'Budget_use_pct']

def selected(name):
    df = pd.read_csv(DATA / name)
    df = df[df.Controller.isin(NAMES)].copy()
    df.Controller = df.Controller.map(NAMES)
    return df

macro = selected('macro_summary.csv')
climate = selected('climate_summary.csv')
for filename, cols in [('table1_controller_performance.csv', METRICS),
                       ('table2_irrigation_and_yield.csv', ['Irrigation_pct_reference', 'Yield_retention_pct'])]:
    table = macro.pivot(index='Controller', columns='Scarcity_fraction', values=cols)
    table = table.swaplevel(axis=1).reindex(columns=pd.MultiIndex.from_product([BUDGETS, cols])).reindex(list(NAMES.values()))
    table.to_csv(OUT / filename, float_format='%.6f')
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
for ax, metric, title, ylabel in zip(axes, METRICS[:2], ['a  Aggregate yield retention', 'b  Worst-field retention'], ['Yield retention (%)', 'Worst-field retention (%)']):
    for name, marker in zip(NAMES.values(), ['o', 's', '^']):
        rows = macro[macro.Controller.eq(name)].set_index('Scarcity_fraction').loc[BUDGETS]
        ax.plot([40,60,100], rows[metric], marker=marker, label=name)
    ax.set(xticks=[40,60,100], xticklabels=['40%','60%','100%'], xlabel='Historical budget', ylabel=ylabel)
    ax.set_title(title, loc='left'); ax.grid(alpha=.3)
axes[0].legend(frameon=False, loc='lower right')
fig.savefig(OUT/'figure3_controller_comparison.png',dpi=300,bbox_inches='tight'); plt.close(fig)
fig, axes = plt.subplots(1,3,figsize=(11,4),sharey=True,constrained_layout=True)
for ax, city in zip(axes,['Cotonou','Niamey','Tunis']):
    rows=climate[climate.Climate.eq(city)&climate.Scarcity_fraction.eq(.4)].set_index('Controller').loc[list(NAMES.values())]
    for i,(name,row) in enumerate(rows.iterrows()):
        y=2-i; color=f'C{i}'
        ax.plot([row.Worst_field_retention_pct,row.Yield_retention_pct],[y,y],color=color)
        ax.scatter(row.Yield_retention_pct,y,color=color,marker='o',label='Yield' if i==0 else None)
        ax.scatter(row.Worst_field_retention_pct,y,facecolors='none',edgecolors=color,marker='s',label='Worst field' if i==0 else None)
    ax.set(yticks=[2,1,0],yticklabels=list(NAMES.values()),xlabel='Retention (%)',title=city); ax.grid(axis='x',alpha=.3)
axes[0].legend(frameon=False,loc='lower left')
fig.savefig(OUT/'figure4_climate_comparison.png',dpi=300,bbox_inches='tight'); plt.close(fig)
# Figures 5–6 are reproduced by the full statistical analysis script.
print('Manuscript tables and data figures written to',OUT)
