# Statistical analysis package

This package is derived from the two uploaded archives. No training, simulations, or optimization were repeated.

- `statistical_report.md`: findings, complete aggregate tables, statistical methods and limitations.
- `tables/`: audited final results, climate-year metrics, descriptive and paired statistics, seed variation, latency, robust water-productivity summaries, dry-year and offline-search diagnostics.
- `development_tables/`: selected archived development results for the methods, results and discussion.
- `figures/`: ten candidate figures, vector SVG and 450 dpi PNG.
- `figure_captions.md` / `.csv`: proposed captions.
- `reproduce_analysis.py`: archive-only reproducible analysis and plotting code.

To reproduce the numeric tables and figures, install numpy, pandas and matplotlib, place the two original archives in the working directory and execute:

```
python reproduce_analysis.py --results revision_results_complete.zip --scripts revision_scripts_complete.zip --out revision_statistical_analysis_reproduced
```

The narrative report is a snapshot of the actual supplied archives, not a programmatically regenerated report for other datasets. The script was syntax-checked; the computations and plotting code were executed in the analysis environment. No change to the original experiment files is made.

All statistical inference is exploratory and conditional on the three fixed climates, seven final years and evaluated seeds. The 95% bootstrap intervals are unadjusted; Holm-adjusted tests are conservative because there are only seven year blocks. This is not an equivalence analysis. See the report for units, interpretation and limitations.
