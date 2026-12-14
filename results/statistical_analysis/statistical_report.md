# Final statistical analysis — revised shared irrigation allocation study

**Scope.** Archived output only; no crop simulation, PPO training, optimizer run, or controller changes were performed in this analysis. The final evaluation period is 2019–2025, previously used in the submitted study; it was excluded from training and tuning in the revised pipeline. The sites and crop/soil assumptions are fixed. Generalization to other sites, soils, crops, or operating conditions is not established.

## 1. Data and reproducibility

49/49 integrity checks passed. The operational file contains exactly 1,827 episodes (9 deterministic policies × 63 cases, plus 2 neural-policy types × 10 seeds × 63 cases). The restricted offline file contains 21 additional cases at 40% budget. Ten PPO checkpoints, seven frozen source files, reference files, selected horizon, and final evaluation/optimization source checksums match the manifests. The maximum seasonal budget reconstruction discrepancy is 2.27e−13 mm, and the maximum summed-field irrigation discrepancy is 9.09e−13 mm. These are archive-level checks, not independent execution or field validation. Daily capacity checks were performed by the archived evaluation script, but final episode data cannot independently reconstruct each day's capacity. Frozen source checksums cover the files in the manifest, not every dependency.

### Metric definitions

For field i, retention r_i = y_i/y_i(ref). Aggregate retention = 100 × sum(y_i)/sum(y_i(ref)); worst field = 100 × min(r_i); Jain = (sum r_i)^2/[4 sum(r_i²)] with zero-denominator handling; squared loss = mean[(1−clip(r_i,0,1))²]. Seasonal irrigation is summed across the four fields. The seasonal budget B(c,f)=f × median of historical combined SMT100 irrigation for climate c, 1984–2018. Budget use = 100 I/B; reference irrigation fraction = 100 I/I(ref) with realized test-season reference only as a retrospective denominator.

Combined field depths are sums of per-field mm, not a single field depth or a volumetric quantity. The sum of four per-field yield rates (tonne/ha) is an aggregate index, not the mean yield per hectare; under equal field areas, divide by four for mean yield rate. Retention ratios are unaffected. Volume interpretation requires field areas; equal-area interpretation is implicit in the depth/yield aggregation.

## 2. Statistical method

PPO and untrained-policy records were averaged across the ten fixed seeds within each climate-year-scenario. All controllers then have one value per climate-year-scenario. Descriptive statistics use 21 climate-years per scenario; no seed is counted as a new weather realization. Paired contrasts use the same climates, years and budget scenario. To account for possible dependence of climates within a calendar year, three climate differences were averaged within each year, giving seven paired year blocks. Percentile 95% intervals use 50,000 bootstrap resamples of those seven blocks (seed 20261214); these intervals are unadjusted, conditional on the fixed climates and evaluated seeds, and approximate with only seven years. Exact two-sided sign-flip tests enumerate all 128 signs for the seven year-level differences, under a symmetry/exchangeability assumption. Possible dependence between years is not modeled. Holm adjustment covers 26 contrasts/scenarios within each of five metrics, with 130 tests total. The contrast family is retrospective/exploratory, not preregistered. With seven blocks the smallest possible two-sided raw p-value is 0.015625, and 26-test Holm correction cannot reach 0.05 at that resolution. Consequently, do not use non-rejection as proof of equivalence or absence of a meaningful effect. Report point differences and uncertainty with explicit limitations. Wins/ties/losses in paired_statistics.csv are descriptive counts over 21 climate-years, with a 1e−8 numerical tolerance.

## 3. Final aggregate results



### 40% historical budget

| Controller            |   Yield (%) |   Worst (%) |   Jain |   Irrigation (combined mm) |   Budget use (%) |   Reference irrigation (%) |
|:----------------------|------------:|------------:|-------:|---------------------------:|-----------------:|---------------------------:|
| Restricted-PF-Adapted |     94.3392 |     90.5171 | 0.9946 |                   709.5779 |          65.9865 |                    25.1913 |
| Priority-Adapted      |     93.9349 |     89.7686 | 0.9933 |                   710.9883 |          66.1449 |                    25.2635 |
| Equal-Adapted         |     93.8703 |     89.7269 | 0.9940 |                   708.6241 |          65.8793 |                    25.1424 |
| R4-Untrained          |     93.6867 |     89.6447 | 0.9931 |                   701.2526 |          65.0513 |                    24.7734 |
| R4-Trained            |     93.6599 |     89.4988 | 0.9931 |                   700.5784 |          64.9755 |                    24.7439 |
| Constant-50%          |     93.6030 |     89.6169 | 0.9930 |                   701.5546 |          65.0852 |                    24.7873 |
| Priority-D60          |     92.9344 |     88.3398 | 0.9932 |                   557.7122 |          48.9273 |                    18.6008 |
| Equal-D60             |     92.8632 |     88.2781 | 0.9939 |                   556.5217 |          48.7936 |                    18.5506 |
| Priority-D40          |     91.0169 |     86.2808 | 0.9825 |                   697.9076 |          67.4251 |                    25.3539 |
| Equal-D40             |     90.9292 |     85.9565 | 0.9833 |                   695.3119 |          67.1335 |                    25.2386 |
| BAA                   |     90.2206 |     87.7050 | 0.9970 |                   595.1871 |          58.9417 |                    21.8978 |
| Rainfed               |     64.0835 |     59.0029 | 0.9340 |                     0.0000 |           0.0000 |                     0.0000 |


### 60% historical budget

| Controller       |   Yield (%) |   Worst (%) |   Jain |   Irrigation (combined mm) |   Budget use (%) |   Reference irrigation (%) |
|:-----------------|------------:|------------:|-------:|---------------------------:|-----------------:|---------------------------:|
| Priority-D40     |     98.4471 |     97.4689 | 0.9998 |                   912.2367 |          56.4377 |                    31.8824 |
| Equal-Adapted    |     98.4440 |     97.6468 | 0.9999 |                   917.2910 |          55.8771 |                    31.8150 |
| Equal-D40        |     98.4439 |     97.6644 | 0.9999 |                   908.3054 |          56.1326 |                    31.7083 |
| Priority-Adapted |     98.4019 |     97.6265 | 0.9999 |                   927.4143 |          56.5884 |                    32.2391 |
| R4-Untrained     |     98.3999 |     97.6901 | 0.9999 |                   882.1132 |          53.3759 |                    30.3462 |
| Constant-50%     |     98.3828 |     97.6979 | 0.9999 |                   884.3334 |          53.4688 |                    30.4046 |
| R4-Trained       |     98.3613 |     97.6300 | 0.9999 |                   882.3616 |          53.3905 |                    30.3570 |
| Equal-D60        |     97.4494 |     96.2021 | 0.9998 |                   724.5373 |          41.4423 |                    23.5475 |
| Priority-D60     |     97.4158 |     96.2102 | 0.9998 |                   727.8706 |          41.6452 |                    23.6656 |
| BAA              |     96.7866 |     96.2116 | 0.9999 |                   830.7155 |          54.1458 |                    30.1409 |
| Rainfed          |     64.0835 |     59.0029 | 0.9340 |                     0.0000 |           0.0000 |                     0.0000 |


### 100% historical budget

| Controller       |   Yield (%) |   Worst (%) |   Jain |   Irrigation (combined mm) |   Budget use (%) |   Reference irrigation (%) |
|:-----------------|------------:|------------:|-------:|---------------------------:|-----------------:|---------------------------:|
| BAA              |     98.9531 |     98.6949 | 1.0000 |                  1093.9928 |          43.0155 |                    39.8127 |
| Priority-D40     |     98.9285 |     98.5818 | 1.0000 |                  1020.7777 |          37.3175 |                    34.9984 |
| Equal-D40        |     98.9263 |     98.5847 | 1.0000 |                  1015.6420 |          37.0961 |                    34.7840 |
| Equal-Adapted    |     98.5310 |     97.9214 | 0.9999 |                   943.7189 |          34.3675 |                    32.5636 |
| Priority-Adapted |     98.5020 |     97.9302 | 0.9999 |                   951.2232 |          34.7109 |                    32.9093 |
| R4-Untrained     |     98.4789 |     97.9363 | 1.0000 |                   905.0895 |          32.7533 |                    30.9888 |
| Constant-50%     |     98.4692 |     97.9390 | 1.0000 |                   905.0471 |          32.7406 |                    30.9872 |
| R4-Trained       |     98.4420 |     97.8692 | 1.0000 |                   905.5387 |          32.7806 |                    31.0175 |
| Equal-D60        |     97.5364 |     96.4767 | 0.9999 |                   750.9652 |          25.7066 |                    24.2962 |
| Priority-D60     |     97.5159 |     96.5139 | 0.9999 |                   751.6795 |          25.7449 |                    24.3358 |
| Rainfed          |     64.0835 |     59.0029 | 0.9340 |                     0.0000 |           0.0000 |                     0.0000 |


## 4. Main findings

At 40%, Priority-Adapted has the highest aggregate yield among the operational policies (93.9349%), whereas the finite-search PF comparator achieves 94.3392%. The PF gain is 0.4043 percentage points (pp); its four temporal blocks and 97 evaluations per case constrain the comparison. 2,037 candidates were evaluated; differential evolution returned success=False in the 14 Niamey/Tunis cases under the deliberately short search. The equal-weight seed was retained, so search performance cannot be interpreted as a global upper bound. The 21 observed PF yields are at least as high as the corresponding seed-averaged operational outcomes, but this is an empirical comparison rather than a guarantee.

Priority-Adapted vs Priority-D40 improves yield by 2.9180 pp and worst-field retention by 3.4878 pp at 40%; the comparable Equal improvement is 2.9411 pp in yield. Priority-D60 consumes 21.56% less combined depth than Priority-Adapted at a 1.0005 pp yield cost. This water saving occurs primarily in Niamey (same Tunis thresholds). The macro result should not be interpreted as universal improvement at higher budgets: the 60% and 100% cases change the trade-off, and the 100% label refers to historical typical reference demand, not unconstrained realized demand.

At 40%, trained PPO differs from untrained PPO by −0.0268 pp in yield and −0.1459 pp in worst-field retention, with −0.6742 mm irrigation. Against Constant-50%, the trained PPO differences are +0.0569 pp in yield and −0.1181 pp in worst field, with −0.9762 mm irrigation. The training effect remains descriptively small at 60% and 100%. No paired test remains significant after the stated Holm correction; the experiment does not establish formal equivalence.

Across the three development folds, the selected 8,192-step trained policy had 95.5921% yield vs 95.6961% for Constant-50% and 95.7036% for untrained R4. The initialization control showed that the symmetric action mapping produces a reasonable physical irrigation fraction near 0.5 at near-zero policy output, whereas the original [0,1] representation produces near-zero irrigation. This is consistent with the near-constant control and explains much of the performance difference observed before training. It is not a claim that all RL algorithms or all irrigation problems lack value.

### Paired yield and worst-field effects (trained PPO vs key controls)


| B                |   Scarcity_fraction | Metric                    |   Mean_difference |   CI95_low |   CI95_high |   P_exact_signflip |   P_Holm_within_metric |
|:-----------------|--------------------:|:--------------------------|------------------:|-----------:|------------:|-------------------:|-----------------------:|
| R4-Untrained     |             0.40000 | Yield_retention_pct       |          -0.02685 |   -0.05307 |    -0.00371 |            0.09375 |                0.78125 |
| R4-Untrained     |             0.40000 | Worst_field_retention_pct |          -0.14589 |   -0.31675 |     0.06909 |            0.21875 |                1.00000 |
| R4-Untrained     |             0.60000 | Yield_retention_pct       |          -0.03861 |   -0.06649 |    -0.00993 |            0.10938 |                0.78125 |
| R4-Untrained     |             0.60000 | Worst_field_retention_pct |          -0.06013 |   -0.11230 |    -0.00802 |            0.10938 |                1.00000 |
| R4-Untrained     |             1.00000 | Yield_retention_pct       |          -0.03690 |   -0.06216 |    -0.01141 |            0.04688 |                0.51562 |
| R4-Untrained     |             1.00000 | Worst_field_retention_pct |          -0.06712 |   -0.09997 |    -0.03734 |            0.01562 |                0.40625 |
| Constant-50%     |             0.40000 | Yield_retention_pct       |           0.05690 |   -0.00896 |     0.12961 |            0.20312 |                1.00000 |
| Constant-50%     |             0.40000 | Worst_field_retention_pct |          -0.11805 |   -0.33819 |     0.07108 |            0.39062 |                1.00000 |
| Constant-50%     |             0.60000 | Yield_retention_pct       |          -0.02153 |   -0.07159 |     0.03639 |            0.48438 |                1.00000 |
| Constant-50%     |             0.60000 | Worst_field_retention_pct |          -0.06789 |   -0.17261 |     0.03238 |            0.26562 |                1.00000 |
| Constant-50%     |             1.00000 | Yield_retention_pct       |          -0.02718 |   -0.05876 |     0.00408 |            0.20312 |                1.00000 |
| Constant-50%     |             1.00000 | Worst_field_retention_pct |          -0.06979 |   -0.10564 |    -0.03226 |            0.03125 |                0.50000 |
| Priority-Adapted |             0.40000 | Yield_retention_pct       |          -0.27499 |   -0.51491 |    -0.06837 |            0.07812 |                0.78125 |
| Priority-Adapted |             0.40000 | Worst_field_retention_pct |          -0.26978 |   -1.33618 |     0.67576 |            0.65625 |                1.00000 |
| Priority-Adapted |             0.60000 | Yield_retention_pct       |          -0.04059 |   -0.09297 |     0.03663 |            0.31250 |                1.00000 |
| Priority-Adapted |             0.60000 | Worst_field_retention_pct |           0.00344 |   -0.22695 |     0.25811 |            0.95312 |                1.00000 |
| Priority-Adapted |             1.00000 | Yield_retention_pct       |          -0.05994 |   -0.10696 |    -0.00645 |            0.07812 |                0.78125 |
| Priority-Adapted |             1.00000 | Worst_field_retention_pct |          -0.06098 |   -0.17026 |     0.05741 |            0.35938 |                1.00000 |


## 5. Climate-specific evidence

At 40%, rainfed retention is 99.9864% in Cotonou, 87.1766% in Niamey, and 5.0874% in Tunis. Thus nominally identical historical water fractions represent very different physiological scarcity. Cotonou's adapted request mechanism produces zero irrigation with near-reference yield. Niamey's Priority-Adapted achieves 98.3896% yield using 37.8449% of realized reference irrigation. Trained PPO achieves 97.9172% using 36.2861%. Independent development-period SMT experiments show that SMT60 in Niamey retains approximately 97.84% of reference yield while using approximately 38.14% of SMT100 irrigation (means of annual ratios). Independent flux diagnostics on 1998, 2001, 2004 associate lower irrigation with reduced soil evaporation and deep percolation; they are not a closed balance or direct flux proof for the final controllers.

Tunis is the limiting climate at 40%, with all adapted controllers exhausting the historical budget and Priority-Adapted reaching 83.4287% yield and 71.3850% worst-field retention. The driest final evaluation year by May–October rain/ET0 is 2022 (0.0817, below all 35 development years), followed by 2021 (0.1375). Priority-Adapted retains 66.2323% and 69.2885% yield respectively. The rainfall/ET0 index is descriptive and does not capture within-season timing.


|      Year |   SeasonRain_mm |   SeasonET0_mm |   SeasonRain_ET0_ratio |   Historical_percentile_pct |   Yield_retention_pct__Priority-Adapted |   Yield_retention_pct__R4-Trained |
|----------:|----------------:|---------------:|-----------------------:|----------------------------:|----------------------------------------:|----------------------------------:|
| 2019.0000 |        329.2000 |      1035.9867 |                 0.3178 |                     97.1429 |                                 94.8461 |                           95.3353 |
| 2020.0000 |        185.5200 |      1067.0707 |                 0.1739 |                     48.5714 |                                 94.0227 |                           94.4320 |
| 2021.0000 |        156.5800 |      1138.7043 |                 0.1375 |                     28.5714 |                                 69.2885 |                           67.2828 |
| 2022.0000 |         98.4400 |      1204.8769 |                 0.0817 |                      0.0000 |                                 66.2323 |                           65.7916 |
| 2023.0000 |        181.6000 |      1136.1068 |                 0.1598 |                     42.8571 |                                 80.8193 |                           80.6640 |
| 2024.0000 |        279.2500 |      1120.3754 |                 0.2492 |                     94.2857 |                                 84.7226 |                           83.4598 |
| 2025.0000 |        278.3300 |      1072.6943 |                 0.2595 |                     94.2857 |                                 94.0690 |                           94.5669 |


## 6. Seed variation and computation

At 40%, the ten trained PPO seeds' climate-year macro yields range from 93.5525% to 93.7637% (sample SD 0.0627 pp), with worst-field macro retention from 88.9430% to 89.8161% (SD 0.2505 pp). Seed variability is summarized separately and is not used as independent weather replication. The experiment evaluates each learned policy, not an action-averaging ensemble deployed as one controller.

Decision latency is the median of per-episode medians, not a pooled daily latency quantile. At 40%, trained PPO's 424.35 µs is approximately 14.5× Priority-Adapted (29.30 µs) and 86.6× Constant-50% (4.90 µs), all below 1 ms. The sequential measurement includes differing decision code for rules and neural policies; it excludes the AquaCrop transition, and is not a dedicated controlled hardware benchmark. It does not support a claim of an operational bottleneck for daily irrigation.

## 7. Water productivity

The source records zero water productivity when irrigation is zero for numerical stability. In physical interpretation irrigation-only productivity is undefined at zero irrigation. In the derived tables, such values are left missing. Gross irrigation productivity uses 100 × sum of yield rates / summed irrigation (kg/m³ under equal-area interpretation). Incremental productivity uses the paired rainfed yield difference in the numerator. The latter is a diagnostic, not a new simulation or a causal estimate beyond the simulated matched scenario. Report defined-year counts, conditional medians/IQRs, and separately labeled ratios of sums; the gross ratio of sums includes production in years with no irrigation and can be misleading in rainfed-sufficient climates. It is not total-water productivity because rainfall is excluded.

## 8. Manuscript direction and limitations

Use the results to answer the editor's necessity question without forcing PPO to win. The revised model removes realized reference irrigation from budget determination and from observation normalization, retains realized reference yield for retrospective evaluation/terminal training rewards, and selects thresholds and horizon in development data. This is not a wholly unseen external validation because the original manuscript already used 2019–2025. The adapted thresholds were selected with the whole development period, so the three folds are development validation, not nested evaluation of the entire controller-selection process. PPO was trained at 40% and transferred without updates to 60% and 100%; no weather forecasts or future reference information enter operational actions. Report the full set of retained controllers, the rainfed reference, actual irrigation fractions and nominal budgets separately. Modelled yields and climate contrasts are not independent agronomic field validation.

The finite-search offline comparator optimizes 16 positive block weights (four fields × four blocks) with full realized weather. It is an offline hindsight comparator and not a global optimum. The deliberate reduction in optimizer iterations must be stated.

The publication figure set is a candidate set for manuscript and supplementary material, not fixed numbering or a final journal layout. No further numerical experiments are needed for this analysis.
