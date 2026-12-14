# Figure captions

**F01 reference sensitivity.** Independent AquaCrop reference sensitivity, 1984–2018 (35 years per climate, four staggered fields). RF denotes rainfed; SMT100 is the realized full-irrigation reference. Ratios are means of climate-year ratios.

**F02 depletion sensitivity.** Development validation (1998–2018, expanding historical windows), 40% historical budget. The threshold is a depletion/TAW trigger, not an SMT target.

**F03 initialization control.** Initialization controls on Fold 1 (1998–2004), two seeds. Original action range [0,1] versus symmetric [−1,1] mapped to [0,1], both with R1 reward and adapted request thresholds.

**F04 temporal validation.** Three expanding-window development folds at 40% budget, two seeds. Trained PPO at selected 8,192 timesteps; thresholds selected using development results.

**F05 final controller comparison.** Final test (2019–2025): mean retention across 21 climate-year cases per budget, PPO averaged over ten seeds first. PF evaluated at 40% only.

**F06 water yield tradeoff.** Final test trade-off among selected irrigating controllers. Irrigation percentages are relative to realized fully irrigated reference, averaged as climate-year ratios. Rainfed and some duplicate rule variants omitted for legibility.

**F07 climate specific final.** Selected controllers at the 40% historical budget, by climate. Means over seven years; PPO seed means are computed first.

**F08 tunis dry years.** Tunis, 2019–2025. May–October precipitation divided by reference evapotranspiration is a descriptive dryness index; it does not capture crop-stage timing. Retention values are paired with the same years.

**F09 paired ppo effects.** Paired mean effects for trained PPO against three controls. Error bars are unadjusted 95% percentile bootstrap intervals resampling seven calendar-year blocks (50,000 resamples), conditional on fixed sites and evaluated seeds. These are exploratory, not equivalence bounds.

**F10 policy diagnostics.** Tunis Fold-1 replays at 51,200 steps, original action representation. Stage allocations use zero-filled stage means; clipping frequencies are means of eligible field-episode frequencies. These are descriptive diagnostics, not causal estimates.