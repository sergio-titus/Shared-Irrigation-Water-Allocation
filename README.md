# Comparative evaluation of shared irrigation water allocation strategies

This repository accompanies the manuscript *Comparative Evaluation of Shared Irrigation Water Allocation Strategies for Sustainable Agriculture Under Contrasting Climate Conditions* by Koffi Titus Sergio Aglin (River, manuscript RVR2-26-00175). It contains the AquaCrop-OSPy simulation, Equal and Priority allocation rules, PPO policies, weather inputs, trained models, evaluation records and supporting analyses.

## Shared irrigation system

![Shared irrigation system](figures/overview_selected.png)

Four equal-area maize fields with staggered planting dates share a seasonal water budget and a daily allocation capacity. The common irrigation request is the smaller of root-zone depletion and 25 mm, conditional on an active crop and the depletion threshold being reached. The shared daily limit is 40 mm. Unused water remains in the seasonal budget. The seasonal budget is the selected fraction (40%, 60% or 100%) of historical median combined reference irrigation, calculated from development years only.

The three principal controllers are Equal (redistribute unused shares among eligible fields), Priority (serve fields in descending normalized depletion order) and PPO (select the fraction of each eligible request). The selected thresholds are 0.50 for Cotonou, 0.40/0.35/0.25/0.55 across growth stages for Niamey and 0.60 for Tunis. The underlying records retain their original experimental identifiers for reproducibility: `Equal-Adapted`, `Priority-Adapted`, `R4-Trained` correspond to Equal, Priority and PPO in the manuscript.

![PPO allocation framework](figures/ppo_selected.png)

The policy uses 34 observations (28 field features, three resource/time features and three climate indicators). The four Gaussian outputs are clipped to [-1,1], mapped to request fractions by (a+1)/2 and multiplied by the requests. If their sum exceeds available water, the proposed depths are scaled proportionally. Daily reward penalizes crop-water stress; terminal reward combines aggregate yield retention, Jain fairness and squared field-level yield loss. Equations, normalization and numerical settings are specified in the manuscript and frozen scripts.

## Experimental protocol

- Weather: Cotonou (humid tropical), Niamey (hot semi-arid), Tunis (Mediterranean), NASA POWER.
- Development: 1984–2018; three expanding-window validation folds (1998–2004, 2005–2011, 2012–2018).
- Evaluation: 2019–2025; 21 climate-years at each budget level.
- PPO: ten independent seeds, 8,192 steps each, training at 40% historical budget. All seeds retained. Deterministic inference in evaluation.
- Metrics: aggregate and worst-field yield retention relative to the same-year fully irrigated reference, Jain fairness, irrigation depth, budget use and irrigation relative to realized reference demand.

## Main results

Mean aggregate yield retention (%):

| Controller | 40% budget | 60% budget | 100% budget |
|---|---:|---:|---:|
| Equal | 93.87 | 98.44 | 98.53 |
| Priority | 93.93 | 98.40 | 98.50 |
| PPO | 93.66 | 98.36 | 98.44 |

![Controller comparison](figures/F05_main_three_controller_comparison.png)

![Climate-specific results](figures/F07_climate_specific_three.png)

The climate and irrigation-request mechanism explain much of the variation. PPO training did not provide a consistent agronomic advantage in this homogeneous, request-conditioned system. Statistical tests are exploratory; no equivalence is established. Supporting results include alternative depletion thresholds, reference irrigation sensitivity, initialization and constant-fraction controls, and a restricted perfect-foresight search.

## Installation and reproduction

Run commands from the repository root. See [ENVIRONMENT.md](ENVIRONMENT.md) for recorded dependency versions and limitations. Use a separate environment; no credentials are required for the archived weather data.

```bash
python -m venv .venv
# Activate the environment: Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Reproduce results without simulations or training

```bash
python scripts/reproduce_publication_analysis.py
python scripts/generate_manuscript_results.py
```

The first command recomputes the full statistical audit, tables and supporting plots from preserved outputs into `results/statistical_reproduced/`. The second produces publication tables and the two principal controller plots in `results/manuscript/` from the archived audited summaries. The exact illustrations and raster figures used in the paper are supplied in `figures/`. Regenerated plots may differ visually in fonts, rendering and styling.

### Repeat simulation stages (optional)

The final models, historical references and selected development configurations are supplied. Work in a separate copy before rerunning simulations because the original scripts write to fixed paths and verify source and result hashes. Existing final training checkpoints are reused by the training script. For a fresh training run, move the final training output folder out of the copy before invoking training; regenerate the dependent reference and evaluation outputs in that copy, respecting manifest checks. Runtime and checkpoint hashes can differ across environments.

```bash
python scripts/train_final_revised_ppo.py
python scripts/generate_revised_final_reference.py
python scripts/evaluate_final_revised_controllers.py
python scripts/evaluate_restricted_perfect_foresight.py
```

The full evaluation includes the supporting controls as well as the three main controllers. These computational stages are provided but were not rerun during repository packaging.

## Repository contents

See [REPOSITORY_CONTENTS.md](REPOSITORY_CONTENTS.md) for the script/result mapping and [experiments/README.md](experiments/README.md) for supporting investigations. Existing relative paths and frozen source bytes are retained because the model manifests verify them. Original scripts are preserved under `archive/original/` for provenance; use the current root `scripts/` for the final protocol.

## Citation and license

Please cite the accompanying manuscript when using these results. See `CITATION.cff` for software attribution and `LICENSE` for software licensing. The manuscript is a revised submission; no publication DOI is asserted.
