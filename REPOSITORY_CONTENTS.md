# Repository contents

- `data/weather/`: original raw and processed weather inputs and quality summaries.
- `scripts/`: final simulation, training, evaluation, validation and supporting experiment scripts. Frozen dependencies remain byte-for-byte identical to the training manifest.
- `results/multiclimate_extension/reference/`: development reference irrigation and yields.
- `results/multiclimate_extension/final_revised_ppo/full/`: ten trained policy ZIPs, receipts, training summary and frozen manifest.
- `results/multiclimate_extension/final_revised_reference/`: retrospective final-season references.
- `results/multiclimate_extension/final_revised_evaluation/full/`: full evaluation episodes and summaries, including auxiliary controls.
- `results/multiclimate_extension/final_revised_offline/full/`: offline restricted benchmark.
- `results/statistical_analysis/`: archived audited analysis, supporting figures and tables. Its original archive-based analysis script is retained for provenance; the root script reads the unpacked repository instead.
- `results/manuscript/`: three-controller tables and generated data plots.
- `figures/`: exact six figures used in the manuscript.
- `experiments/`: guide to additional analyses (scripts and outputs retain their existing paths).
- `archive/original/`: original public scripts and documentation; older scripts may require their original experimental outputs, which were not included in the original repository archive.

Some legacy scripts in `scripts/` refer to original-protocol outputs that are not included in the final results archive. They are retained for provenance, not advertised as the final reproduction workflow. No simulations or training were repeated during packaging.
