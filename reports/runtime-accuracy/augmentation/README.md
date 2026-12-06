# Synthetic data augmentation on measured laptop holdouts

The comparison used **289 measured jobs from 23 real laptops**. The joint selection procedure that could choose zero synthetic laptops scored **95 of 289 (32.87%)**, tying the original real-only model. WattOptima kept the real-only bundle. Every row in the table uses the same measured test jobs. The 80% target was unmet.

| Approach | Measured jobs within ±20% | Equal-laptop MAE |
|---|---:|---:|
| Original CatBoost, real data only | 95 / 289 (32.87%) | **118.480 ms** |
| CatBoost settings selected with real training data only | 92 / 289 (31.83%) | 118.947 ms |
| Select settings and require 5 or 15 synthetic laptops | **102 / 289 (35.29%)** | 124.206 ms |
| Select settings and allow 0, 5, or 15 synthetic laptops | 95 / 289 (32.87%) | 124.106 ms |

Forcing synthetic training raised the hit rate by seven jobs relative to the original model, with higher MAE. The joint procedure chose five synthetic laptops in ten folds, 15 in nine folds, and zero in four folds. It delivered the same hit rate as the original model. Adoption required an improvement from both the forced augmentation comparison and the procedure that could choose zero.

## Reproduce

These fixed-count results were produced by the implementation at commit `7b66852`. The current command runs the [adaptive search](../adaptive/README.md).

```bash
.venv/bin/python -m wattoptima.runtime_augmentation \
  --runs-file datasets/wattoptima_runtime_v1.csv \
  --output-dir data/models/runtime-augmentation \
  --seed 42
```

The experiment fixed candidate sizes at 0, 5, and 15 simulated laptops before measuring performance. It compared eight CatBoost settings for each size, using depths 2 and 4, 75 and 150 iterations, and raw and log runtime. The learning rate was 0.05, and the CatBoost seed was 42. The simulator used seed 42. Candidate selection counted unrounded measured runtimes whose predictions fell in the inclusive ±20% interval, with lower equal-laptop MAE as the first tie-breaker.

Each inner training split generated fresh simulated sessions from complete measured sessions belonging to its own training laptops. The generator varied each simulated laptop's overall speed, each workload's time, and each repetition's time. Tuning used only the corresponding real validation laptop. After selection, each outer fold refitted the candidate using the other real laptops and that fold's selected number of simulations. Every measured laptop supplied all its eligible jobs exactly once for outer evaluation.

- [Summary](summary.csv)
- [Per-laptop choices and scores](fold_choices.csv)
- [Inner candidate scores](validation_scores.csv)
- [Predictions for each measured job](real_predictions.csv)
