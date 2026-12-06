# Adaptive synthetic augmentation on real laptop holdouts

CatBoost predicted **96 of 289 held-out real jobs within ±20%** of measured runtime (**33.22%**). The **80% target was not met**.

| Method | Jobs within ±20% | Equal-laptop MAE |
|---|---:|---:|
| Workload-median baseline | 40 / 289 (13.84%) | 161.193 ms |
| Original CatBoost configuration | 95 / 289 (32.87%) | 118.480 ms |
| Tuned real-only CatBoost | 92 / 289 (31.83%) | 118.947 ms |
| Adaptive synthetic count and CatBoost settings | **96 / 289 (33.22%)** | **116.748 ms** |

Each result uses the same 289 measured jobs. MAE averages the individual laptop MAEs with equal weight.

## Dataset and export audit

| Measured data | Before re-import | After re-import |
|---|---:|---:|
| Real laptops | 23 | 23 |
| Real sessions | 25 | 25 |
| Unique runs | 865 | 865 |
| Grouped jobs | 289 | 289 |

The importer scanned the measured exports in the configured raw benchmark folder at `~/Desktop/WattOptima/WattOptima-Benchmark-Results`. It removed 36 duplicate rows from 901 imported rows. All eligible measurements matched the published [benchmark dataset](../../../datasets/wattoptima_runtime_v1.csv), and all physical device and session IDs matched their existing public aliases. The existing incomplete session contributed one job under the trainer's repetition rules.

The full-data deployment search tried 0, 2, and 4 synthetic laptops. Their best validation hit counts were 95, 95, and 93. It chose **zero synthetic laptops** with depth **4**, **150 iterations**, and a **log-runtime** target. The local deployment bundle is fitted on all 289 real jobs. One complete 36-row [simulated example](../../../data/mock/adaptive/synthetic_f7fa1c48-c42a-4acb-a89e-fcf08cae126b.csv) was saved beside the raw exports for testing. The importer skipped it and the two earlier simulated files. The measured output was byte-for-byte identical after the export was added.

## Reproduce the experiment

From the repository root with the runtime dependencies installed:

```bash
.venv/bin/python -m wattoptima.runtime_augmentation \
  --runs-file datasets/wattoptima_runtime_v1.csv \
  --output-dir data/models/runtime-adaptive \
  --seed 20260413 \
  --max-synthetic-laptops 32
```

The final fitted model is saved locally in the output directory. By default, the command writes the deployment simulations or the single testing example to the configured raw folder. Pass `--synthetic-output-dir` to use a different existing directory. Each simulated export uses the `synthetic_<session_id>.csv` filename and marks its rows as simulated.

Every outer fold reserves a whole real laptop. For each inner fold, the generator builds simulated sessions using only its real training laptops. The search tries increasing counts from the ladder 0, 2, 4, 8, 16, and 32, subject to the cap. At each count it tests depth 2 or 4 and 75 or 150 iterations with raw and log targets. The learning rate is 0.05, CatBoost uses seed 42, and the simulation uses seed 20260413. The search stops when validation reaches 80%, when two consecutive increases fail to raise the best hit rate so far, or when the ladder ends. Ties favor fewer simulated laptops, then lower MAE.

In the outer folds, the selected synthetic count was zero on five laptops, two on 14, eight on one, 16 on one, and 32 on two. Twenty searches stopped after two increases without improvement and three exhausted the ladder. The per-laptop results and the full-data deployment search are recorded separately.

- [Overall metrics](summary.csv)
- [Per-laptop metrics, selected settings, and stopping reasons](fold_choices.csv)
- [Predictions for each measured job](real_predictions.csv)
- [Inner validation scores](validation_scores.csv)
- [Full-data deployment validation scores](deployment_scores.csv)
