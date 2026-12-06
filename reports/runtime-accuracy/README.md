# WattOptima V1 runtime accuracy experiment

The selected model put **95 of 289 jobs (32.87%)** within ±20% of measured runtime across **23 held-out laptops**. This fell short of the **80%** target.

## Dataset audit

| Measurement | Published before audit | After local re-import and deduplication |
|---|---:|---:|
| Real laptops | 23 | 23 |
| Real sessions | 25 | 25 |
| Unique measured runs | 865 | 865 |
| Grouped evaluation jobs | 289 | 289 |

The collector importer read 901 benchmark rows, including 36 duplicate exports, and found zero conflicting run IDs. It reported one incomplete session, which contributed one eligible measurement under the trainer's existing repetition rules. Every imported measurement matched the published CSV. The device and session IDs mapped one-to-one to the published aliases, so the published file needed no additions. The two simulated sessions each imported 36 rows into a separate output directory.

## Results

| Method | Within ±20% | Equal-laptop MAE | Within-one-second classification accuracy |
|---|---:|---:|---:|
| Original CatBoost settings, using the app inputs | **95 / 289 (32.87%)** | **118.480 ms** | 279 / 289 (96.54%) |
| Nested-tuned CatBoost | 92 / 289 (31.83%) | 118.947 ms | 279 / 289 (96.54%) |
| Workload-median baseline | 40 / 289 (13.84%) | 161.193 ms | 275 / 289 (95.16%) |

The preceding main-branch trainer scored 91/289 (31.49%) with the operating-system and power fields recorded in the dataset. For this experiment both CatBoost methods use the pre-compression inputs available in Streamlit. The original settings are depth 4, 150 iterations, a learning rate of 0.05, random seed 42, and a log-runtime target.

The original settings performed better on the primary metric, so the final fitted bundle uses those settings on all 289 eligible jobs from the 23 laptops. The largest contributors to its 194 misses were CSV at ZIP level 1 (21 of 24 missed), generated 25 MB at level 6 (19 of 25 missed), and TXT at level 9 (19 of 24 missed).

## Method and files

Each outer fold held out every session from one laptop. The trainer took medians of valid repetitions using the existing grouping rules. The baseline used only the remaining laptops. Within each outer training set, every remaining laptop served as the inner validation device once. Each candidate used depth 2 or 4, 75 or 150 iterations, and raw seconds or log seconds as the target. The training used a fixed learning rate of 0.05 and seed 42. Selection maximized the percentage in the closed interval from 0.8 to 1.2 times the measured runtime, with lower equal-laptop MAE as the first tie-breaker. MAE gives each test laptop equal weight. The percentage gives each eligible job equal weight.

- [Summary](summary.csv)
- [Per-laptop metrics and selected settings](fold_results.csv)
- [Outer predictions for every job](outer_predictions.csv)
- [Inner validation scores](validation_scores.csv)
- [Per-workload metrics and missed jobs](workload_results.csv)

The per-job CSV contains unrounded runtime measurements and predictions in seconds. One-second classification counts actual and predicted runtimes of at most one second as Yes.
