# WattOptima V1 — ZIP Compression Runtime Predictor

WattOptima estimates ZIP compression time before a job runs. It uses a CatBoost regression model trained on laptop benchmarks and a Streamlit interface where users select a workload, enter their laptop specifications, and receive an estimate in seconds.

| Resource | Link |
|---|---|
| Source code | [WattOptima repository](https://github.com/arrathikan/WattOptima) |
| Published dataset | [WattOptima V1 benchmark CSV](https://github.com/arrathikan/WattOptima/blob/main/datasets/wattoptima_runtime_v1.csv) |
| Data collection tool | [WattOptima Benchmark Collector](https://github.com/arrathikan/WattOptima-Benchmark-Collector) |
| Live application | Add the verified public deployment URL here |

## Using WattOptima

1. **Choose a workload.** Select 25 MB, 100 MB, or 250 MB of generated test data, or a bundled TXT, CSV, or JPEG sample.
2. **Set the compression level.** Generated workloads use level 6. Bundled samples support levels 1, 6, and 9.
3. **Enter laptop details.** Provide at least one hardware detail, such as CPU model, logical core count, or RAM. Operating system and power settings provide additional context.
4. **Select Estimate ZIP time.** The application displays the predicted duration in seconds.

## Benchmark dataset

The published dataset contains **757 measured runs from 20 devices across 22 sessions**. In 21 sessions, the collector ran each of the 12 workload configurations three times. One session recorded a single successful run. The trainer takes the median of the available repetitions for each device, session, workload, and power setting, producing **253 examples** for training and evaluation.

| Data group | Recorded information |
|---|---|
| Workload | Sample identifier, file type, input size in bytes, and compression level |
| Hardware | CPU model, architecture, logical core count, and installed RAM |
| Operating conditions | Operating system, power source, and power mode |
| Prediction target | `runtime_seconds` — elapsed time to read the input and write the ZIP archive |

Device and session aliases allow results to be grouped by device. The dataset covers the published sample files and the hardware represented by the participating devices.

## Model and validation

**CatBoost Regressor** handles both numerical inputs, such as file size, and categorical inputs, such as CPU model and operating system. V1 uses 150 iterations, a tree depth of 4, and a learning rate of 0.05.

Performance was evaluated using **leave-one-device-out validation**. Each round trained on the other 19 devices and evaluated the held-out device, keeping all of its sessions and measurements together. The evaluation compares CatBoost with Ridge regression and a workload-median baseline. The application uses a CatBoost model fitted on all eligible examples.

### Four-laptop CatBoost tuning experiment

This comparison uses the original version of `datasets/wattoptima_runtime_v1.csv`, with 144 runs and 48 examples from four laptops. Extract that version from Git and run the experiment from the repository root with the runtime dependencies installed.

```bash
mkdir -p data/processed/runtime-tuning
git show ca538f9e5b36eeb4e62ca84693acad935b7608db:datasets/wattoptima_runtime_v1.csv \
  > data/processed/runtime-tuning/wattoptima_runtime_v1.csv
.venv/bin/python -m wattoptima.runtime_tuning \
  --runs-file data/processed/runtime-tuning/wattoptima_runtime_v1.csv \
  --output-dir data/models/runtime-tuning
```

The four candidates use depth and iteration pairs **(2, 75)**, **(2, 150)**, **(4, 75)**, and **(4, 150)**. Every fit uses learning rate 0.05 and seed 42. Within each outer fold, the three training laptops take turns as the inner validation laptop. The candidate with the lowest mean of their MAEs in seconds is selected. Exact ties favor shallower trees, then fewer iterations. The selected model, original V1, and workload-median baseline are evaluated on the same outer held-out laptop.

Across these four laptops, tuned CatBoost had **215.422 ms** MAE, original V1 had **213.138 ms**, and the baseline had **198.638 ms**, with each laptop weighted equally. Tuning increased the average error by **2.283 ms** relative to original V1. The workload-median baseline had the lowest MAE. The experiment saves per-laptop results in `outer_summary.csv`, inner scores in `inner_validation.csv`, and the 48 held-out predictions in `outer_predictions.csv`.

## Installation and usage

**Requirements:** Python 3.11 or later and Git.

From a macOS or Linux terminal:

```bash
git clone https://github.com/arrathikan/WattOptima.git
cd WattOptima
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[ui]'
```

Train the model from the published dataset and launch the application:

```bash
python -m wattoptima train-runtime \
  --runs-file datasets/wattoptima_runtime_v1.csv \
  --output-dir data/models/runtime

python -m streamlit run runtime_app.py
```

Open the local address printed by Streamlit. The trained model is saved in `data/models/runtime/`. For later sessions, activate the environment and run the Streamlit command.

To reproduce the held-out evaluation:

```bash
python -m wattoptima check-catboost \
  --predictions-file data/models/runtime/held_out_predictions.csv
```

## Future Implementation

- **Expand the benchmark dataset** to cover more laptops, file types, file sizes, and power settings. Evaluate predictions on previously unseen devices.
- **Support user-submitted files and additional batch tasks** as benchmark data becomes available for each workload.
- **Collect laptop details automatically**, including hardware specifications, power mode, CPU usage, and available memory.
- **Estimate energy consumption and carbon emissions** using measured energy per job and Sri Lankan electricity carbon-intensity data.
- **Schedule jobs by deadline** using predicted runtime and current laptop activity. Consider lower-carbon periods when time-specific electricity data is available.
- **Execute jobs automatically and notify users** when their output is ready. Pause and resume supported tasks when the laptop is busy.

## Project information

**Author:** Aravinthan Arrathikasarma\
**Course:** CM3720 — Machine Learning, University of Moratuwa\
**Built with:** Python, [CatBoost](https://catboost.ai/docs/), [scikit-learn](https://scikit-learn.org/stable/), and [Streamlit](https://docs.streamlit.io/)
