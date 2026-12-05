# WattOptima V1 — ZIP Runtime Predictor

WattOptima estimates how many seconds a laptop will take to compress a sample file. Select a sample, enter your laptop details, and click **Estimate ZIP time**.

[Source code](https://github.com/arrathikan/WattOptima) · [Published dataset](https://github.com/arrathikan/WattOptima/blob/main/datasets/wattoptima_runtime_v1.csv)

**Live application:** [Add the verified public deployment URL here]

## Inputs and output

| Field | Description |
|---|---|
| Sample | Generated test data (25, 100, or 250 MB) or a bundled TXT, CSV, or JPEG file |
| ZIP compression level | Level 6 for generated data. Levels 1, 6, or 9 for bundled files |
| Laptop details | CPU, logical cores, RAM, operating system, and power settings |
| **Output** | **Estimated compression time in seconds** |

## Dataset

The [WattOptima Benchmark Collector](https://github.com/arrathikan/WattOptima-Benchmark-Collector) recorded **144 runs across 4 laptops**. Each laptop ran 12 workloads three times. The median runtime of each set of three runs produced **48 evaluation examples**.

Each CSV row records the workload, input size, compression level, laptop specifications, power settings, and measured runtime. The prediction target, `runtime_seconds`, is the time taken to read the sample and write the ZIP archive.

## Model performance

WattOptima uses **CatBoost Regressor** to learn from numeric inputs such as file size and categorical inputs such as CPU model. Each evaluation round trained on three laptops and tested on the fourth.

| Method | Mean absolute error |
|---|---:|
| Workload-median baseline | 198.638 ms |
| **CatBoost Regressor** | **213.138 ms** |
| Ridge Regression | 231.563 ms |

Lower error indicates a closer estimate. CatBoost predicted **10 of 48 runtimes within ±20%** of the measured time. The workload-median baseline had the lowest average error on these four laptops.

## Setup and run

Requires **Python 3.11+** and **Git**. On macOS or Linux:

```bash
git clone https://github.com/arrathikan/WattOptima.git
cd WattOptima
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[ui]'
python -m wattoptima train-runtime --runs-file datasets/wattoptima_runtime_v1.csv --output-dir data/models/runtime
python -m streamlit run runtime_app.py
```

Open the local address printed by Streamlit. After the first training run, use the last command to reopen the app.

To reproduce the evaluation:

```bash
python -m wattoptima check-catboost --predictions-file data/models/runtime/held_out_predictions.csv
```

## Future implementation

- **Improve runtime estimates.** Collect benchmarks from more laptops, especially slower devices, and test prediction accuracy on new hardware.
- **Estimate energy use and carbon emissions.** Measure energy consumed per job and use Sri Lanka’s electricity carbon intensity to estimate emissions.
- **Schedule jobs automatically.** Let users submit a job with a deadline. Use the predicted runtime and current laptop usage to choose a start time, execute the job, and notify the user when it finishes.

**Author:** Aravinthan Arrathikasarma\
**Course:** CM3720 — Machine Learning, University of Moratuwa
