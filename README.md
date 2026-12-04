# WattOptima

**Machine Learning for Sustainable Computing**

An intelligent, carbon-aware workload scheduling and energy optimization platform powered by traditional machine learning.

![Status](https://img.shields.io/badge/Status-In%20Development-orange?style=flat-square)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Go](https://img.shields.io/badge/Go-00ADD8?style=flat-square&logo=go&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-326CE5?style=flat-square&logo=kubernetes&logoColor=white)

## Overview

WattOptima is a machine learning-based platform designed to optimize the execution of computational workloads by considering energy consumption, electricity carbon intensity, execution costs, and workload deadlines.

Instead of executing every workload immediately, WattOptima predicts future computing and energy conditions to identify the most suitable execution time and region.

The project combines predictive machine learning, mathematical optimization, distributed systems, and cloud-native technologies to support more sustainable computing.

## Key Features

- **Runtime Prediction** — Predict workload execution time based on hardware specifications and workload characteristics.
- **Energy Estimation** — Estimate the energy required to execute computational workloads.
- **Carbon Forecasting** — Predict future electricity carbon intensity using historical data.
- **Intelligent Scheduling** — Optimize execution time and region while respecting deadlines, resource requirements, and budget constraints.
- **Automated Execution** — Schedule and execute approved workloads using Kubernetes.
- **Explainable ML** — Provide transparent model predictions and scheduling decisions.
- **Monitoring and Analytics** — Track workload performance, prediction accuracy, and estimated environmental impact.

## How It Works

1. A user submits a computational workload with resource requirements and a deadline.
2. Machine learning models predict runtime, energy consumption, and future carbon intensity.
3. The optimization engine evaluates feasible execution times and regions.
4. The system selects a suitable execution slot based on carbon emissions, cost, and execution delay.
5. Kubernetes executes the workload at the scheduled time.
6. Execution results are recorded for monitoring, evaluation, and future model improvement.

## System Architecture

```mermaid
flowchart TD
    A[Benchmark Collector] --> B[Benchmark Dataset]
    C[External Energy and Carbon Data] --> D[Data Engineering]
    B --> D

    D --> E[Machine Learning Pipeline]

    E --> F[Runtime Prediction]
    E --> G[Energy Estimation]
    E --> H[Carbon Forecasting]

    F --> I[Optimization Engine]
    G --> I
    H --> I

    J[Web Dashboard] <--> K[Go Control Plane]
    K <--> I
    K <--> L[(PostgreSQL)]
    L --> M[NATS JetStream]

    K --> N[Workload Dispatcher]
    N --> O[Kubernetes]
    O --> P[Monitoring and Evaluation]
    P --> D
```

## Machine Learning

WattOptima uses traditional machine learning and statistical forecasting techniques.

| Component | Approach |
|---|---|
| Runtime Prediction | CatBoost regression with Ridge and workload-median references |
| Energy Estimation | Regression and Calibrated Estimation |
| Carbon Forecasting | Time-Series Forecasting |
| Workload Scheduling | Constrained Multi-Objective Optimization |
| Explainability | SHAP and Feature Importance |

Proposed algorithms include:

- Linear Regression
- Random Forest
- Decision Tree
- Gradient Boosting
- CatBoost
- Quantile Regression
- ARIMA / SARIMA

Models will be selected based on experimental performance, prediction reliability, and generalization to unseen data.

## Dataset Collection

WattOptima aims to develop an original computational workload dataset collected across different hardware configurations and operating systems.

### WattOptima Benchmark Collector

[WattOptima-Benchmark-Collector](https://github.com/arrathikan/WattOptima-Benchmark-Collector) is a separate companion project being developed specifically for automated benchmark data collection.

It is designed as a cross-platform Python application that executes standardized computational tasks and records:

- Hardware specifications
- Workload configurations
- Execution runtime
- CPU utilization
- Memory consumption
- Energy measurements, where supported

The collected data will be used to train and evaluate WattOptima's machine learning models.

Data collection will be voluntary, consent-based, and designed to avoid collecting unnecessary personal information.

### External Data Sources

| Dataset | Purpose |
|---|---|
| WattOptima Benchmark Dataset | Runtime and resource prediction |
| Alibaba Cluster Trace | Additional workload analysis |
| SWEAT / PM100 | Energy consumption research |
| UK Carbon Intensity Dataset | Carbon intensity forecasting |
| Open Power System Data | Electricity price analysis |

External datasets will be selected based on availability, licensing, data quality, and compatibility.

## Workload Optimization

The optimization engine evaluates candidate execution slots by balancing three primary objectives:

- Carbon emissions
- Execution cost
- Execution delay

The estimated operational carbon emissions of a workload are calculated as:

$$
C = E \times I
$$

Where:

- **C** — Estimated operational carbon emissions
- **E** — Energy consumption in kWh
- **I** — Electricity carbon intensity in gCO₂e/kWh

Scheduling decisions must satisfy workload deadlines, resource availability, permitted regions, and budget constraints.

Workloads without a feasible execution slot will be marked as unschedulable.

## Technology Stack

| Layer | Technologies |
|---|---|
| Machine Learning | Python, CatBoost, scikit-learn, Statsmodels |
| Data Engineering | Pandas, NumPy, Jupyter |
| Explainability | SHAP |
| Backend | Go, FastAPI |
| Database | PostgreSQL |
| Event Streaming | NATS JetStream |
| Frontend | Next.js, TypeScript, Tailwind CSS |
| Infrastructure | Docker, Kubernetes, Kind |
| MLOps | MLflow, DVC |
| Observability | Prometheus, Grafana, OpenTelemetry |
| CI/CD | GitHub Actions |

## Project Structure

```text
WattOptima/
├── datasets/              # Raw and processed datasets
├── notebooks/             # Exploratory analysis and experiments
├── ml/                    # ML training and evaluation
├── intelligence-service/  # Model inference and forecasting
├── optimizer/             # Workload scheduling optimization
├── control-plane/          # Backend workload orchestration
├── frontend/              # Web dashboard
├── database/              # Database schemas and migrations
├── infrastructure/        # Docker, Kubernetes, and monitoring
├── contracts/             # Shared data and service contracts
├── scripts/               # Development utilities
├── tests/                 # Automated testing
├── docs/                  # Technical documentation
└── README.md
```

The directory structure represents the planned project architecture and may evolve during development.

## Evaluation

Machine learning models will be evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)
- Quantile Loss
- Prediction Interval Coverage

The scheduling system will be compared against immediate execution, cost-aware scheduling, and carbon-aware scheduling baselines.

System evaluation will consider estimated carbon reduction, execution costs, deadline compliance, scheduling latency, and workload reliability.

## Development Roadmap

- [ ] Project initialization and architecture
- [ ] Benchmark Collector development
- [ ] Original dataset collection
- [ ] External dataset integration
- [ ] Exploratory data analysis
- [ ] Data preprocessing and feature engineering
- [ ] Machine learning model development
- [ ] Model evaluation and explainability
- [ ] Workload optimization engine
- [ ] Backend and API development
- [ ] Kubernetes integration
- [ ] Frontend dashboard
- [ ] MLOps and system monitoring
- [ ] Testing, evaluation, and deployment

## Getting Started

### Set up the local importer

From a Mac with Python 3.11 or later, clone the repository and install WattOptima in a virtual environment.

```bash
git clone https://github.com/arrathikan/WattOptima.git
cd WattOptima
python3 -m venv .venv
.venv/bin/python -m pip install -e .
mkdir -p "$HOME/Desktop/WattOptima/WattOptima-Benchmark-Results"
```

### Import benchmark CSVs

Place the original CSVs your friends exported from the WattOptima Benchmark Collector in `~/Desktop/WattOptima/WattOptima-Benchmark-Results/`. To use another folder, set `BENCHMARK_DIR` in [import_data.py](import_data.py). The importer preserves the originals and supports both the nine-run v2 and 36-run v3 collector formats.

```bash
.venv/bin/python import_data.py
```

Set `OUTPUT_DIR` in the script to change the default output folder, `data/processed/`. The script resolves relative paths from the repository root. The `python -m wattoptima` CLI also supports path flags for automation.

- `benchmark_runs.csv` contains one record per unambiguous run ID. Failed and cancelled attempts retain their status and any supplied error. Missing energy stays blank.
- `validation_report.json` shows import totals, per-session coverage and outcomes, distinct energy batches, and issues with source filenames and row numbers where applicable. It flags missing, repeated, and unexpected benchmark combinations independently of the success count. It includes the SHA-256 digest of the combined CSV.

The command writes reviewable results when some inputs fail validation and exits with code 1. Review the reported issues before using the combined data. Failed and cancelled attempts are reported separately as warnings. Keep participant data and generated outputs local.

### Add a Sri Lanka carbon factor from Ember

To include an Ember annual electricity export, set `CARBON_FILE` to the CSV path and `CARBON_YEAR` to the year you want in [import_data.py](import_data.py), then run the same command. For example, your settings could look like this.

```python
BENCHMARK_DIR = "~/Desktop/WattOptima/WattOptima-Benchmark-Results"
CARBON_FILE = "~/Downloads/release_generation_yearly_global.csv"
CARBON_YEAR = 2025
```

The command selects the **Sri Lanka** row for **Total generation** in the requested year and writes `data/processed/sri_lanka_carbon_factor.csv` with the country, year, emissions intensity, unit (`gCO2e/kWh`), and source filename. The Ember factor is separate from benchmark records and counts. A missing or unusable year produces an error listing the available years. Leave `CARBON_FILE = ""` to import benchmarks independently.

### Compare laptop performance and estimate emissions

Run the Step 1 import first. From the repository root on macOS, run the performance comparison with the default benchmark runs file.

```bash
.venv/bin/python -m wattoptima analyze
```

To include Sri Lanka carbon estimates, pass the factor CSV generated by Step 1.

```bash
.venv/bin/python -m wattoptima analyze \
  --carbon-factor-file data/processed/sri_lanka_carbon_factor.csv
```

Use `--runs-file` to change the default input, `data/processed/benchmark_runs.csv`, and `--output-dir` to change the default results folder, `data/analysis/`.

- `device_comparison.csv` ranks devices by the median of their qualifying session medians for the same generated 100 MB ZIP_DEFLATED level 6 workload. Each session needs exactly one successful run for each of repetitions 1, 2, and 3. The result describes observed performance under recorded power conditions.
- `carbon_estimates.csv` contains one estimate per usable energy batch. Each estimate uses the recorded joules per operation divided by 3,600,000 and multiplied by the annual Sri Lanka factor in gCO₂e/kWh. Measurement scope distinguishes process CPU energy from whole-device energy. Battery estimates assume that grid factor for charging.
- `analysis_summary.json` reports input and qualifying device and session counts, energy batches, emitted estimates, and reasons for exclusions.

A performance-only run replaces any previous estimates with a header-only carbon CSV. If an explicitly supplied factor file is invalid or missing, the command reports the error, writes the performance results and a header-only carbon CSV, and exits with code 2.

### Train and use the CatBoost ZIP runtime predictor

Run these commands from the repository root on macOS after importing benchmark CSVs. Run `python3 -m venv .venv` first if the environment is missing.

```bash
.venv/bin/python -m pip install -e '.[runtime]'
.venv/bin/python -m wattoptima train-runtime
.venv/bin/python -m wattoptima predict-runtime --input-file examples/runtime_prediction.json
```

Training reads `data/processed/benchmark_runs.csv`. Use `--runs-file` for another processed CSV or `--output-dir` for a different model folder. The default output is `data/models/runtime/`. If you change it, pass the path to `runtime_catboost.pkl` with `predict-runtime --model-file`. The trainer reuses v2 size-baseline and v3 size-baseline and bundled-file runs. Each example represents the median of the usable repetitions for a session, configuration, and recorded power condition.

CatBoostRegressor uses log file size in bytes, ZIP level, logical core count, and RAM in bytes as numeric features. It uses named categorical columns for input type, CPU model, CPU architecture, operating system, power source, and power mode. Missing categories use the string `unknown`; missing numeric details use NaN. The model fits the natural log of runtime in seconds on CPU with a fixed seed and exponentiates each prediction once.

The [example prediction JSON](examples/runtime_prediction.json) requests the 100 MB generated benchmark at level 6. Edit the laptop fields for your machine. Optional hardware fields accept `null` or can be omitted. `total_ram_bytes` is in bytes.

```json
{
  "workload": {
    "input_id": "mixed-shake256-v1:20260413:100000000",
    "compression_level": 6
  },
  "laptop": {
    "cpu_model": "Apple M2",
    "cpu_architecture": "arm64",
    "logical_core_count": 8,
    "total_ram_bytes": 17179869184,
    "os": "macOS",
    "power_source": "battery",
    "power_mode": "low_power_off"
  }
}
```

Prediction returns seconds, the CatBoost model version, and the training run ID. It accepts only configurations present in the fitted bundle. Load bundles you trained locally in the same CatBoost environment.

- `evaluation_report.json` records dataset readiness and compares CatBoost, Ridge, and the workload-median baseline on the same held-out laptops. MAE is the mean absolute error in seconds for one held-out laptop. Macro MAE averages the laptop-level errors with equal weight. A baseline fallback uses the overall training-fold median when that fold lacks the requested configuration.
- `held_out_predictions.csv` contains the observed median, all three fold predictions and their absolute errors in seconds, repetition counts, and baseline fallback flags.
- `runtime_catboost.pkl` powers the CLI and manual Streamlit form. It stores the CatBoost model trained on all eligible examples, its ordered feature definitions and units, target transform, supported configurations, and version.
- `runtime_ridge.pkl` stores the fitted Ridge reference. `runtime_model.pkl` stores the method with the lowest held-out macro MAE, fitted on all eligible examples, for comparison.

Each evaluation fold holds out one entire device. Two-device evaluation is exploratory and estimates performance only for the recorded ZIP workloads and conditions. With fewer than two eligible devices the trainer writes a data-readiness report and a header-only predictions CSV, and removes any previous model bundles from that output folder.

### Open the local prediction and evaluation demo

From the repository root on macOS, install the UI extra, train the CatBoost model, and generate the evaluation files from your processed benchmarks. Run `python3 -m venv .venv` first if the environment is missing. The training command writes both the live bundle and the held-out evaluation files.

```bash
.venv/bin/python -m pip install -e '.[ui]'
.venv/bin/python -m wattoptima train-runtime
.venv/bin/python -m streamlit run runtime_app.py
```

Open `http://127.0.0.1:8501`. Streamlit and the CLI both load `data/models/runtime/runtime_catboost.pkl`. If you trained to a different folder, set `WATTOPTIMA_CATBOOST_MODEL` to that bundle's path before launching Streamlit. With uv, you can install from the checked-in dependency lock using `uv sync --locked --extra ui`.

1. Choose **Generated 100 MB** for the level-6 baseline. Choose a bundled TXT, CSV, or JPEG to compare levels 1, 6, and 9 where the fitted model supports them. Level 1 favors speed, level 6 balances speed and ZIP size, and level 9 aims for a smaller ZIP. The form shows the exact byte count.
2. Enter at least one hardware detail, such as CPU model, CPU architecture, logical core count, or RAM. For a more complete example, use **Apple M2**, **arm64**, **8 logical cores**, **16 GiB**, **macOS**, **Battery**, and **Low Power off**. If your architecture is missing from the dropdown, type it and press **Enter**.
3. Click **Predict Runtime** to see the estimate, the submitted workload, and the CatBoost model version. The form displays predictions under one second in milliseconds. Expand **Submitted laptop details** to review the inputs. The CLI returns seconds.
4. For an optional latest-start estimate, enter a deadline date and time and set a safety margin in seconds. The default timezone is **Asia/Colombo** and the default margin is **60 seconds**. The app subtracts the predicted duration and margin from the deadline.

Select **How accurate is it?** to see per-laptop and overall errors for CatBoost, Ridge, and the workload-median baseline in seconds and milliseconds. The overall mean absolute error (MAE) gives every laptop equal weight. The app marks the lowest error, including ties, and uses the all-laptop CatBoost model for manual predictions.

To reproduce a held-out example with the local v3 benchmark results, choose **Laptop 1** and **Bundled CSV · ZIP level 1** under **Explore a held-out example**. If a workload appears more than once, the picker includes its recorded session and power settings. Click **Reveal measured runtime** to show the measured median from the successful repetitions and all three absolute errors in milliseconds. Changing the laptop or workload hides the measurement and errors until the next reveal. Laptop numbering and available workloads depend on the imported benchmark sessions.

The example uses fold predictions from `held_out_predictions.csv` and the matching `evaluation_report.json` in the model directory. Run `.venv/bin/python -m wattoptima train-runtime` to regenerate both files and the live model after importing new benchmarks. Unseen-laptop accuracy requires at least two eligible laptops.

### Run the tests

```bash
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest -q
```

## Related Project

| Repository | Description |
|---|---|
| [WattOptima](https://github.com/arrathikan/WattOptima) | Main machine learning and workload scheduling platform |
| [WattOptima-Benchmark-Collector](https://github.com/arrathikan/WattOptima-Benchmark-Collector) | Standalone benchmark and dataset collection application |

Both projects are developed independently and connected through a shared benchmark data format.

## Scope and Limitations

The initial implementation focuses on CPU-based batch workloads and local Kubernetes execution.

Energy consumption will be measured where supported or estimated using documented methods. Models trained on personal computing devices will require validation on the target execution infrastructure.

Simulated execution regions and estimated carbon savings will not be presented as verified physical emission reductions.

## Project Status

**Currently in development.**

The project is focused on dataset collection, traditional machine learning experimentation, and the development of a reliable carbon-aware workload scheduling architecture.

## Author

**Aravinthan Arrathikasarma**

AI Undergraduate — University of Moratuwa

[GitHub](https://github.com/arrathikan) · [LinkedIn](https://www.linkedin.com/in/aravinthan-arrathikasarma/)

---

<p align="center">
  <strong>WattOptima</strong><br>
  Predict. Optimize. Execute.
</p>
