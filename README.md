# WattOptima

### Machine Learning-Powered Carbon-Aware Workload Scheduling and Energy Optimization

**Predict. Optimize. Execute.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Go](https://img.shields.io/badge/Go-00ADD8?style=flat-square&logo=go&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-326CE5?style=flat-square&logo=kubernetes&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-000000?style=flat-square&logo=nextdotjs&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow?style=flat-square)

---

## Overview

**WattOptima** is a machine learning-powered workload scheduling and energy optimization platform designed to minimize estimated carbon emissions and electricity costs associated with computational workloads.

The system leverages traditional machine learning algorithms to predict workload execution time, energy consumption, and future electricity carbon intensity. These predictions are integrated with a constrained multi-objective optimization engine to determine the most suitable execution time and region while respecting workload deadlines, resource requirements, and budget constraints.

WattOptima combines machine learning, sustainable computing, distributed systems, cloud-native infrastructure, explainable AI, and MLOps into a unified intelligent workload orchestration platform.

The project exclusively uses traditional machine learning and statistical forecasting techniques for its predictive intelligence, without relying on artificial neural networks, deep learning, large language models, or agentic AI.

---

## Problem Statement

Modern computational infrastructure executes large volumes of workloads, including machine learning training, data processing, scientific simulations, and batch computing.

Conventional workload scheduling approaches often prioritize immediate execution and resource availability without explicitly considering:

- Electricity carbon intensity.
- Variations in electricity prices.
- Workload energy consumption.
- Future resource availability.
- Flexible execution deadlines.
- Environmental sustainability.

Since electricity generation and carbon intensity vary across time and geographical regions, executing flexible workloads at suitable times can potentially reduce operational emissions and electricity expenses.

WattOptima addresses this problem through predictive machine learning and constraint-aware workload scheduling.

---

## Project Objectives

- Develop an original multi-device computational workload dataset.
- Train traditional machine learning models for workload runtime prediction.
- Develop energy consumption prediction or calibrated estimation methods.
- Forecast future electricity carbon intensity.
- Implement constraint-aware, multi-objective workload scheduling.
- Automatically execute approved workloads using Kubernetes.
- Provide explainable predictions and scheduling decisions.
- Evaluate performance against conventional scheduling strategies.
- Establish reproducible machine learning and MLOps pipelines.
- Demonstrate the application of machine learning in sustainable computing.

---

## Key Features

### Intelligent Runtime Prediction

Predict workload execution time using hardware specifications, workload characteristics, resource configurations, and historical benchmark measurements.

Support median and conservative runtime estimates for deadline-aware scheduling.

### Energy Consumption Estimation

Estimate workload energy consumption using hardware characteristics, predicted runtime, resource utilization estimates, and available power measurements.

Clearly distinguish measured, modeled, and proxy-based energy values.

### Carbon Intensity Forecasting

Forecast future electricity carbon intensity using historical electricity data and traditional time-series forecasting techniques.

### Multi-Objective Optimization

Determine suitable workload execution slots by balancing:

- Estimated carbon emissions.
- Estimated execution costs.
- Execution delay.
- Deadline requirements.
- Computing resource availability.
- Regional and budget constraints.

### Automated Workload Execution

Automatically dispatch approved computational workloads using containerized Kubernetes Jobs.

### Explainable Machine Learning

Provide interpretable model predictions and scheduling explanations using feature importance, SHAP, and transparent optimization rules.

### Original Benchmark Dataset

Collect computational performance measurements across heterogeneous devices through the WattOptima Benchmark Collector.

### Event-Driven Architecture

Support reliable asynchronous communication, persistent event history, retry handling, and duplicate execution prevention.

### Monitoring and Analytics

Visualize workload execution, prediction performance, carbon intensity forecasts, estimated savings, and system health.

### MLOps

Support experiment tracking, dataset versioning, model versioning, performance evaluation, drift monitoring, and controlled model updates.

---

## System Architecture

```mermaid
flowchart TD
    A[WattOptima Benchmark Collector] --> B[Benchmark Dataset]
    C[Historical Carbon Intensity Data] --> D[External Datasets]
    E[Energy and Electricity Price Data] --> D

    B --> F[Data Preprocessing and Feature Engineering]
    D --> F

    F --> G[Traditional ML Training]

    G --> H[Runtime Prediction Model]
    G --> I[Energy Prediction or Estimation]
    G --> J[Carbon Forecasting Model]

    H --> K[Python Intelligence Service]
    I --> K
    J --> K

    L[Next.js Web Dashboard] --> M[Go Control Plane]
    M <--> K

    K --> N[Constrained Optimization Engine]
    N --> K

    M <--> O[(PostgreSQL)]
    O --> P[NATS JetStream]

    M --> Q[Workload Dispatcher]
    Q --> R[Kubernetes Cluster]
    R --> S[Execution Monitoring]
    S --> M

    S --> T[Evaluation and MLOps]
    T --> F
```

---

## Machine Learning Architecture

WattOptima consists of three primary predictive components.

| Component | Problem Type | Expected Output |
|---|---|---|
| Runtime Prediction | Supervised Regression | Estimated execution duration |
| Energy Prediction | Regression or Calibrated Estimation | Estimated energy consumption |
| Carbon Forecasting | Time-Series Forecasting | Future electricity carbon intensity |

### Proposed Machine Learning Algorithms

| Algorithm | Application |
|---|---|
| Linear Regression | Baseline regression |
| Ridge Regression | Regularized regression |
| Decision Tree Regressor | Nonlinear baseline |
| Random Forest Regressor | Ensemble-based prediction |
| Gradient Boosting Regressor | Advanced regression |
| XGBoost Regressor | Runtime, energy, and carbon prediction |
| Quantile Regression | Risk-aware runtime estimation |
| ARIMA / SARIMA | Statistical time-series forecasting |

Final models will be selected based on experimental evaluation rather than predetermined assumptions.

### Machine Learning Pipeline

```mermaid
flowchart LR
    A[Raw Data] --> B[Data Validation]
    B --> C[Data Cleaning]
    C --> D[Exploratory Data Analysis]
    D --> E[Feature Engineering]
    E --> F[Dataset Splitting]
    F --> G[Model Training]
    G --> H[Hyperparameter Tuning]
    H --> I[Model Evaluation]
    I --> J[Explainability]
    J --> K[Model Registry]
    K --> L[Model Serving]
    L --> M[Performance Monitoring]
```

### Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)
- Quantile Pinball Loss
- Prediction Interval Coverage

Workload models will be evaluated using device-grouped dataset splits to prevent information leakage between training and testing devices.

Carbon forecasting models will be evaluated using chronological dataset splits.

---

## Dataset Collection

### WattOptima Multi-Device Workload Dataset

A major contribution of WattOptima is the development of an original computational performance dataset collected across heterogeneous computing devices.

The dataset will be generated using a custom Python-based benchmarking application distributed to consenting participants.

### WattOptima Benchmark Collector

The benchmarking application will automatically execute standardized computational workloads and record hardware specifications, workload configurations, and execution measurements.

Supported benchmark workloads are planned to include:

- Random Forest model training.
- XGBoost model training.
- K-Means clustering.
- Matrix multiplication.
- CSV data processing.
- File compression.

Each workload will be executed using multiple configurations and repetitions to capture performance variations across devices.

### Dataset Features

| Feature | Description |
|---|---|
| device_id | Anonymous device identifier |
| cpu_model | Processor model |
| cpu_architecture | Processor architecture |
| physical_cpu_cores | Number of physical CPU cores |
| logical_cpu_cores | Number of logical CPU cores |
| ram_gb | Total memory capacity |
| available_ram_mb | Available memory before execution |
| operating_system | Operating system |
| workload_type | Benchmark workload category |
| dataset_size_mb | Input dataset size |
| record_count | Number of input records |
| feature_count | Number of input features |
| cpu_workers | Configured CPU workers |
| cpu_load_before | CPU utilization before execution |
| power_source | Battery or AC power |
| power_mode | Device power configuration |

### Observed Results and Target Variables

| Variable | Description |
|---|---|
| runtime_seconds | Actual workload execution time |
| average_cpu_usage | Observed average CPU utilization |
| peak_cpu_usage | Observed peak CPU utilization |
| peak_memory_mb | Observed peak memory consumption |
| energy_kwh | Energy consumption, when available |
| energy_method | Measurement or estimation method |
| execution_status | Workload execution outcome |

Post-execution measurements will not be used directly as pre-execution prediction features.

### Dataset Collection Target

| Parameter | Initial Target |
|---|---:|
| Participants | 30 |
| Workload types | 6 |
| Configurations per workload | 5 |
| Repetitions per configuration | 3 |
| Records per device | 90 |
| Expected benchmark records | 2,700 |

These values represent planned collection targets, not completed dataset statistics.

### External Datasets

| Dataset | Purpose |
|---|---|
| Original WattOptima Benchmark Dataset | Runtime and resource prediction |
| Alibaba Cluster Trace | Additional workload benchmarking |
| SWEAT / PM100 | Energy consumption research |
| UK Carbon Intensity Dataset | Carbon intensity forecasting |
| Open Power System Data | Electricity price analysis |

External datasets will be reviewed for licensing, feature compatibility, coverage, and suitability before integration.

### Data Privacy

- Participation will be voluntary and consent-based.
- Device identifiers will be anonymized.
- Personal files and browsing information will not be collected.
- Hardware serial numbers and unnecessary personal identifiers will not be collected.
- Participants will be able to stop benchmark execution.
- Public dataset releases will require appropriate participant consent.
- Missing energy measurements will be recorded as unknown rather than assumed to be zero.

---

## Workload Scheduling and Optimization

WattOptima evaluates candidate execution slots using predicted runtime, energy consumption, carbon intensity, electricity prices, and resource availability.

### Carbon Emission Estimation

The estimated operational carbon emissions of a workload are calculated as:

$$
C = E \times I
$$

Where:

- **C** represents estimated operational carbon emissions in gCO₂e.
- **E** represents workload energy consumption in kWh.
- **I** represents electricity carbon intensity in gCO₂e/kWh.

For workloads spanning multiple time intervals, emissions are calculated using the corresponding energy and carbon intensity values for each interval.

### Multi-Objective Optimization

The scheduling objective minimizes a weighted combination of normalized carbon emissions, execution cost, and scheduling delay.

$$
\min J = w_c C_n + w_p P_n + w_d D_n
$$

Where:

- **Cₙ** represents normalized carbon emissions.
- **Pₙ** represents normalized execution cost.
- **Dₙ** represents normalized execution delay.
- **w** represents configurable objective weights.

### Scheduling Constraints

Every candidate execution slot must satisfy:

- Earliest permitted execution time.
- Workload deadline.
- Conservative runtime estimate and safety margin.
- CPU and memory requirements.
- Available computing capacity.
- Permitted execution regions.
- Data residency requirements.
- Maximum permitted budget.

Infeasible candidates are rejected before optimization.

If no valid execution slot exists, the workload is marked as `UNSCHEDULABLE`.

---

## Scheduling Strategy Comparison

WattOptima will be evaluated against multiple scheduling strategies.

| Strategy | Description |
|---|---|
| Immediate Execution | Execute at the earliest feasible time |
| Cost-Aware Scheduling | Minimize estimated execution cost |
| Carbon-Aware Scheduling | Minimize estimated operational emissions |
| WattOptima Balanced Scheduling | Balance emissions, cost, and execution delay |

All strategies will be evaluated using identical workload requests, datasets, and resource constraints.

### System Evaluation Metrics

- Estimated carbon emission reduction.
- Estimated execution cost reduction.
- Deadline completion rate.
- Deadline violation rate.
- Average workload waiting time.
- Scheduling decision latency.
- Workload execution reliability.
- Prediction accuracy.

---

## Workload Lifecycle

```mermaid
stateDiagram-v2
    [*] --> SUBMITTED

    SUBMITTED --> ANALYZING
    SUBMITTED --> CANCELLED

    ANALYZING --> SCHEDULED
    ANALYZING --> UNSCHEDULABLE
    ANALYZING --> CANCELLED

    SCHEDULED --> RUNNING
    SCHEDULED --> CANCELLED
    SCHEDULED --> FAILED

    RUNNING --> SUCCEEDED
    RUNNING --> FAILED
    RUNNING --> CANCELLED

    SUCCEEDED --> [*]
    FAILED --> [*]
    CANCELLED --> [*]
    UNSCHEDULABLE --> [*]
```

---

## Technology Stack

### Data Collection and Engineering

| Technology | Purpose |
|---|---|
| Python | Benchmark collection and data processing |
| psutil | CPU and memory monitoring |
| NumPy | Computational benchmarks |
| Pandas | Data manipulation and preprocessing |
| Tkinter | Benchmark collector interface |
| PyInstaller | Desktop application packaging |
| Jupyter Notebook | Exploratory data analysis |

### Machine Learning and Optimization

| Technology | Purpose |
|---|---|
| Scikit-learn | Traditional machine learning |
| XGBoost | Gradient boosting models |
| Statsmodels | Statistical forecasting |
| SHAP | Explainable machine learning |
| Joblib | Model serialization |
| OR-Tools | Optional advanced optimization |

### Backend and Database

| Technology | Purpose |
|---|---|
| Go | Control plane and workload orchestration |
| FastAPI | Machine learning inference service |
| PostgreSQL | Persistent storage |
| NATS JetStream | Event-driven communication |
| Pydantic | Data validation |

### Frontend

| Technology | Purpose |
|---|---|
| Next.js | Web application |
| TypeScript | Type-safe frontend development |
| Tailwind CSS | User interface styling |
| Recharts | Data visualization |

### Infrastructure and DevOps

| Technology | Purpose |
|---|---|
| Docker | Containerization |
| Docker Compose | Local service orchestration |
| Kubernetes | Workload execution |
| Kind | Local Kubernetes environment |
| GitHub Actions | Continuous integration and delivery |

### MLOps and Observability

| Technology | Purpose |
|---|---|
| MLflow | Experiment tracking and model registry |
| DVC | Dataset and model versioning |
| Evidently | Optional model and data drift monitoring |
| Prometheus | Metrics collection |
| Grafana | Monitoring dashboards |
| OpenTelemetry | Distributed tracing |

---

## Proposed Repository Structure

```text
WattOptima/
│
├── benchmark-collector/
│   ├── benchmarks/
│   ├── collectors/
│   ├── exporters/
│   ├── ui/
│   └── tests/
│
├── datasets/
│   ├── raw/
│   ├── processed/
│   ├── external/
│   └── README.md
│
├── notebooks/
│   ├── exploratory-analysis/
│   ├── runtime-prediction/
│   ├── energy-prediction/
│   └── carbon-forecasting/
│
├── ml/
│   ├── preprocessing/
│   ├── features/
│   ├── training/
│   ├── evaluation/
│   ├── explainability/
│   └── artifacts/
│
├── intelligence-service/
│   ├── api/
│   ├── predictors/
│   ├── forecasting/
│   ├── optimizer/
│   └── tests/
│
├── control-plane/
│   ├── cmd/
│   ├── internal/
│   ├── scheduler/
│   ├── dispatcher/
│   ├── events/
│   └── tests/
│
├── frontend/
│   ├── app/
│   ├── components/
│   ├── services/
│   └── tests/
│
├── database/
│   ├── migrations/
│   ├── schemas/
│   └── seeds/
│
├── infrastructure/
│   ├── docker/
│   ├── kubernetes/
│   ├── monitoring/
│   └── mlops/
│
├── tests/
│   ├── integration/
│   ├── end-to-end/
│   └── performance/
│
├── docs/
│   ├── architecture/
│   ├── requirements/
│   ├── datasets/
│   ├── model-cards/
│   └── api/
│
├── .github/
│   └── workflows/
│
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

The repository structure represents the planned implementation and may evolve during development.

---

## Planned API Endpoints

### Workload Management

| Method | Endpoint | Description |
|---|---|---|
| POST | `/v1/workloads` | Submit a workload |
| GET | `/v1/workloads` | Retrieve workloads |
| GET | `/v1/workloads/{id}` | Retrieve workload details |
| GET | `/v1/workloads/{id}/events` | Retrieve workload event history |
| POST | `/v1/workloads/{id}/cancel` | Request workload cancellation |

### Machine Learning Intelligence

| Method | Endpoint | Description |
|---|---|---|
| POST | `/predict/runtime` | Predict workload runtime |
| POST | `/predict/energy` | Estimate energy consumption |
| POST | `/predict/carbon` | Forecast carbon intensity |
| POST | `/optimize` | Recommend execution slot |
| GET | `/models` | Retrieve model metadata |
| GET | `/health` | Check service health |

### Evaluation

| Method | Endpoint | Description |
|---|---|---|
| POST | `/v1/replays` | Execute offline policy comparison |
| GET | `/v1/replays/{id}` | Retrieve evaluation results |

---

## MLOps Workflow

```mermaid
flowchart TD
    A[Data Collection] --> B[Dataset Validation]
    B --> C[Dataset Versioning]
    C --> D[Model Training]
    D --> E[Experiment Tracking]
    E --> F[Model Evaluation]
    F --> G{Acceptance Criteria Met?}

    G -->|No| D
    G -->|Yes| H[Model Registry]

    H --> I[Approved Model Deployment]
    I --> J[Prediction Monitoring]
    J --> K[Drift Detection]
    K --> L[Controlled Retraining]
    L --> D
```

Model updates will be versioned, evaluated, and approved before deployment.

---

## Development Roadmap

### Phase 1 — Project Initialization

- [ ] Step 01: Define project requirements and architecture.
- [ ] Step 02: Initialize repository and development environment.

### Phase 2 — Dataset Collection

- [ ] Step 03: Develop WattOptima Benchmark Collector.
- [ ] Step 04: Collect original multi-device benchmark dataset.
- [ ] Step 05: Collect external energy and carbon datasets.

### Phase 3 — Machine Learning

- [ ] Step 06: Perform exploratory data analysis.
- [ ] Step 07: Implement preprocessing and feature engineering.
- [ ] Step 08: Train runtime, energy, and carbon prediction components.
- [ ] Step 09: Evaluate models and implement explainability.

### Phase 4 — Intelligent Optimization

- [ ] Step 10: Implement constraint-aware multi-objective optimization.

### Phase 5 — System Development

- [ ] Step 11: Develop FastAPI intelligence service.
- [ ] Step 12: Develop Go control plane, PostgreSQL, and event integration.
- [ ] Step 13: Integrate Docker and Kubernetes workload execution.
- [ ] Step 14: Develop frontend dashboard.

### Phase 6 — MLOps and Deployment

- [ ] Step 15: Implement MLOps, monitoring, and system evaluation.
- [ ] Step 16: Deploy, document, and demonstrate the platform.

---

## Testing Strategy

WattOptima will incorporate multiple levels of testing.

- Unit testing.
- Data validation testing.
- Machine learning model evaluation.
- API contract testing.
- Database integration testing.
- Optimization constraint testing.
- Event reliability testing.
- Kubernetes workload execution testing.
- Duplicate-dispatch prevention testing.
- Failure recovery testing.
- Frontend end-to-end testing.
- Performance and scalability testing.

---

## Security and Reliability

The system will incorporate the following safeguards:

- Strict request validation.
- Allowlisted workload container images.
- CPU and memory resource limits.
- Workload execution timeouts.
- Least-privilege Kubernetes permissions.
- Environment-based secret management.
- Idempotent workload submission.
- Duplicate execution prevention.
- Persistent workload event history.
- Transactional outbox event delivery.
- Controlled retry and recovery mechanisms.
- Anonymized benchmark data collection.

---

## Getting Started

### Prerequisites

The planned development environment requires:

- Python 3.11+
- Go
- Node.js
- Docker
- Docker Compose
- Kubernetes CLI (kubectl)
- Kind
- Git

### Clone the Repository

```bash
git clone https://github.com/arrathikan/WattOptima.git

cd WattOptima
```

### Development Setup

Installation instructions, environment configuration, service startup commands, model training commands, and benchmark collector usage will be documented as the corresponding development phases are completed.

---

## Research Contributions

WattOptima aims to contribute to the following areas:

1. Original computational workload benchmarking across heterogeneous devices.
2. Traditional machine learning-based workload performance prediction.
3. Risk-aware workload runtime estimation.
4. Carbon intensity forecasting for flexible computing workloads.
5. Multi-objective optimization for sustainable workload execution.
6. Explainable scheduling and prediction decisions.
7. Reproducible evaluation of carbon-aware scheduling strategies.
8. Integration of machine learning with cloud-native workload orchestration.

---

## Scope and Limitations

- The initial implementation focuses on CPU-based batch workloads.
- GPU workloads are considered a potential future extension.
- Energy estimates depend on available measurements and calibration methods.
- Laptop benchmark models require validation on the target execution infrastructure.
- Local execution regions represent logical or simulated infrastructure profiles.
- Simulated carbon reductions do not establish verified physical emission reductions.
- Operational carbon estimates do not include embodied hardware emissions.
- Production deployment requires additional security and infrastructure validation.

All estimated, measured, and simulated results will be explicitly distinguished throughout the platform.

---

## Project Status

**Current Status: In Development**

WattOptima is an active machine learning and sustainable computing project under development.

The initial development phase focuses on project planning, dataset collection, benchmark application development, and traditional machine learning experimentation.

Architecture, implementation details, trained models, and experimental results will be updated progressively throughout development.

---

## Author

**Aravinthan Arrathikasarma**

AI Undergraduate | University of Moratuwa

- GitHub: [arrathikan](https://github.com/arrathikan)
- LinkedIn: [Aravinthan Arrathikasarma](https://www.linkedin.com/in/aravinthan-arrathikasarma/)

---

## License

The project license and dataset distribution terms will be defined before public release.

---

<p align="center">
  <strong>WattOptima</strong><br>
  Predict. Optimize. Execute.<br><br>
  Machine Learning for Sustainable Computing
</p>
