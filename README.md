# WattOptima

WattOptima is a planned local-first scheduler for flexible batch workloads. It is designed to choose when and where a job runs by comparing forecast electricity carbon intensity, estimated energy use, execution cost, and delay. Every candidate must satisfy the workload's deadline, budget, allowed regions, and resource requirements before it can be ranked.

**Project status** — Design stage. The application, API, and local demo are planned. The requirements and architecture documents use the name KairoWatt.

## How scheduling will work

1. **Submit a workload.** Choose a supported batch profile and provide its resource needs, earliest start time, deadline, allowed regions, and budget.
2. **Evaluate execution windows.** Estimate runtime and energy use, then compare candidate time slots across logical regions using carbon-intensity forecasts. A slot must leave room for the predicted 90th-percentile runtime plus a safety margin.
3. **Record the decision.** Rank feasible candidates using the selected policy and record the chosen slot, the decision rationale, and the model, dataset, and policy versions. If no slot qualifies, record the workload as unschedulable.
4. **Run and observe the job.** Dispatch a Kubernetes Job when the selected window opens. Record its execution status, runtime, and estimated operational emissions.

The local demo will use simulated region profiles for carbon intensity, electricity rates, and capacity. Emissions estimates will combine estimated job energy use with the applicable grid carbon intensity. Reports will identify the source and method for each estimate or measurement.

## Planned architecture

| Component | Technology | Responsibility |
| --- | --- | --- |
| Dashboard | Next.js | Submit workloads and inspect scheduling decisions, execution history, and impact estimates. |
| Control plane | Go | Validate requests, manage workload state, enforce scheduling constraints, and dispatch due jobs. |
| Forecasting and optimization | Python, FastAPI | Estimate runtime and energy, serve carbon forecasts, and rank feasible execution windows. |
| Data store | PostgreSQL | Persist workloads, scheduling decisions, execution records, and event history. |
| Event delivery | NATS JetStream | Deliver asynchronous events to consumers such as dashboard projections. |
| Batch execution | Kubernetes Jobs on kind | Run supported batch profiles in a local Kubernetes cluster and report job status. |

## Planned API

| Method and path | Purpose |
| --- | --- |
| `POST /v1/workloads` | Submit a workload and receive its identifier. An idempotency key allows safe submission retries. |
| `GET /v1/workloads/{id}` | Retrieve the workload status and scheduling decision. |
| `GET /v1/workloads/{id}/events` | Retrieve the workload's event history. |

## Roadmap

1. Define the API contracts, add deterministic fixtures, and set up continuous integration.
2. Persist scheduling decisions and make them available through the API.
3. Execute a CPU batch job on a local Kubernetes cluster and verify that dispatch retries preserve a single job per attempt.
4. Replay the same workloads under immediate-start, cheapest-feasible, lowest-estimated-carbon, and WattOptima policies. Compare estimated emissions, cost, delay, and deadline misses.
5. Add the dashboard and telemetry, then validate recovery and package a reproducible local demo.

## Clone the repository

```bash
git clone https://github.com/arrathikan/WattOptima.git
cd WattOptima
```
