"""Summarize CatBoost predictions saved by leave-one-device-out evaluation."""

import argparse
import sys
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, DecimalException, InvalidOperation
from pathlib import Path
from statistics import mean

from .analysis import read_table

DEVICE = "held_out_device_id"
MEASURED = "observed_runtime_seconds"
PREDICTED = "catboost_prediction_seconds"
REQUIRED_COLUMNS = (DEVICE, MEASURED, PREDICTED)
LOWER_BOUND = Decimal("0.8")
UPPER_BOUND = Decimal("1.2")
GENERATE_PREDICTIONS = (
    ".venv/bin/python -m wattoptima train-runtime --runs-file datasets/wattoptima_runtime_v1.csv "
    "--output-dir data/models/runtime-dataset"
)


@dataclass(frozen=True)
class Performance:
    examples: int
    laptops: int
    within_tolerance: int
    mae_ms: Decimal
    rmse_ms: Decimal
    r_squared: Decimal | None


def read_runtime(row: dict[str, str], column: str, record: int) -> Decimal:
    try:
        value = Decimal(row[column])
    except InvalidOperation as exc:
        raise ValueError(f"Record {record} must have a numeric {column}.") from exc
    if not value.is_finite():
        raise ValueError(f"Record {record} must have a finite {column}.")
    return value


def summarize(rows: list[dict[str, str]]) -> Performance:
    if not rows:
        raise ValueError("The CSV contains no held-out examples.")
    errors_by_laptop = defaultdict(list)
    measured_runtimes = []
    squared_error = Decimal(0)
    within_tolerance = 0
    for record, row in enumerate(rows, 1):
        laptop = row[DEVICE].strip()
        if not laptop:
            raise ValueError(f"Record {record} is missing its {DEVICE}.")
        actual = read_runtime(row, MEASURED, record)
        if actual <= 0:
            raise ValueError(f"Record {record} must have a positive {MEASURED}.")
        predicted = read_runtime(row, PREDICTED, record)
        # Compare the CSV's decimal values so a boundary is not lost to binary rounding.
        within_tolerance += LOWER_BOUND * actual <= predicted <= UPPER_BOUND * actual
        error = abs(predicted - actual)
        errors_by_laptop[laptop].append(error)
        squared_error += error ** 2
        measured_runtimes.append(actual)

    count = len(rows)
    mae = mean(mean(errors) for errors in errors_by_laptop.values())
    rmse = (squared_error / count).sqrt()
    r_squared = None
    if any(actual != measured_runtimes[0] for actual in measured_runtimes):
        actual_mean = mean(measured_runtimes)
        total_variation = sum((actual - actual_mean) ** 2 for actual in measured_runtimes)
        r_squared = 1 - squared_error / total_variation
    return Performance(count, len(errors_by_laptop), within_tolerance, mae * 1000, rmse * 1000, r_squared)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m wattoptima check-catboost",
        description="Report CatBoost performance from saved held-out laptop predictions.",
    )
    parser.add_argument("--predictions-file", type=Path, required=True, help="held_out_predictions.csv from train-runtime")
    path = parser.parse_args(argv).predictions_file.expanduser()
    try:
        performance = summarize(read_table(path, REQUIRED_COLUMNS, "Held-out predictions CSV"))
    except ValueError as exc:
        print(f"CatBoost performance check failed. {exc}", file=sys.stderr)
        if isinstance(exc.__cause__, FileNotFoundError):
            print(f"Generate the V1 held-out predictions with:\n{GENERATE_PREDICTIONS}", file=sys.stderr)
        return 2
    except DecimalException:
        print("CatBoost performance check failed. A runtime is outside the supported numeric range.", file=sys.stderr)
        return 2

    passing = performance.within_tolerance
    count = performance.examples
    r_squared = "undefined" if performance.r_squared is None else f"{performance.r_squared:.3f}"
    metrics = (
        ("Predictions within ±20% of measured runtime", f"{passing / count:.2%} ({passing} of {count})"),
        ("Mean absolute error (MAE)", f"{performance.mae_ms:.3f} ms"),
        ("Root mean squared error (RMSE)", f"{performance.rmse_ms:.3f} ms"),
        ("R² score", r_squared),
    )
    width = max(len(label) for label, _ in metrics)
    print("CatBoost model performance")
    print(f"Evaluated examples: {count} | Held-out laptops: {performance.laptops}")
    print()
    print(f"{'Evaluation metric':<{width}}  Current result")
    for label, value in metrics:
        print(f"{label:<{width}}  {value}")
    return 0
