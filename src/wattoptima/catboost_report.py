"""Summarize CatBoost predictions saved by leave-one-device-out evaluation."""

import argparse
import sys
from collections import Counter, defaultdict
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
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int


def read_runtime(row: dict[str, str], column: str, record: int) -> Decimal:
    try:
        value = Decimal(row[column])
    except InvalidOperation as exc:
        raise ValueError(f"Record {record} must have a numeric {column}.") from exc
    if not value.is_finite():
        raise ValueError(f"Record {record} must have a finite {column}.")
    return value


def within_twenty_percent(actual: Decimal, predicted: Decimal) -> bool:
    return LOWER_BOUND * actual <= predicted <= UPPER_BOUND * actual


def summarize(rows: list[dict[str, str]], threshold: Decimal) -> Performance:
    if not rows:
        raise ValueError("The CSV contains no held-out examples.")
    errors_by_laptop = defaultdict(list)
    measured_runtimes = []
    squared_error = Decimal(0)
    within_tolerance = 0
    classifications = Counter()
    for record, row in enumerate(rows, 1):
        laptop = row[DEVICE].strip()
        if not laptop:
            raise ValueError(f"Record {record} is missing its {DEVICE}.")
        actual = read_runtime(row, MEASURED, record)
        if actual <= 0:
            raise ValueError(f"Record {record} must have a positive {MEASURED}.")
        predicted = read_runtime(row, PREDICTED, record)
        # Compare the CSV's decimal values so a boundary is not lost to binary rounding.
        within_tolerance += within_twenty_percent(actual, predicted)
        classifications[actual <= threshold, predicted <= threshold] += 1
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
    return Performance(
        count, len(errors_by_laptop), within_tolerance, mae * 1000, rmse * 1000, r_squared,
        true_positives=classifications[True, True],
        false_positives=classifications[False, True],
        true_negatives=classifications[False, False],
        false_negatives=classifications[True, False],
    )


def parse_threshold(text: str) -> Decimal:
    try:
        threshold = Decimal(text)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("expected a finite number of seconds") from exc
    if not threshold.is_finite():
        raise argparse.ArgumentTypeError("expected a finite number of seconds")
    return threshold


def percentage(numerator: int, denominator: int) -> str:
    return f"{Decimal(numerator) / denominator:.2%}" if denominator else "undefined"


def print_table(title: str, rows: tuple[tuple[str, str], ...]) -> None:
    width = max(len(label) for label, _ in rows)
    print(title)
    print(f"{'Evaluation metric':<{width}}  Current result")
    for label, value in rows:
        print(f"{label:<{width}}  {value}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m wattoptima check-catboost",
        description="Report CatBoost performance from saved held-out laptop predictions.",
    )
    parser.add_argument("--predictions-file", type=Path, required=True, help="held_out_predictions.csv from train-runtime")
    parser.add_argument(
        "--threshold-seconds", type=parse_threshold, default=Decimal("1.0"),
        help="runtime at or below this value counts as Yes (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    path = args.predictions_file.expanduser()
    try:
        performance = summarize(read_table(path, REQUIRED_COLUMNS, "Held-out predictions CSV"), args.threshold_seconds)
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
    runtime_metrics = (
        ("Predictions within ±20% of measured runtime", f"{percentage(passing, count)} ({passing} of {count})"),
        ("Mean absolute error (MAE)", f"{performance.mae_ms:.3f} ms"),
        ("Root mean squared error (RMSE)", f"{performance.rmse_ms:.3f} ms"),
        ("R² score", r_squared),
    )
    tp = performance.true_positives
    fp = performance.false_positives
    tn = performance.true_negatives
    fn = performance.false_negatives
    correct = tp + tn
    classification_metrics = (
        ("Classification accuracy", f"{percentage(correct, count)} ({correct} of {count} correct decisions)"),
        ("Classification precision", percentage(tp, tp + fp)),
        ("Classification recall", percentage(tp, tp + fn)),
        ("Classification F1-score", percentage(2 * tp, 2 * tp + fp + fn)),
        ("True positives (TP)", str(tp)),
        ("False positives (FP)", str(fp)),
        ("True negatives (TN)", str(tn)),
        ("False negatives (FN)", str(fn)),
    )
    print("CatBoost model performance")
    print(f"Evaluated jobs: {count} | Held-out laptops: {performance.laptops}")
    print()
    print_table("Runtime prediction performance", runtime_metrics)
    print()
    threshold = "1 second" if args.threshold_seconds == 1 else f"{args.threshold_seconds} seconds"
    print_table(f"Does the ZIP job finish within {threshold}?", classification_metrics)
    return 0
