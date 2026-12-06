"""Run a nested leave-one-device-out CatBoost tuning experiment."""

import argparse
import csv
import sys
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from catboost import CatBoostError
from sklearn.model_selection import LeaveOneGroupOut

from .analysis import RUN_FIELDS, read_table
from .runtime import fit_baseline, fit_catboost, predict_catboost
from .runtime_data import RuntimeExample, build_examples

ORIGINAL_V1 = (4, 150)
CANDIDATES = ((2, 75), (2, 150), (4, 75), ORIGINAL_V1)
DEFAULT_OUTPUT_DIR = Path("data/models/runtime-tuning")
SUMMARY_FILE = "outer_summary.csv"
INNER_FILE = "inner_validation.csv"
PREDICTIONS_FILE = "outer_predictions.csv"
SUMMARY_FIELDS = (
    "Held-out laptop", "Selected depth", "Selected iterations",
    "Tuned MAE (ms)", "Original V1 MAE (ms)", "Baseline MAE (ms)",
)
INNER_FIELDS = (
    "held_out_laptop", "validation_laptop", "training_laptops", "depth", "iterations",
    "validation_mae_ms", "mean_validation_mae_ms", "selected",
)
PREDICTION_FIELDS = (
    "example_index", "held_out_laptop", "training_laptops", "session_id", "input_id", "input_bytes",
    "compression_level", "power_source", "power_mode", "repetition_count", "observed_runtime_seconds",
    "tuned_prediction_seconds", "original_v1_prediction_seconds", "baseline_prediction_seconds", "baseline_fallback",
)


def group_splits(examples: list[RuntimeExample]):
    return LeaveOneGroupOut().split(examples, groups=[example.device_id for example in examples])


def predict_for_configuration(
    train: list[RuntimeExample], test: list[RuntimeExample], configuration: tuple[int, int],
) -> list[float]:
    depth, iterations = configuration
    model = fit_catboost(train, depth=depth, iterations=iterations)
    return predict_catboost(model, ((example.workload, example.hardware) for example in test))


def mean_absolute_error_seconds(examples: list[RuntimeExample], predictions: list[float]) -> float:
    return fmean(abs(example.runtime_seconds - prediction)
                 for example, prediction in zip(examples, predictions, strict=True))


def tune_fold(held_out_laptop: str, train: list[RuntimeExample]) -> tuple[tuple[int, int], list[dict]]:
    splits = list(group_splits(train))
    candidate_scores = {}
    inner_rows = []
    for depth, iterations in CANDIDATES:
        scored_folds = []
        for train_indices, validation_indices in splits:
            inner_train = [train[index] for index in train_indices]
            validation = [train[index] for index in validation_indices]
            predictions = predict_for_configuration(inner_train, validation, (depth, iterations))
            scored_folds.append((
                validation[0].device_id, " ".join(sorted({example.device_id for example in inner_train})),
                mean_absolute_error_seconds(validation, predictions),
            ))
        average = fmean(error for _, _, error in scored_folds)
        candidate_scores[depth, iterations] = average
        for validation_laptop, training_laptops, error in scored_folds:
            inner_rows.append({
                "held_out_laptop": held_out_laptop,
                "validation_laptop": validation_laptop,
                "training_laptops": training_laptops,
                "depth": depth,
                "iterations": iterations,
                "validation_mae_ms": error * 1000,
                "mean_validation_mae_ms": average * 1000,
            })

    selected = min(CANDIDATES, key=lambda config: (candidate_scores[config], *config))
    for row in inner_rows:
        row["selected"] = (row["depth"], row["iterations"]) == selected
    return selected, inner_rows


def evaluate_tuning(examples: list[RuntimeExample]) -> tuple[list[dict], list[dict], list[dict]]:
    if len({example.device_id for example in examples}) < 3:
        raise ValueError("Nested tuning requires at least three eligible devices.")

    summary, inner_scores, outer_predictions = [], [], []
    for train_indices, test_indices in group_splits(examples):
        train = [examples[index] for index in train_indices]
        test = [examples[index] for index in test_indices]
        held_out_laptop = test[0].device_id
        selected, inner_rows = tune_fold(held_out_laptop, train)
        inner_scores.extend(inner_rows)

        tuned = predict_for_configuration(train, test, selected)
        original = predict_for_configuration(train, test, ORIGINAL_V1)
        medians, overall_median = fit_baseline(train)
        baseline = [medians.get(example.workload.key, overall_median) for example in test]
        training_laptops = " ".join(sorted({example.device_id for example in train}))
        for index, example, tuned_s, original_s, baseline_s in zip(
            test_indices, test, tuned, original, baseline, strict=True,
        ):
            outer_predictions.append({
                "example_index": int(index) + 1,
                "held_out_laptop": held_out_laptop,
                "training_laptops": training_laptops,
                "session_id": example.session_id,
                "input_id": example.workload.input_id,
                "input_bytes": example.workload.input_bytes,
                "compression_level": example.workload.compression_level,
                "power_source": example.hardware["power_source"] or "unknown",
                "power_mode": example.hardware["power_mode"] or "unknown",
                "repetition_count": example.repetition_count,
                "observed_runtime_seconds": example.runtime_seconds,
                "tuned_prediction_seconds": tuned_s,
                "original_v1_prediction_seconds": original_s,
                "baseline_prediction_seconds": baseline_s,
                "baseline_fallback": example.workload.key not in medians,
            })
        summary.append(dict(zip(SUMMARY_FIELDS, [
            held_out_laptop, *selected,
            *(mean_absolute_error_seconds(test, values) * 1000 for values in (tuned, original, baseline)),
        ], strict=True)))

    if sorted(row["example_index"] for row in outer_predictions) != list(range(1, len(examples) + 1)):
        raise RuntimeError("Expected exactly one outer prediction per example.")
    summary.append(dict(zip(SUMMARY_FIELDS, [
        "Overall", "", "", *(fmean(row[field] for row in summary) for field in SUMMARY_FIELDS[3:]),
    ], strict=True)))
    return summary, inner_scores, outer_predictions


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict]) -> None:
    values = [
        [str(row[field]) for field in SUMMARY_FIELDS[:3]]
        + [f"{row[field]:.3f}" for field in SUMMARY_FIELDS[3:]]
        for row in rows
    ]
    all_rows = [SUMMARY_FIELDS, *values]
    widths = [max(map(len, column)) for column in zip(*all_rows, strict=True)]
    for row in all_rows:
        print(" | ".join(f"{value:<{width}}" for value, width in zip(row, widths, strict=True)).rstrip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-file", type=Path, required=True, help="processed benchmark runs CSV")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="directory for experiment CSVs")
    args = parser.parse_args(argv)
    source = args.runs_file.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    filenames = (SUMMARY_FILE, INNER_FILE, PREDICTIONS_FILE)

    try:
        if source in {output / name for name in filenames}:
            raise ValueError("Use an input CSV separate from the experiment outputs.")
        examples, dataset = build_examples(read_table(source, RUN_FIELDS, "Benchmark runs CSV"))
        summary, inner_scores, outer_predictions = evaluate_tuning(examples)
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".runtime-tuning-", dir=output) as staging:
            temporary = Path(staging)
            write_csv(temporary / SUMMARY_FILE, SUMMARY_FIELDS, summary)
            write_csv(temporary / INNER_FILE, INNER_FIELDS, inner_scores)
            write_csv(temporary / PREDICTIONS_FILE, PREDICTION_FIELDS, outer_predictions)
            for name in filenames:
                if (output / name).is_dir():
                    raise IsADirectoryError(f"Experiment output path is a directory: {output / name}")
            for name in filenames:
                (temporary / name).replace(output / name)
    except (OSError, ValueError, RuntimeError, CatBoostError) as exc:
        print(f"CatBoost tuning failed. {exc}", file=sys.stderr)
        return 2

    print(f"Evaluated {len(examples)} examples across {dataset['eligible_devices']} held-out laptops.")
    print_summary(summary)
    print(f"Saved {', '.join(filenames)} to {args.output_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
