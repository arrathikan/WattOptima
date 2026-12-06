"""Compare eight CatBoost settings with nested laptop holdouts and train the selected model."""

import argparse
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from uuid import uuid4

from catboost import CatBoostError

from .analysis import RUN_FIELDS, read_table
from .catboost_report import DEVICE, MEASURED, PREDICTED, within_twenty_percent
from .runtime import (
    CATBOOST_FILENAME, FORM_MISSING_FIELDS, PREDICTIONS_FILENAME, REPORT_FILENAME,
    fit_baseline, fit_bundle, fit_catboost, form_examples, predict_catboost, write_training_outputs,
)
from .runtime_data import RuntimeExample, build_examples
from .runtime_tuning import group_splits, mean_absolute_error_seconds, write_csv

DEFAULT_RUNS = Path("datasets/wattoptima_runtime_v1.csv")
DEFAULT_OUTPUT = Path("data/models/runtime-accuracy-experiment")
PREDICTION_COLUMNS = {
    "original": "original_catboost_prediction_seconds",
    "tuned": "tuned_catboost_prediction_seconds",
    "baseline": "baseline_prediction_seconds",
}
METRIC_FIELDS = (
    "method", "jobs", "within_tolerance", "within_tolerance_pct", "misses",
    "mae_ms", "one_second_correct", "one_second_accuracy_pct",
)
JOB_FIELDS = (
    "training_run_id", "example_index", DEVICE, "session_id", "input_id", "input_type",
    "input_bytes", "compression_level", "repetition_count", MEASURED, *PREDICTION_COLUMNS.values(),
    PREDICTED, "baseline_fallback",
)


@dataclass(frozen=True, order=True)
class Settings:
    depth: int
    iterations: int
    target: str


ORIGINAL = Settings(4, 150, "log")
SETTINGS_FIELDS = ("depth", "iterations", "target")
CANDIDATES = tuple(
    Settings(depth, iterations, target)
    for depth in (2, 4) for iterations in (75, 150) for target in ("raw", "log")
)


def predict_for_settings(
    train: list[RuntimeExample], test: list[RuntimeExample], settings: Settings,
) -> list[float]:
    model = fit_catboost(train, **asdict(settings))
    return predict_catboost(model, ((e.workload, e.hardware) for e in test), target=settings.target)


def select_settings(
    examples: list[RuntimeExample], outer_laptop: str = "",
) -> tuple[Settings, list[dict]]:
    if any(example.device_id == outer_laptop for example in examples):
        raise RuntimeError("An outer test laptop entered grouped model selection.")
    folds = [
        ([examples[i] for i in train], [examples[i] for i in validation])
        for train, validation in group_splits(examples)
    ]
    actuals = [Decimal(str(e.runtime_seconds)) for _, validation in folds for e in validation]
    scores = {}
    for settings in CANDIDATES:
        by_fold = [predict_for_settings(train, validation, settings) for train, validation in folds]
        predictions = (prediction for values in by_fold for prediction in values)
        hits = sum(within_twenty_percent(actual, Decimal(str(prediction)))
                   for actual, prediction in zip(actuals, predictions, strict=True))
        mae_ms = 1000 * fmean(
            mean_absolute_error_seconds(validation, values)
            for (_, validation), values in zip(folds, by_fold, strict=True)
        )
        scores[settings] = hits, mae_ms
    selected = min(CANDIDATES, key=lambda settings: (-scores[settings][0], scores[settings][1], settings))
    return selected, [
        {
            "outer_laptop": outer_laptop, **asdict(settings), "validation_jobs": len(actuals),
            "within_tolerance": hits, "within_tolerance_pct": 100 * hits / len(actuals),
            "mae_ms": mae_ms, "selected": settings == selected,
        }
        for settings, (hits, mae_ms) in scores.items()
    ]


def metrics(jobs: list[dict], method: str, *, prediction_column: str | None = None) -> dict:
    errors = defaultdict(list)
    hits = one_second = 0
    for row in jobs:
        actual = Decimal(str(row[MEASURED]))
        predicted = Decimal(str(row[prediction_column or PREDICTION_COLUMNS[method]]))
        hits += within_twenty_percent(actual, predicted)
        one_second += (actual <= 1) == (predicted <= 1)
        errors[row[DEVICE]].append(float(abs(actual - predicted)))
    return {
        "method": method, "jobs": len(jobs), "within_tolerance": hits,
        "within_tolerance_pct": 100 * hits / len(jobs), "misses": len(jobs) - hits,
        "mae_ms": 1000 * fmean(fmean(values) for values in errors.values()),
        "one_second_correct": one_second, "one_second_accuracy_pct": 100 * one_second / len(jobs),
    }


def evaluate_accuracy(examples: list[RuntimeExample]) -> tuple[list[dict], list[dict], list[dict]]:
    fold_results, validation_scores, jobs = [], [], []
    for train_indices, test_indices in group_splits(examples):
        train = [examples[i] for i in train_indices]
        test = [examples[i] for i in test_indices]
        laptop = test[0].device_id
        training_laptops = sorted({e.device_id for e in train})
        if laptop in training_laptops:
            raise RuntimeError("A test laptop entered outer-fold training.")
        original = predict_for_settings(train, test, ORIGINAL)
        medians, fallback = fit_baseline(train)
        selected, scores = select_settings(train, laptop)
        validation_scores.extend(scores)
        tuned = original if selected == ORIGINAL else predict_for_settings(train, test, selected)
        laptop_jobs = []
        for index, e, original_s, tuned_s in zip(test_indices, test, original, tuned, strict=True):
            workload = e.workload
            laptop_jobs.append({
                "example_index": int(index) + 1, DEVICE: laptop, "session_id": e.session_id,
                "input_id": workload.input_id, "input_type": workload.input_type,
                "input_bytes": workload.input_bytes, "compression_level": workload.compression_level,
                "repetition_count": e.repetition_count, MEASURED: e.runtime_seconds,
                PREDICTION_COLUMNS["original"]: original_s,
                PREDICTION_COLUMNS["tuned"]: tuned_s,
                PREDICTION_COLUMNS["baseline"]: medians.get(workload.key, fallback),
                "baseline_fallback": workload.key not in medians,
            })
        jobs.extend(laptop_jobs)
        for method, settings in (("original", ORIGINAL), ("tuned", selected), ("baseline", None)):
            fold_results.append({
                DEVICE: laptop, "training_laptops": " ".join(training_laptops),
                **(asdict(settings) if settings else dict.fromkeys(SETTINGS_FIELDS, "")),
                **metrics(laptop_jobs, method),
            })
    if sorted(row["example_index"] for row in jobs) != list(range(1, len(examples) + 1)):
        raise RuntimeError("Expected exactly one outer prediction per eligible job.")
    return fold_results, validation_scores, jobs


def train_experiment(source: Path, output: Path) -> dict:
    names = (
        CATBOOST_FILENAME, REPORT_FILENAME, PREDICTIONS_FILENAME,
        "fold_results.csv", "validation_scores.csv", "workload_results.csv", "summary.csv",
    )
    if source in {output / name for name in names}:
        raise ValueError("Use a runs CSV outside the experiment output paths.")
    recorded_examples, dataset = build_examples(read_table(source, RUN_FIELDS, "Benchmark runs CSV"))
    devices = dataset["eligible_devices"]
    if devices < 3:
        raise ValueError("Nested accuracy evaluation requires at least three eligible laptops.")
    examples = form_examples(recorded_examples)
    fold_results, validation_scores, jobs = evaluate_accuracy(examples)
    summary = [metrics(jobs, method) for method in PREDICTION_COLUMNS]
    original, tuned, _ = summary
    final_method = "tuned" if tuned["within_tolerance"] > original["within_tolerance"] else "original"
    final = ORIGINAL
    if final_method == "tuned":
        final, scores = select_settings(examples)
        validation_scores.extend(scores)

    run_id = uuid4().hex
    grouped = defaultdict(list)
    for row in jobs:
        row["training_run_id"] = run_id
        row[PREDICTED] = row[PREDICTION_COLUMNS[final_method]]
        grouped[row["input_id"], row["input_bytes"], row["compression_level"]].append(row)
    workload_results = [
        {"input_id": input_id, "input_bytes": size, "compression_level": level, **metrics(group, method)}
        for (input_id, size, level), group in sorted(grouped.items()) for method in PREDICTION_COLUMNS
    ]
    bundle = fit_bundle(recorded_examples, "catboost", run_id, **asdict(final), form_inputs_only=True)
    bundle["training"] = {"devices": devices, "examples": len(examples), "evidence_scope": "nested_device_holdout"}
    report = {
        "training_run_id": run_id, "model_available": True, "runs_file": source.name,
        "catboost_version": bundle["catboost_version"], "feature_schema": bundle["feature_schema"],
        "dataset": dataset, "training": bundle["training"], "excluded_form_fields": FORM_MISSING_FIELDS,
        "learning_rate": 0.05, "random_seed": 42, "validation_protocol": "nested_leave_one_device_out",
        "within_tolerance_target_pct": 80, "evaluation": summary, "final_method": final_method,
        "final_settings": asdict(final),
    }

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".runtime-accuracy-", dir=output) as staging:
        temporary = Path(staging)
        write_training_outputs(temporary, report, jobs, {CATBOOST_FILENAME: bundle}, prediction_fields=JOB_FIELDS)
        write_csv(temporary / "summary.csv", METRIC_FIELDS, summary)
        write_csv(temporary / "fold_results.csv", (DEVICE, "training_laptops", *SETTINGS_FIELDS, *METRIC_FIELDS),
                  fold_results)
        write_csv(temporary / "workload_results.csv", ("input_id", "input_bytes", "compression_level", *METRIC_FIELDS),
                  workload_results)
        write_csv(temporary / "validation_scores.csv", (
            "outer_laptop", *SETTINGS_FIELDS, "validation_jobs", "within_tolerance",
            "within_tolerance_pct", "mae_ms", "selected",
        ), validation_scores)
        for name in names:
            if (output / name).is_dir():
                raise IsADirectoryError(f"Experiment output path is a directory: {output / name}")
        for name in names:
            (temporary / name).replace(output / name)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-file", type=Path, default=DEFAULT_RUNS, help="real benchmark runs CSV")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="experiment results and final bundle")
    args = parser.parse_args(argv)
    try:
        report = train_experiment(args.runs_file.expanduser().resolve(), args.output_dir.expanduser().resolve())
    except (OSError, ValueError, RuntimeError, CatBoostError) as exc:
        print(f"Runtime accuracy experiment failed. {exc}", file=sys.stderr)
        return 2
    print(f"Evaluated {report['training']['examples']} jobs across {report['training']['devices']} held-out laptops.")
    for row in report["evaluation"]:
        print(f"{row['method'].capitalize():8} {row['within_tolerance']}/{row['jobs']} "
              f"within ±20% ({row['within_tolerance_pct']:.2f}%), MAE {row['mae_ms']:.3f} ms, "
              f"one-second accuracy {row['one_second_accuracy_pct']:.2f}%")
    final = report["final_settings"]
    print(f"Final model uses {report['final_method']} settings with depth {final['depth']}, "
          f"{final['iterations']} iterations and a {final['target']} target.")
    print(f"Saved results and bundle to {args.output_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
