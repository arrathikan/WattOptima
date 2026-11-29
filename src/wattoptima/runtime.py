"""Train and evaluate runtime predictors, then serve local predictions."""

import argparse
import csv
import json
import pickle
import sys
from collections import defaultdict
from dataclasses import asdict
from math import exp, isfinite, log
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from uuid import uuid4

import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .analysis import DEFAULT_RUNS_FILE, RUN_FIELDS, read_table
from .runtime_data import (
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, RuntimeExample, Workload, build_examples,
    feature_schema, feature_vector, runtime_median, validate_hardware,
)

MODEL_VERSION = "zip-runtime-v1"
DEFAULT_OUTPUT_DIR = Path("data/models/runtime")
MODEL_FILENAME = "runtime_model.pkl"
RIDGE_FILENAME = "runtime_ridge.pkl"
REPORT_FILENAME = "evaluation_report.json"
PREDICTIONS_FILENAME = "held_out_predictions.csv"
PREDICTION_FIELDS = (
    "training_run_id", "held_out_device_id", "session_id", "benchmark_group", "benchmark_version",
    "sample_version", "seed", "input_id", "input_type", "input_bytes", "compression_method",
    "compression_level", "power_source", "power_mode", "repetition_count",
    "observed_runtime_seconds", "baseline_prediction_seconds", "ridge_prediction_seconds", "baseline_fallback",
)
WORKLOAD_GROUPS = ("size_baseline", "file_level_comparison")


def fit_baseline(examples: list[RuntimeExample]) -> tuple[dict[tuple[str, int], float], float]:
    configurations = defaultdict(list)
    for example in examples:
        configurations[example.workload.key].append(example.runtime_seconds)
    return (
        {key: runtime_median(values) for key, values in configurations.items()},
        runtime_median([example.runtime_seconds for example in examples]),
    )


def fit_ridge(examples: list[RuntimeExample]) -> Pipeline:
    numeric_end = len(NUMERIC_FEATURES)
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    features = ColumnTransformer([
        ("numeric", numeric, list(range(numeric_end))),
        ("categorical", categorical, list(range(numeric_end, numeric_end + len(CATEGORICAL_FEATURES)))),
    ])
    model = Pipeline([("features", features), ("ridge", Ridge(alpha=1.0))])
    model.fit(
        [feature_vector(example.workload, example.hardware) for example in examples],
        [log(example.runtime_seconds) for example in examples],
    )
    return model


def predict_ridge(model: Pipeline, features: list[list]) -> list[float]:
    try:
        seconds = [exp(float(value)) for value in model.predict(features)]
    except OverflowError as exc:
        raise ValueError("Ridge returned a runtime outside the finite range in seconds.") from exc
    if any(not isfinite(value) or value <= 0 for value in seconds):
        raise ValueError("Ridge returned a nonpositive or nonfinite runtime in seconds.")
    return seconds


def mae_seconds(predictions: list[dict]) -> dict:
    return {
        predictor: fmean(abs(row[f"{predictor}_prediction_seconds"] - row["observed_runtime_seconds"])
                         for row in predictions)
        for predictor in ("baseline", "ridge")
    }


def evaluate(examples: list[RuntimeExample], training_run_id: str) -> tuple[dict, list[dict]]:
    groups = [example.device_id for example in examples]
    per_device = []
    held_out = []
    for train_indices, test_indices in LeaveOneGroupOut().split(examples, groups=groups):
        train = [examples[index] for index in train_indices]
        test = [examples[index] for index in test_indices]
        medians, overall_median = fit_baseline(train)
        ridge = fit_ridge(train)
        ridge_predictions = predict_ridge(
            ridge, [feature_vector(example.workload, example.hardware) for example in test],
        )
        predictions = []
        for example, ridge_prediction in zip(test, ridge_predictions, strict=True):
            key = example.workload.key
            predictions.append({
                "training_run_id": training_run_id, "held_out_device_id": example.device_id,
                "session_id": example.session_id, **asdict(example.workload),
                "power_source": example.hardware["power_source"] or "unknown",
                "power_mode": example.hardware["power_mode"] or "unknown",
                "repetition_count": example.repetition_count, "observed_runtime_seconds": example.runtime_seconds,
                "baseline_prediction_seconds": medians.get(key, overall_median),
                "ridge_prediction_seconds": ridge_prediction, "baseline_fallback": key not in medians,
            })
        by_group = {}
        for group in WORKLOAD_GROUPS:
            selected = [row for row in predictions if row["benchmark_group"] == group]
            if selected:
                by_group[group] = {"examples": len(selected), "mae_seconds": mae_seconds(selected)}
        training_devices = sorted({example.device_id for example in train})
        per_device.append({
            "held_out_device_id": test[0].device_id, "training_device_ids": training_devices,
            "training_devices": len(training_devices), "training_configurations": len(medians),
            "held_out_configurations": len({example.workload.key for example in test}),
            "held_out_examples": len(test), "baseline_fallbacks": sum(row["baseline_fallback"] for row in predictions),
            "mae_seconds": mae_seconds(predictions), "by_workload_group": by_group,
        })
        held_out.extend(predictions)

    macro = {predictor: fmean(fold["mae_seconds"][predictor] for fold in per_device)
             for predictor in ("baseline", "ridge")}
    group_metrics = {}
    for group in WORKLOAD_GROUPS:
        folds = [fold["by_workload_group"][group] for fold in per_device if group in fold["by_workload_group"]]
        group_metrics[group] = {
            "devices": len(folds), "examples": sum(fold["examples"] for fold in folds),
            "macro_mae_seconds": {
                predictor: fmean(fold["mae_seconds"][predictor] for fold in folds) if folds else None
                for predictor in ("baseline", "ridge")
            },
        }
    return {
        "protocol": "leave_one_device_out", "evaluated_devices": len(per_device),
        "baseline_fallbacks": sum(fold["baseline_fallbacks"] for fold in per_device),
        "macro_mae_seconds": macro, "by_workload_group": group_metrics, "per_device": per_device,
    }, held_out


def fit_bundle(examples: list[RuntimeExample], predictor: str, training_run_id: str) -> dict:
    workloads = sorted({example.workload for example in examples})
    return {
        "model_version": MODEL_VERSION, "training_run_id": training_run_id,
        "scikit_learn_version": sklearn.__version__, "predictor": predictor,
        "feature_schema": feature_schema(), "supported_workloads": [asdict(workload) for workload in workloads],
        "model": fit_baseline(examples)[0] if predictor == "baseline" else fit_ridge(examples),
    }


def write_training_outputs(
    output: Path, report: dict, predictions: list[dict], bundle: dict | None, ridge_bundle: dict | None,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    bundles = {MODEL_FILENAME: bundle, RIDGE_FILENAME: ridge_bundle}
    with TemporaryDirectory(prefix=".wattoptima-runtime-", dir=output) as staging:
        temporary = Path(staging)
        with (temporary / REPORT_FILENAME).open("w", encoding="utf-8") as target:
            json.dump(report, target, ensure_ascii=False, indent=2, allow_nan=False)
            target.write("\n")
        with (temporary / PREDICTIONS_FILENAME).open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=PREDICTION_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(predictions)
        for filename, candidate in bundles.items():
            if candidate is not None:
                with (temporary / filename).open("wb") as target:
                    pickle.dump(candidate, target, protocol=pickle.HIGHEST_PROTOCOL)
        for filename in (*bundles, PREDICTIONS_FILENAME, REPORT_FILENAME):
            if (output / filename).is_dir():
                raise IsADirectoryError(f"Runtime output path is a directory: {output / filename}")

        for filename, candidate in bundles.items():
            if candidate is None:
                (output / filename).unlink(missing_ok=True)
            else:
                (temporary / filename).replace(output / filename)
        (temporary / PREDICTIONS_FILENAME).replace(output / PREDICTIONS_FILENAME)
        (temporary / REPORT_FILENAME).replace(output / REPORT_FILENAME)


def train_runtime(
    runs_file: str | Path = DEFAULT_RUNS_FILE, output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict:
    source = Path(runs_file).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if source in {output / filename for filename in (MODEL_FILENAME, RIDGE_FILENAME, PREDICTIONS_FILENAME, REPORT_FILENAME)}:
        raise ValueError("The benchmark runs input must be separate from the runtime outputs.")
    examples, dataset = build_examples(read_table(source, RUN_FIELDS, "Benchmark runs CSV"))
    training_run_id = uuid4().hex
    devices = dataset["eligible_devices"]
    report = {
        "training_run_id": training_run_id, "model_version": MODEL_VERSION,
        "scikit_learn_version": sklearn.__version__, "runs_file": source.name,
        "scope": "Known ZIP_DEFLATED benchmarks on held-out devices",
        "dataset": dataset, "feature_schema": feature_schema(),
        "model_selection": {"predictor": None, "reason": "At least two eligible devices are required."},
        "evaluation": None, "model_available": False,
    }
    predictions = []
    bundle = ridge_bundle = None
    if devices < 2:
        report["status"] = "insufficient_devices"
    else:
        evaluation, predictions = evaluate(examples, training_run_id)
        metrics = evaluation["macro_mae_seconds"]
        predictor = "ridge" if metrics["ridge"] < metrics["baseline"] else "baseline"
        bundle = fit_bundle(examples, predictor, training_run_id)
        ridge_bundle = bundle if predictor == "ridge" else fit_bundle(examples, "ridge", training_run_id)
        report.update(
            status="evaluated",
            evidence_scope="exploratory_two_devices" if devices == 2 else "device_holdout",
            evaluation=evaluation,
            model_selection={
                "predictor": predictor,
                "reason": "Lowest macro-average held-out MAE. The baseline wins ties.",
            },
            model_available=True,
        )
        ridge_bundle["training"] = {
            "devices": devices, "examples": len(examples), "evidence_scope": report["evidence_scope"],
        }
    write_training_outputs(output, report, predictions, bundle, ridge_bundle)
    return report


def load_bundle(path: Path) -> dict:
    try:
        with path.open("rb") as source:
            bundle = pickle.load(source)
    except FileNotFoundError as exc:
        raise ValueError(f"No runtime bundle at {path}. Train with at least two eligible devices first.") from exc
    except (pickle.UnpicklingError, EOFError, ImportError, AttributeError) as exc:
        raise ValueError(f"Could not load the runtime bundle at {path}. Retrain in this environment.") from exc
    if not isinstance(bundle, dict) or bundle.get("model_version") != MODEL_VERSION:
        raise ValueError("Unsupported runtime bundle version. Retrain in this environment.")
    if bundle.get("scikit_learn_version") != sklearn.__version__:
        raise ValueError("The runtime bundle uses a different scikit-learn version. Retrain in this environment.")
    report_path = path.with_name(REPORT_FILENAME)
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or not report.get("model_available") or (
            report.get("training_run_id") != bundle.get("training_run_id")
        ):
            raise ValueError("The runtime bundle and evaluation report refer to different training runs.")
    return bundle


def predict_runtime(bundle: dict, request: object) -> dict:
    if not isinstance(request, dict) or request.keys() != {"workload", "laptop"}:
        raise ValueError("The JSON input must contain workload and laptop objects.")
    workload = request["workload"]
    if (
        not isinstance(workload, dict) or workload.keys() != {"input_id", "compression_level"}
        or not isinstance(workload["input_id"], str) or not workload["input_id"].strip()
        or type(workload["compression_level"]) is not int
    ):
        raise ValueError("workload must specify a nonempty input_id and an integer compression_level.")
    hardware = validate_hardware(request["laptop"])
    configuration = next((
        Workload(**row) for row in bundle["supported_workloads"]
        if (row["input_id"], row["compression_level"]) == (workload["input_id"], workload["compression_level"])
    ), None)
    if configuration is None:
        supported = ", ".join(f"{row['input_id']} at level {row['compression_level']}"
                              for row in bundle["supported_workloads"])
        raise ValueError(f"Unsupported benchmark configuration. Supported configurations are {supported}.")
    predictor = bundle["predictor"]
    if predictor == "baseline":
        seconds = bundle["model"][configuration.key]
    else:
        seconds, = predict_ridge(bundle["model"], [feature_vector(configuration, hardware)])
    return {
        "predicted_runtime_seconds": seconds, "predictor": predictor,
        "model_version": bundle["model_version"], "training_run_id": bundle["training_run_id"],
        "workload": asdict(configuration),
    }


def train_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m wattoptima train-runtime",
                                     description="Train and evaluate runtime predictors on held-out devices.")
    parser.add_argument("--runs-file", type=Path, default=DEFAULT_RUNS_FILE,
                        help="Step 1 benchmark runs CSV (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="folder for the local runtime model and evaluation (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        report = train_runtime(args.runs_file, args.output_dir)
    except (OSError, ValueError) as exc:
        print(f"Runtime training failed: {exc}", file=sys.stderr)
        return 2
    print(f"Runtime report: {args.output_dir / REPORT_FILENAME}")
    if not report["model_available"]:
        devices = report["dataset"]["eligible_devices"]
        print(f"Found {devices} eligible device(s). At least two are required to evaluate and save a predictor.")
        return 0
    evaluation = report["evaluation"]
    macro = evaluation["macro_mae_seconds"]
    print(f"Evaluated {evaluation['evaluated_devices']} held-out devices. "
          f"Macro MAE in seconds: baseline {macro['baseline']:.6g}, Ridge {macro['ridge']:.6g}.")
    if report["evidence_scope"] == "exploratory_two_devices":
        print("The two-device evaluation is exploratory.")
    print(f"Saved {report['model_selection']['predictor']} predictor: {args.output_dir / MODEL_FILENAME}")
    print(f"Saved Ridge candidate: {args.output_dir / RIDGE_FILENAME}")
    return 0


def predict_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m wattoptima predict-runtime",
                                     description="Predict runtime for a known ZIP benchmark.")
    parser.add_argument("--model-file", type=Path, default=DEFAULT_OUTPUT_DIR / MODEL_FILENAME,
                        help="local runtime bundle generated by train-runtime (default: %(default)s)")
    parser.add_argument("--input-file", type=Path, required=True, help="JSON with workload and laptop details")
    args = parser.parse_args(argv)
    try:
        request = json.loads(args.input_file.expanduser().read_text(encoding="utf-8"))
        result = predict_runtime(load_bundle(args.model_file.expanduser()), request)
    except (OSError, ValueError) as exc:
        print(f"Runtime prediction failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
