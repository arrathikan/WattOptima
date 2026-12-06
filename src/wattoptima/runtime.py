"""Train and evaluate runtime predictors, then serve local predictions."""

import argparse
import csv
import json
import pickle
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, replace
from math import exp, isfinite, log
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from uuid import uuid4

import catboost
import pandas as pd
import sklearn
from catboost import CatBoostError, CatBoostRegressor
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
from .runtime_demo import supported_samples

MODEL_VERSION = "zip-runtime-v1"
CATBOOST_MODEL_VERSION = "zip-catboost-v1"
DEFAULT_OUTPUT_DIR = Path("data/models/runtime")
MODEL_FILENAME = "runtime_model.pkl"
RIDGE_FILENAME = "runtime_ridge.pkl"
CATBOOST_FILENAME = "runtime_catboost.pkl"
REPORT_FILENAME = "evaluation_report.json"
PREDICTIONS_FILENAME = "held_out_predictions.csv"
PREDICTORS = ("baseline", "ridge", "catboost")
OUTPUT_FILENAMES = (MODEL_FILENAME, RIDGE_FILENAME, CATBOOST_FILENAME, PREDICTIONS_FILENAME, REPORT_FILENAME)
CATBOOST_FEATURES = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
CATBOOST_MISSING_CATEGORY = "unknown"
FORM_MISSING_FIELDS = ("os", "power_source", "power_mode")
TRAIN_COMMAND = ".venv/bin/python -m wattoptima train-runtime"
PREDICTION_FIELDS = (
    "training_run_id", "held_out_device_id", "session_id", "benchmark_group", "benchmark_version",
    "sample_version", "seed", "input_id", "input_type", "input_bytes", "compression_method",
    "compression_level", "power_source", "power_mode", "repetition_count",
    "observed_runtime_seconds", "baseline_fallback",
    *(f"{predictor}_prediction_seconds" for predictor in PREDICTORS),
    *(f"{predictor}_absolute_error_seconds" for predictor in PREDICTORS),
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
    return seconds_from_log(model.predict(features), "Ridge")


def catboost_feature_schema(*, target: str = "log") -> dict:
    schema = feature_schema()
    if target == "raw":
        schema["target"]["transform"] = "identity"
    return {
        "features": [
            *[dict(field, type="numeric") for field in schema["numeric"]],
            *[{"name": name, "type": "categorical", "unit": None, "transform": "identity"}
              for name in CATEGORICAL_FEATURES],
        ],
        "missing_categorical_value": CATBOOST_MISSING_CATEGORY,
        "missing_numeric_value": "NaN",
        "target": schema["target"],
    }


def catboost_features(inputs: Iterable[tuple[Workload, dict]]) -> pd.DataFrame:
    numeric_end = len(NUMERIC_FEATURES)
    rows = []
    for workload, hardware in inputs:
        vector = feature_vector(workload, hardware)
        categories = [value if isinstance(value, str) else CATBOOST_MISSING_CATEGORY
                      for value in vector[numeric_end:]]
        rows.append([*vector[:numeric_end], *categories])
    return pd.DataFrame(rows, columns=CATBOOST_FEATURES).astype(
        {**dict.fromkeys(NUMERIC_FEATURES, "float64"), **dict.fromkeys(CATEGORICAL_FEATURES, "object")},
    )


def form_hardware(hardware: dict) -> dict:
    return {**hardware, **dict.fromkeys(FORM_MISSING_FIELDS)}


def form_examples(examples: list[RuntimeExample]) -> list[RuntimeExample]:
    return [replace(example, hardware=form_hardware(example.hardware)) for example in examples]


def fit_catboost(
    examples: list[RuntimeExample], *, depth: int = 4, iterations: int = 150, target: str = "log",
) -> CatBoostRegressor:
    model = CatBoostRegressor(
        iterations=iterations, depth=depth, learning_rate=0.05, random_seed=42, loss_function="RMSE",
        task_type="CPU", thread_count=1, allow_writing_files=False, allow_const_label=True, verbose=False,
        cat_features=list(CATEGORICAL_FEATURES),
    )
    runtimes = [example.runtime_seconds for example in examples]
    labels = [log(value) for value in runtimes] if target == "log" else runtimes
    model.fit(catboost_features((example.workload, example.hardware) for example in examples), labels)
    return model


def predict_catboost(
    model: CatBoostRegressor, inputs: Iterable[tuple[Workload, dict]], *, target: str = "log",
) -> list[float]:
    try:
        predictions = model.predict(catboost_features(inputs), thread_count=1)
    except CatBoostError as exc:
        raise ValueError(f"CatBoost inference failed. {exc}") from exc
    if target == "log":
        return seconds_from_log(predictions, "CatBoost")
    seconds = [float(value) for value in predictions]
    if any(not isfinite(value) for value in seconds):
        raise ValueError("CatBoost returned a nonfinite runtime in seconds.")
    return seconds


def seconds_from_log(predictions: Iterable[float], name: str) -> list[float]:
    try:
        seconds = [exp(float(value)) for value in predictions]
    except OverflowError as exc:
        raise ValueError(f"{name} returned a runtime outside the finite range in seconds.") from exc
    if any(not isfinite(value) or value <= 0 for value in seconds):
        raise ValueError(f"{name} returned a nonpositive or nonfinite runtime in seconds.")
    return seconds


def mae_seconds(predictions: list[dict]) -> dict:
    return {
        predictor: fmean(row[f"{predictor}_absolute_error_seconds"] for row in predictions)
        for predictor in PREDICTORS
    }


def mae_milliseconds(scores_seconds: dict[str, float]) -> dict[str, float]:
    return {predictor: seconds * 1000 for predictor, seconds in scores_seconds.items()}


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
        catboost_predictions = predict_catboost(
            fit_catboost(train), ((example.workload, example.hardware) for example in test),
        )
        predictions = []
        for example, ridge_prediction, catboost_prediction in zip(
            test, ridge_predictions, catboost_predictions, strict=True,
        ):
            key = example.workload.key
            runtimes = {
                "baseline": medians.get(key, overall_median),
                "ridge": ridge_prediction,
                "catboost": catboost_prediction,
            }
            predictions.append({
                "training_run_id": training_run_id, "held_out_device_id": example.device_id,
                "session_id": example.session_id, **asdict(example.workload),
                "power_source": example.hardware["power_source"] or "unknown",
                "power_mode": example.hardware["power_mode"] or "unknown",
                "repetition_count": example.repetition_count, "observed_runtime_seconds": example.runtime_seconds,
                "baseline_fallback": key not in medians,
                **{f"{name}_prediction_seconds": seconds for name, seconds in runtimes.items()},
                **{f"{name}_absolute_error_seconds": abs(seconds - example.runtime_seconds)
                   for name, seconds in runtimes.items()},
            })
        by_group = {}
        for group in WORKLOAD_GROUPS:
            selected = [row for row in predictions if row["benchmark_group"] == group]
            if selected:
                by_group[group] = {"examples": len(selected), "mae_seconds": mae_seconds(selected)}
        training_devices = sorted({example.device_id for example in train})
        device_mae = mae_seconds(predictions)
        per_device.append({
            "held_out_device_id": test[0].device_id, "training_device_ids": training_devices,
            "training_devices": len(training_devices), "training_configurations": len(medians),
            "held_out_configurations": len({example.workload.key for example in test}),
            "held_out_examples": len(test), "baseline_fallbacks": sum(row["baseline_fallback"] for row in predictions),
            "mae_seconds": device_mae, "mae_milliseconds": mae_milliseconds(device_mae),
            "by_workload_group": by_group,
        })
        held_out.extend(predictions)

    macro = {predictor: fmean(fold["mae_seconds"][predictor] for fold in per_device)
             for predictor in PREDICTORS}
    group_metrics = {}
    for group in WORKLOAD_GROUPS:
        folds = [fold["by_workload_group"][group] for fold in per_device if group in fold["by_workload_group"]]
        group_metrics[group] = {
            "devices": len(folds), "examples": sum(fold["examples"] for fold in folds),
            "macro_mae_seconds": {
                predictor: fmean(fold["mae_seconds"][predictor] for fold in folds) if folds else None
                for predictor in PREDICTORS
            },
        }
    return {
        "protocol": "leave_one_device_out", "evaluated_devices": len(per_device),
        "baseline_fallbacks": sum(fold["baseline_fallbacks"] for fold in per_device),
        "macro_mae_seconds": macro, "macro_mae_milliseconds": mae_milliseconds(macro),
        "by_workload_group": group_metrics, "per_device": per_device,
    }, held_out


def fit_bundle(
    examples: list[RuntimeExample], predictor: str, training_run_id: str, *,
    depth: int = 4, iterations: int = 150, target: str = "log", form_inputs_only: bool = False,
) -> dict:
    workloads = sorted({example.workload for example in examples})
    bundle = {
        "training_run_id": training_run_id, "predictor": predictor,
        "supported_workloads": [asdict(workload) for workload in workloads],
    }
    if predictor == "catboost":
        if form_inputs_only:
            examples = form_examples(examples)
        return dict(
            bundle, model_version=CATBOOST_MODEL_VERSION, catboost_version=catboost.__version__,
            feature_schema=catboost_feature_schema(target=target), catboost_target=target,
            form_inputs_only=form_inputs_only,
            model=fit_catboost(examples, depth=depth, iterations=iterations, target=target),
            training_categories={
                name: sorted({example.hardware[name] for example in examples if example.hardware[name] is not None})
                for name in CATEGORICAL_FEATURES if name != "input_type"
            },
        )
    return dict(
        bundle, model_version=MODEL_VERSION, scikit_learn_version=sklearn.__version__, feature_schema=feature_schema(),
        model=fit_baseline(examples)[0] if predictor == "baseline" else fit_ridge(examples),
    )


def write_training_outputs(
    output: Path, report: dict, predictions: list[dict], bundles: dict[str, dict | None],
    *, prediction_fields: tuple[str, ...] = PREDICTION_FIELDS,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wattoptima-runtime-", dir=output) as staging:
        temporary = Path(staging)
        with (temporary / REPORT_FILENAME).open("w", encoding="utf-8") as target:
            json.dump(report, target, ensure_ascii=False, indent=2, allow_nan=False)
            target.write("\n")
        with (temporary / PREDICTIONS_FILENAME).open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=prediction_fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(predictions)
        for filename, candidate in bundles.items():
            if candidate is not None:
                with (temporary / filename).open("wb") as target:
                    pickle.dump(candidate, target, protocol=pickle.HIGHEST_PROTOCOL)
        for filename in OUTPUT_FILENAMES:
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
    if source in {output / filename for filename in OUTPUT_FILENAMES}:
        raise ValueError("The benchmark runs input must be separate from the runtime outputs.")
    examples, dataset = build_examples(read_table(source, RUN_FIELDS, "Benchmark runs CSV"))
    training_run_id = uuid4().hex
    devices = dataset["eligible_devices"]
    report = {
        "training_run_id": training_run_id, "model_version": CATBOOST_MODEL_VERSION,
        "catboost_version": catboost.__version__, "live_predictor": None,
        "scikit_learn_version": sklearn.__version__, "runs_file": source.name,
        "scope": "Known ZIP_DEFLATED benchmarks on held-out devices",
        "dataset": dataset, "feature_schema": catboost_feature_schema(),
        "model_selection": {"predictor": None, "reason": "At least two eligible devices are required."},
        "evaluation": None, "model_available": False,
    }
    predictions = []
    bundle = ridge_bundle = catboost_bundle = None
    if devices < 2:
        report["status"] = "insufficient_devices"
    else:
        evaluation, predictions = evaluate(examples, training_run_id)
        metrics = evaluation["macro_mae_seconds"]
        predictor = min(PREDICTORS, key=metrics.__getitem__)
        catboost_bundle = fit_bundle(examples, "catboost", training_run_id)
        ridge_bundle = fit_bundle(examples, "ridge", training_run_id)
        bundle = {"catboost": catboost_bundle, "ridge": ridge_bundle}.get(predictor)
        if bundle is None:
            bundle = fit_bundle(examples, "baseline", training_run_id)
        report.update(
            status="evaluated",
            evidence_scope="exploratory_two_devices" if devices == 2 else "device_holdout",
            evaluation=evaluation,
            model_selection={
                "predictor": predictor,
                "reason": "Lowest macro-average held-out MAE. Ties favor median baseline, then Ridge, then CatBoost.",
            },
            model_available=True, live_predictor="catboost",
        )
        training = {
            "devices": devices, "examples": len(examples), "evidence_scope": report["evidence_scope"],
        }
        for candidate in (bundle, ridge_bundle, catboost_bundle):
            candidate["training"] = training
    write_training_outputs(output, report, predictions, {
        MODEL_FILENAME: bundle, RIDGE_FILENAME: ridge_bundle, CATBOOST_FILENAME: catboost_bundle,
    })
    return report


def load_bundle(path: Path) -> dict:
    try:
        with path.open("rb") as source:
            bundle = pickle.load(source)
    except FileNotFoundError as exc:
        raise ValueError(f"No runtime bundle at {path}. Train with at least two eligible devices first.") from exc
    except (pickle.UnpicklingError, EOFError, ImportError, AttributeError, CatBoostError) as exc:
        raise ValueError(f"Could not load the runtime bundle at {path}. Retrain in this environment.") from exc
    if not isinstance(bundle, dict) or bundle.get("model_version") not in (MODEL_VERSION, CATBOOST_MODEL_VERSION):
        raise ValueError("Unsupported runtime bundle version. Retrain in this environment.")
    if bundle["model_version"] == CATBOOST_MODEL_VERSION:
        if bundle.get("catboost_version") != catboost.__version__:
            raise ValueError("The runtime bundle uses a different CatBoost version. Retrain in this environment.")
    elif bundle.get("scikit_learn_version") != sklearn.__version__:
        raise ValueError("The runtime bundle uses a different scikit-learn version. Retrain in this environment.")
    report_path = path.with_name(REPORT_FILENAME)
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or not report.get("model_available") or (
            report.get("training_run_id") != bundle.get("training_run_id")
        ):
            raise ValueError("The runtime bundle and evaluation report refer to different training runs.")
    return bundle


def load_catboost_bundle(path: Path) -> dict:
    try:
        bundle = load_bundle(path)
        if bundle.get("predictor") != "catboost" or bundle["model_version"] != CATBOOST_MODEL_VERSION:
            raise ValueError(f"{path} must contain a versioned WattOptima CatBoost predictor.")
        run_id = bundle.get("training_run_id")
        target = bundle.get("catboost_target", "log")
        if (target not in ("raw", "log") or bundle.get("feature_schema") != catboost_feature_schema(target=target)
            or not isinstance(run_id, str) or not run_id):
            raise ValueError(f"{path} has an incompatible runtime feature schema or training run ID.")
        model = bundle.get("model")
        if (
            not isinstance(model, CatBoostRegressor) or not model.is_fitted()
            or tuple(model.feature_names_) != CATBOOST_FEATURES
            or model.get_cat_feature_indices() != list(range(len(NUMERIC_FEATURES), len(CATBOOST_FEATURES)))
        ):
            raise ValueError(f"{path} must contain a fitted CatBoost model with the required feature columns.")
        supported_samples(bundle)
        categories = bundle.get("training_categories")
        if not isinstance(categories, dict) or categories.keys() != set(CATEGORICAL_FEATURES) - {"input_type"} or any(
            not isinstance(values, list) or not all(isinstance(value, str) for value in values)
            for values in categories.values()
        ):
            raise ValueError(f"{path} has incompatible CatBoost category metadata.")
        training = bundle.get("training")
        if (
            not isinstance(training, dict) or type(training.get("devices")) is not int
            or type(training.get("examples")) is not int or not isinstance(training.get("evidence_scope"), str)
        ):
            raise ValueError(f"{path} has incompatible CatBoost training metadata.")
    except (OSError, ValueError, CatBoostError) as exc:
        raise ValueError(f"{exc} Train a CatBoost bundle with: {TRAIN_COMMAND}") from exc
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
    elif predictor == "catboost":
        if bundle.get("form_inputs_only"):
            hardware = form_hardware(hardware)
        seconds, = predict_catboost(
            bundle["model"], [(configuration, hardware)], target=bundle.get("catboost_target", "log"),
        )
        if seconds <= 0:
            raise ValueError("CatBoost returned a nonpositive runtime in seconds.")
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
    except (OSError, ValueError, CatBoostError) as exc:
        print(f"Runtime training failed: {exc}", file=sys.stderr)
        print("Unseen-laptop accuracy is unverified for this run.", file=sys.stderr)
        return 2
    print(f"Runtime report: {args.output_dir / REPORT_FILENAME}")
    if not report["model_available"]:
        devices = report["dataset"]["eligible_devices"]
        print(f"Found {devices} eligible device(s). At least two are required to evaluate and save a predictor.")
        print("Unseen-laptop accuracy is unverified for this dataset.")
        return 0
    evaluation = report["evaluation"]
    macro = evaluation["macro_mae_seconds"]
    print(f"Evaluated {evaluation['evaluated_devices']} held-out devices. "
          f"Macro MAE in seconds: baseline {macro['baseline']:.6g}, Ridge {macro['ridge']:.6g}, "
          f"CatBoost {macro['catboost']:.6g}.")
    print(f"{'Held-out MAE (ms)':30} {'CatBoost':>12} {'Baseline':>12} {'Ridge':>12}")
    rows = [(f"Laptop {index}", fold["mae_milliseconds"]) for index, fold in enumerate(evaluation["per_device"], 1)]
    rows.append(("Overall (equal laptop weight)", evaluation["macro_mae_milliseconds"]))
    for label, scores in rows:
        print(f"{label:30} {scores['catboost']:12.6g} {scores['baseline']:12.6g} {scores['ridge']:12.6g}")
    if report["evidence_scope"] == "exploratory_two_devices":
        print("The two-device evaluation is exploratory.")
    print(f"Lowest held-out MAE: {report['model_selection']['predictor']} ({args.output_dir / MODEL_FILENAME})")
    print(f"Saved live CatBoost predictor: {args.output_dir / CATBOOST_FILENAME}")
    print(f"Saved Ridge reference: {args.output_dir / RIDGE_FILENAME}")
    return 0


def predict_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m wattoptima predict-runtime",
                                     description="Predict runtime for a known ZIP benchmark.")
    parser.add_argument("--model-file", type=Path, default=DEFAULT_OUTPUT_DIR / CATBOOST_FILENAME,
                        help="local CatBoost bundle generated by train-runtime (default: %(default)s)")
    parser.add_argument("--input-file", type=Path, required=True, help="JSON with workload and laptop details")
    args = parser.parse_args(argv)
    try:
        request = json.loads(args.input_file.expanduser().read_text(encoding="utf-8"))
        result = predict_runtime(load_catboost_bundle(args.model_file.expanduser()), request)
    except (OSError, ValueError) as exc:
        print(f"Runtime prediction failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
