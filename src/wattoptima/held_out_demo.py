"""Read and validate the recorded leave-one-device-out results for the demo."""

import json
from collections import defaultdict
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from statistics import fmean

from .analysis import read_table
from .benchmarks import positive_int, valid_float
from .runtime import CATBOOST_MODEL_VERSION, PREDICTORS, PREDICTION_FIELDS, PREDICTIONS_FILENAME, REPORT_FILENAME
from .runtime_demo import FILE_TYPES, Sample

PREDICTION_COLUMNS = {method: f"{method}_prediction_seconds" for method in PREDICTORS}
ERROR_COLUMNS = {method: f"{method}_absolute_error_seconds" for method in PREDICTORS}


@dataclass(frozen=True)
class HeldOutExample:
    sample: Sample
    session_id: str
    level: int
    power_source: str
    power_mode: str
    repetitions: int
    prediction_seconds: dict[str, float]
    observed_seconds: float
    absolute_error_seconds: dict[str, float]
    baseline_fallback: bool

    @property
    def label(self) -> str:
        return f"{self.sample.label} · ZIP level {self.level}"


@dataclass(frozen=True)
class HeldOutEvaluation:
    run_id: str
    examples: dict[str, list[HeldOutExample]]
    laptop_mae_seconds: dict[str, dict[str, float]]
    macro_mae_seconds: dict[str, float]

    @property
    def lowest_error_methods(self) -> tuple[str, ...]:
        lowest = min(self.macro_mae_seconds.values())
        return tuple(method for method, mae in self.macro_mae_seconds.items() if isclose(mae, lowest, rel_tol=1e-12))


def load_comparisons(directory: Path) -> HeldOutEvaluation:
    report = json.loads((directory / REPORT_FILENAME).read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("The evaluation report must be a JSON object.")
    if report.get("status") == "insufficient_devices":
        dataset = report.get("dataset")
        if isinstance(dataset, dict) and dataset.get("eligible_devices") == 1:
            raise ValueError("Unseen-laptop accuracy is unavailable with only one eligible laptop. "
                             "Evaluation needs a different laptop to learn from while that laptop is held out.")
        raise ValueError("Unseen-laptop accuracy requires benchmarks from at least two eligible laptops.")
    if report.get("model_version") != CATBOOST_MODEL_VERSION:
        raise ValueError("The evaluation report uses an incompatible runtime model version.")
    evaluation = report.get("evaluation")
    run_id = report.get("training_run_id")
    if not isinstance(run_id, str) or not run_id or not isinstance(evaluation, dict) or (
        evaluation.get("protocol") != "leave_one_device_out"
    ):
        raise ValueError("The evaluation report does not describe a completed leave-one-device-out run.")
    folds = evaluation.get("per_device")
    if not isinstance(folds, list) or not all(
        isinstance(fold, dict) and isinstance(fold.get("held_out_device_id"), str)
        and fold["held_out_device_id"] for fold in folds
    ):
        raise ValueError("The evaluation report has invalid held-out device records.")
    devices = {fold["held_out_device_id"] for fold in folds}
    if len(devices) < 2 or len(devices) != len(folds):
        raise ValueError("The evaluation report must have one fold per laptop and at least two laptops.")
    if evaluation.get("evaluated_devices") != len(devices):
        raise ValueError("The laptop count does not match the number of evaluation folds.")
    expected_rows = {}
    for fold in folds:
        device = fold["held_out_device_id"]
        training = fold.get("training_device_ids")
        if not isinstance(training, list) or not all(isinstance(item, str) for item in training) or (
            set(training) != devices - {device} or len(training) != len(devices) - 1
        ):
            raise ValueError("A fold does not identify exactly the other laptops as its training set.")
        expected_rows[device] = fold.get("held_out_examples")

    predictions = read_table(directory / PREDICTIONS_FILENAME, PREDICTION_FIELDS, "Held-out predictions CSV")
    examples = defaultdict(list)
    example_keys = set()
    for row in predictions:
        device = row["held_out_device_id"]
        if row["training_run_id"] != run_id or device not in devices:
            raise ValueError("The prediction rows and evaluation report refer to different runs or laptops.")
        if (
            not row["session_id"] or not row["input_id"] or row["input_type"] not in FILE_TYPES
            or row["compression_method"] != "ZIP_DEFLATED" or row["compression_level"] not in {"1", "6", "9"}
            or not positive_int(row["input_bytes"]) or not positive_int(row["repetition_count"])
            or row["baseline_fallback"] not in {"True", "False"}
            or not valid_float(row["observed_runtime_seconds"], positive=True)
            or not all(valid_float(row[field], positive=True) for field in PREDICTION_COLUMNS.values())
            or not all(valid_float(row[field]) for field in ERROR_COLUMNS.values())
        ):
            raise ValueError("A held-out prediction row has invalid workload details or runtimes.")
        key = (device, row["session_id"], row["input_id"], row["compression_level"], row["power_source"], row["power_mode"])
        if key in example_keys:
            raise ValueError("The held-out predictions contain a duplicate laptop, session, workload, and power setting.")
        example_keys.add(key)
        observed = float(row["observed_runtime_seconds"])
        predicted = {method: float(row[field]) for method, field in PREDICTION_COLUMNS.items()}
        errors = {method: float(row[field]) for method, field in ERROR_COLUMNS.items()}
        if any(not isclose(errors[method], abs(seconds - observed), rel_tol=1e-12, abs_tol=1e-15)
               for method, seconds in predicted.items()):
            raise ValueError("A held-out absolute error does not match the recorded prediction and measurement.")
        level = int(row["compression_level"])
        sample = Sample(row["input_id"], row["input_type"], int(row["input_bytes"]), (level,))
        examples[device].append(HeldOutExample(
            sample, row["session_id"], level, row["power_source"], row["power_mode"],
            int(row["repetition_count"]), predicted, observed, errors, row["baseline_fallback"] == "True",
        ))
    if set(examples) != devices or any(len(rows) != expected_rows[device] for device, rows in examples.items()):
        raise ValueError("The prediction row counts do not match the evaluation report.")
    by_device = dict(sorted(examples.items()))
    laptop_mae = {
        device: {method: fmean(row.absolute_error_seconds[method] for row in rows) for method in PREDICTORS}
        for device, rows in by_device.items()
    }
    macro_mae = {method: fmean(scores[method] for scores in laptop_mae.values()) for method in PREDICTORS}
    return HeldOutEvaluation(run_id, by_device, laptop_mae, macro_mae)
