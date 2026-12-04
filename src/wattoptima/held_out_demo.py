"""Read and validate the recorded leave-one-device-out results for the demo."""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .analysis import read_table
from .benchmarks import positive_int, valid_float
from .runtime import PREDICTION_FIELDS, PREDICTIONS_FILENAME, REPORT_FILENAME
from .runtime_demo import FILE_TYPES, Sample

TIMES = ("catboost_prediction_seconds", "baseline_prediction_seconds", "observed_runtime_seconds")


@dataclass(frozen=True)
class HeldOutExample:
    sample: Sample
    session_id: str
    level: int
    power_source: str
    power_mode: str
    repetitions: int
    catboost_seconds: float
    baseline_seconds: float
    observed_seconds: float
    baseline_fallback: bool

    @property
    def label(self) -> str:
        return f"{self.sample.label} · ZIP level {self.level}"


def load_comparisons(directory: Path) -> tuple[str, dict[str, list[HeldOutExample]]]:
    report = json.loads((directory / REPORT_FILENAME).read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("The evaluation report must be a JSON object.")
    if report.get("status") == "insufficient_devices":
        raise ValueError("Held-out comparison requires at least two eligible laptops.")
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
    for row in predictions:
        device = row["held_out_device_id"]
        if row["training_run_id"] != run_id or device not in devices:
            raise ValueError("The prediction rows and evaluation report refer to different runs or laptops.")
        if (
            not row["session_id"] or not row["input_id"] or row["input_type"] not in FILE_TYPES
            or row["compression_method"] != "ZIP_DEFLATED" or row["compression_level"] not in {"1", "6", "9"}
            or not positive_int(row["input_bytes"]) or not positive_int(row["repetition_count"])
            or row["baseline_fallback"] not in {"True", "False"}
            or not all(valid_float(row[field], positive=True) for field in TIMES)
        ):
            raise ValueError("A held-out prediction row has invalid workload details or runtimes.")
        level = int(row["compression_level"])
        sample = Sample(row["input_id"], row["input_type"], int(row["input_bytes"]), (level,))
        examples[device].append(HeldOutExample(
            sample, row["session_id"], level, row["power_source"], row["power_mode"],
            int(row["repetition_count"]), *(float(row[field]) for field in TIMES),
            row["baseline_fallback"] == "True",
        ))
    if set(examples) != devices or any(len(rows) != expected_rows[device] for device, rows in examples.items()):
        raise ValueError("The prediction row counts do not match the evaluation report.")
    return run_id, dict(sorted(examples.items()))
