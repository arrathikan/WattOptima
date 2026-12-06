"""Test synthetic augmentation with nested holdouts of measured laptops only."""

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from uuid import uuid4

from catboost import CatBoostError

from .analysis import RUN_FIELDS, read_table
from .catboost_report import DEVICE, MEASURED, PREDICTED, within_twenty_percent
from .mock_data import PROFILE_SEED, simulate_sessions
from .runtime import (
    CATBOOST_FILENAME, PREDICTIONS_FILENAME, REPORT_FILENAME, fit_bundle, form_examples, write_training_outputs,
)
from .runtime_accuracy import CANDIDATES, DEFAULT_RUNS, METRIC_FIELDS, ORIGINAL, Settings, metrics, predict_for_settings
from .runtime_data import RuntimeExample, build_examples
from .runtime_tuning import write_csv

SYNTHETIC_SIZES = (0, 5, 15)
DEFAULT_OUTPUT = Path("data/models/runtime-augmentation")
AUGMENTATION_REPORT = "augmentation_report.json"
METHODS = ("original", "real_only", "real_plus_synthetic", "allow_zero")
PREDICTION_FIELDS = (
    "example_index", DEVICE, "session_id", "input_id", "input_bytes", "compression_level", MEASURED,
    *(method + "_prediction_seconds" for method in METHODS),
)


@dataclass(frozen=True, order=True)
class Candidate:
    synthetic_laptops: int
    settings: Settings


OPTIONS = tuple(Candidate(size, settings) for size in SYNTHETIC_SIZES for settings in CANDIDATES)
ORIGINAL_CANDIDATE = Candidate(0, ORIGINAL)


def augmented_train(train: list[RuntimeExample], count: int, seed: int) -> list[RuntimeExample]:
    simulated = simulate_sessions(train, count, seed)
    return form_examples([*train, *(job.example for session in simulated for job in session)])


def score(test: list[RuntimeExample], predictions: list[float]) -> tuple[int, float]:
    correct = 0
    errors = []
    for example, prediction in zip(test, predictions, strict=True):
        actual, estimate = Decimal(str(example.runtime_seconds)), Decimal(str(prediction))
        correct += within_twenty_percent(actual, estimate)
        errors.append(float(abs(actual - estimate)))
    return correct, fmean(errors) * 1000


def candidate_scores(
    train: list[RuntimeExample], validation: list[list[RuntimeExample]], seed: int,
) -> dict[str, dict[Candidate, tuple[int, float]]]:
    """Fit once per candidate and score each real validation laptop independently."""
    training_laptops = {e.device_id for e in train}
    validation_laptops = {rows[0].device_id for rows in validation}
    if not training_laptops.isdisjoint(validation_laptops):
        raise RuntimeError("A validation laptop entered model or simulation training.")
    by_laptop = {rows[0].device_id: {} for rows in validation}
    combined_validation = form_examples([example for rows in validation for example in rows])
    training = {count: augmented_train(train, count, seed) for count in SYNTHETIC_SIZES}
    for candidate in OPTIONS:
        results = iter(predict_for_settings(training[candidate.synthetic_laptops], combined_validation, candidate.settings))
        for rows in validation:
            predictions = [next(results) for _ in rows]
            by_laptop[rows[0].device_id][candidate] = score(rows, predictions)
    return by_laptop


def ranked_scores(fold_scores: list[dict[Candidate, tuple[int, float]]]) -> list[tuple[Candidate, int, float]]:
    scores = [
        (candidate, sum(fold[candidate][0] for fold in fold_scores),
         fmean(fold[candidate][1] for fold in fold_scores))
        for candidate in OPTIONS
    ]
    return sorted(scores, key=lambda row: (-row[1], row[2], row[0]))


def select_strategies(ranked: list[tuple[Candidate, int, float]]) -> dict[str, Candidate]:
    return {
        "original": ORIGINAL_CANDIDATE,
        "real_only": next(candidate for candidate, _, _ in ranked if candidate.synthetic_laptops == 0),
        "real_plus_synthetic": next(candidate for candidate, _, _ in ranked if candidate.synthetic_laptops > 0),
        "allow_zero": ranked[0][0],
    }


def evaluate(
    examples: list[RuntimeExample], seed: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    grouped = defaultdict(list)
    for index, example in enumerate(examples, 1):
        grouped[example.device_id].append((index, example))
    laptops = sorted(grouped)
    laptop_examples = {laptop: [e for _, e in grouped[laptop]] for laptop in laptops}
    if len(laptops) < 3:
        raise ValueError("Nested augmentation evaluation requires at least three eligible real laptops.")

    # Each pair leaves out the same training devices in two outer/inner orientations.
    # The score for the outer test laptop is never used to select settings for that laptop.
    inner = {}
    for first, second in combinations(laptops, 2):
        train = [e for e in examples if e.device_id not in (first, second)]
        inner[first, second] = candidate_scores(train, [laptop_examples[first], laptop_examples[second]], seed)

    jobs, fold_choices, validation_scores = [], [], []
    for held_out in laptops:
        validation_laptops = [laptop for laptop in laptops if laptop != held_out]
        ranked = ranked_scores([
            inner[tuple(sorted((held_out, validation)))][validation]
            for validation in validation_laptops
        ])
        selected = select_strategies(ranked)
        validation_scores.extend({
            DEVICE: held_out, "synthetic_laptops": candidate.synthetic_laptops, **asdict(candidate.settings),
            "validation_real_jobs": len(examples) - len(laptop_examples[held_out]),
            "within_tolerance": correct, "mae_ms": mae,
        } for candidate, correct, mae in ranked)

        train = [e for e in examples if e.device_id != held_out]
        test = form_examples(laptop_examples[held_out])
        predictions = {
            candidate: predict_for_settings(augmented_train(train, candidate.synthetic_laptops, seed),
                                            test, candidate.settings)
            for candidate in set(selected.values())
        }
        for method, candidate in selected.items():
            hits, mae_ms = score(test, predictions[candidate])
            fold_choices.append({
                DEVICE: held_out, "training_laptops": " ".join(validation_laptops), "method": method,
                "synthetic_laptops": candidate.synthetic_laptops, **asdict(candidate.settings),
                "real_jobs": len(test), "within_tolerance": hits, "mae_ms": mae_ms,
            })
        for offset, (index, example) in enumerate(grouped[held_out]):
            jobs.append({
                "example_index": index, DEVICE: held_out, "session_id": example.session_id,
                "input_id": example.workload.input_id, "input_bytes": example.workload.input_bytes,
                "compression_level": example.workload.compression_level, MEASURED: example.runtime_seconds,
                **{method + "_prediction_seconds": predictions[candidate][offset]
                   for method, candidate in selected.items()},
            })
    if sorted(job["example_index"] for job in jobs) != list(range(1, len(examples) + 1)):
        raise RuntimeError("Expected one prediction per eligible real job.")
    return jobs, fold_choices, validation_scores


def run_experiment(source: Path, output: Path, seed: int) -> dict:
    examples, dataset = build_examples(read_table(source, RUN_FIELDS, "Measured benchmark runs CSV"))
    names = ("summary.csv", "real_predictions.csv", "fold_choices.csv", "validation_scores.csv", AUGMENTATION_REPORT)
    if source in {output / name for name in (*names, REPORT_FILENAME, PREDICTIONS_FILENAME, CATBOOST_FILENAME)}:
        raise ValueError("Use a measured input CSV outside the experiment output paths.")
    jobs, fold_choices, validation_scores = evaluate(examples, seed)
    overall = [metrics(jobs, method, prediction_column=method + "_prediction_seconds") for method in METHODS]
    hits = {row["method"]: row["within_tolerance"] for row in overall}
    better_real = max(hits["original"], hits["real_only"])
    adopt = hits["allow_zero"] > better_real and hits["real_plus_synthetic"] > better_real
    report = {
        "real_laptops": dataset["eligible_devices"], "real_jobs": len(jobs),
        "synthetic_sizes": SYNTHETIC_SIZES, "simulation_seed": seed, "target_pct": 80,
        "results": overall, "adopted_synthetic_data": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".runtime-augmentation-", dir=output) as staging:
        temporary = Path(staging)
        write_csv(temporary / names[0], METRIC_FIELDS, overall)
        write_csv(temporary / names[1], PREDICTION_FIELDS, jobs)
        write_csv(temporary / names[2], tuple(fold_choices[0]), fold_choices)
        write_csv(temporary / names[3], tuple(validation_scores[0]), validation_scores)
        if adopt:
            devices = sorted({e.device_id for e in examples})
            scores = [
                candidate_scores([e for e in examples if e.device_id != device],
                                 [[e for e in examples if e.device_id == device]], seed)[device]
                for device in devices
            ]
            candidate = ranked_scores(scores)[0][0]
            if candidate.synthetic_laptops:
                run_id = uuid4().hex
                bundle = fit_bundle(augmented_train(examples, candidate.synthetic_laptops, seed),
                                    "catboost", run_id, **asdict(candidate.settings), form_inputs_only=True)
                bundle["training"] = {
                    "devices": len(devices), "examples": len(examples), "evidence_scope": "nested_device_holdout",
                }
                report.update(
                    adopted_synthetic_data=True, training_run_id=run_id, model_available=True,
                    final_synthetic_laptops=candidate.synthetic_laptops, final_settings=asdict(candidate.settings),
                )
                predictions = [
                    {**job, "training_run_id": run_id, PREDICTED: job["allow_zero_prediction_seconds"]}
                    for job in jobs
                ]
                write_training_outputs(
                    temporary, report, predictions, {CATBOOST_FILENAME: bundle},
                    prediction_fields=(*PREDICTION_FIELDS, "training_run_id", PREDICTED),
                )
                names += (CATBOOST_FILENAME, PREDICTIONS_FILENAME, REPORT_FILENAME)
        (temporary / AUGMENTATION_REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for name in names:
            if (output / name).is_dir():
                raise IsADirectoryError(f"Experiment output path is a directory: {output / name}")
        for name in names:
            (temporary / name).replace(output / name)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-file", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=PROFILE_SEED)
    args = parser.parse_args(argv)
    try:
        report = run_experiment(args.runs_file.expanduser().resolve(), args.output_dir.expanduser().resolve(), args.seed)
    except (OSError, ValueError, RuntimeError, CatBoostError) as exc:
        print(f"Synthetic augmentation experiment failed. {exc}", file=sys.stderr)
        return 2
    for row in report["results"]:
        print(f"{row['method']:21} {row['within_tolerance']}/{row['jobs']} within ±20% "
              f"({row['within_tolerance_pct']:.2f}%), MAE {row['mae_ms']:.3f} ms")
    print("Saved a model with synthetic augmentation." if report["adopted_synthetic_data"] else "Keeping real-only model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
