"""Select a synthetic laptop count with nested validation on measured laptops."""

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from uuid import uuid4

from catboost import CatBoostError

from .analysis import RUN_FIELDS, read_table
from .benchmarks import LOCAL_BENCHMARK_DIR
from .catboost_report import DEVICE, MEASURED, PREDICTED, within_twenty_percent
from .mock_data import SimulatedJob, save_sessions, simulate_sessions
from .runtime import (
    CATBOOST_FILENAME, PREDICTIONS_FILENAME, REPORT_FILENAME,
    fit_baseline, fit_bundle, form_examples, write_training_outputs,
)
from .runtime_accuracy import CANDIDATES, DEFAULT_RUNS, METRIC_FIELDS, ORIGINAL, Settings, metrics, predict_for_settings
from .runtime_data import RuntimeExample, build_examples
from .runtime_tuning import write_csv

SYNTHETIC_SIZES = (0, 2, 4, 8, 16, 32)
DEFAULT_SEED = 20260413
TARGET_PERCENT = 80
DEFAULT_OUTPUT = Path("data/models/runtime-adaptive")
AUGMENTATION_REPORT = "augmentation_report.json"
METHODS = ("baseline", "original", "real_only", "selected")
JOB_FIELDS = (
    "example_index", DEVICE, "session_id", "input_id", "input_bytes", "compression_level", MEASURED,
    *(method + "_prediction_seconds" for method in METHODS),
)


@dataclass(frozen=True, order=True)
class Candidate:
    synthetic_laptops: int
    settings: Settings


ORIGINAL_CANDIDATE = Candidate(0, ORIGINAL)


def synthetic_sizes(cap: int) -> tuple[int, ...]:
    if not 0 <= cap <= SYNTHETIC_SIZES[-1]:
        raise ValueError("The synthetic laptop cap must be between 0 and 32.")
    return tuple(count for count in SYNTHETIC_SIZES if count <= cap)


def training_examples(train: list[RuntimeExample], sessions: list[list[SimulatedJob]]) -> list[RuntimeExample]:
    return form_examples([*train, *(job.example for session in sessions for job in session)])


def score(test: list[RuntimeExample], predictions: list[float]) -> tuple[int, float]:
    correct = 0
    errors = []
    for example, prediction in zip(test, predictions, strict=True):
        actual, estimate = Decimal(str(example.runtime_seconds)), Decimal(str(prediction))
        correct += within_twenty_percent(actual, estimate)
        errors.append(float(abs(actual - estimate)))
    return correct, fmean(errors) * 1000


def validation_predictions(examples: list[RuntimeExample], grouped: dict, seed: int):
    @lru_cache(maxsize=None)
    def predict(excluded: tuple[str, ...], count: int) -> dict:
        # Swapping the outer and inner roles leaves this training split unchanged.
        # Cache predictions only. Each search scores only its own validation laptop.
        train = [example for example in examples if example.device_id not in excluded]
        train = training_examples(train, simulate_sessions(train, count, seed))
        validation = form_examples([example for laptop in excluded for example in grouped[laptop]])
        result = {laptop: {} for laptop in excluded}
        for settings in CANDIDATES:
            predictions = predict_for_settings(train, validation, settings)
            offset = 0
            for laptop in excluded:
                end = offset + len(grouped[laptop])
                result[laptop][settings] = predictions[offset:end]
                offset = end
        return result

    return predict


def search_counts(counts: tuple[int, ...], validation_jobs: int, scores_at_count):
    rows = []
    best = None
    best_real_only = None
    misses = 0
    reason = "cap_reached"
    for count in counts:
        scores = [(Candidate(count, settings), correct, mae) for settings, correct, mae in scores_at_count(count)]
        count_best = min(scores, key=lambda row: (-row[1], row[2], row[0].settings))
        if count == 0:
            best_real_only = count_best[0]
        if best is None or count_best[1] > best[1]:
            best = count_best
            misses = 0
        else:
            # Equal percentages favor the lower count regardless of MAE.
            misses += 1
        rows.extend(scores)
        if best[1] * 100 >= TARGET_PERCENT * validation_jobs:
            reason = "target_reached"
            break
        if misses == 2:
            reason = "two_increases_without_improvement"
            break
    return best[0], best_real_only, rows, reason


def select_candidate(grouped: dict, predict, counts: tuple[int, ...], outer: str | None = None):
    laptops = [laptop for laptop in grouped if laptop != outer]
    num_jobs = sum(len(grouped[laptop]) for laptop in laptops)

    def scores_at_count(count: int):
        scores = defaultdict(list)
        for laptop in laptops:
            excluded = (laptop,) if outer is None else tuple(sorted((outer, laptop)))
            for settings, predictions in predict(excluded, count)[laptop].items():
                scores[settings].append(score(grouped[laptop], predictions))
        for settings in CANDIDATES:
            yield settings, sum(hits for hits, _ in scores[settings]), fmean(mae for _, mae in scores[settings])

    selected, real_only, scores, reason = search_counts(counts, num_jobs, scores_at_count)
    rows = [{
        DEVICE: outer or "", "synthetic_laptops": candidate.synthetic_laptops, **asdict(candidate.settings),
        "validation_real_jobs": num_jobs, "within_tolerance": hits, "within_tolerance_pct": 100 * hits / num_jobs,
        "mae_ms": mae, "selected": candidate == selected,
    } for candidate, hits, mae in scores]
    return selected, real_only, rows, reason


def group_laptops(examples: list[RuntimeExample]) -> dict[str, list[RuntimeExample]]:
    grouped = defaultdict(list)
    for example in examples:
        grouped[example.device_id].append(example)
    return dict(sorted(grouped.items()))


def evaluate(examples: list[RuntimeExample], seed: int, counts: tuple[int, ...]):
    grouped = group_laptops(examples)
    if len(grouped) < 3:
        raise ValueError("Nested augmentation evaluation requires at least three eligible real laptops.")
    indices = {id(example): index for index, example in enumerate(examples, 1)}
    predict = validation_predictions(examples, grouped, seed)
    jobs, fold_choices, validation_scores = [], [], []
    for held_out, held_out_examples in grouped.items():
        selected, real_only, scores, reason = select_candidate(grouped, predict, counts, held_out)
        validation_scores.extend(scores)
        train = [e for e in examples if e.device_id != held_out]
        test = form_examples(held_out_examples)
        medians, overall_median = fit_baseline(train)
        candidates = {"original": ORIGINAL_CANDIDATE, "real_only": real_only, "selected": selected}
        predictions = {
            candidate: predict_for_settings(
                training_examples(train, simulate_sessions(train, candidate.synthetic_laptops, seed)),
                test, candidate.settings,
            )
            for candidate in set(candidates.values())
        }
        by_method = {method: predictions[candidate] for method, candidate in candidates.items()}
        by_method["baseline"] = [medians.get(e.workload.key, overall_median) for e in test]
        for method in METHODS:
            hits, mae = score(test, by_method[method])
            candidate = candidates.get(method)
            fold_choices.append({
                DEVICE: held_out, "training_laptops": " ".join(laptop for laptop in grouped if laptop != held_out),
                "method": method, "synthetic_laptops": candidate.synthetic_laptops if candidate else 0,
                **(asdict(candidate.settings) if candidate else dict.fromkeys(("depth", "iterations", "target"), "")),
                "real_jobs": len(test), "within_tolerance": hits, "within_tolerance_pct": 100 * hits / len(test),
                "mae_ms": mae, "searched_counts": " ".join(str(count) for count in sorted(
                    {row["synthetic_laptops"] for row in scores})),
                "search_stop_reason": reason,
            })
        for offset, example in enumerate(held_out_examples):
            jobs.append({
                "example_index": indices[id(example)], DEVICE: held_out, "session_id": example.session_id,
                "input_id": example.workload.input_id, "input_bytes": example.workload.input_bytes,
                "compression_level": example.workload.compression_level, MEASURED: example.runtime_seconds,
                **{method + "_prediction_seconds": values[offset] for method, values in by_method.items()},
            })
    if sorted(job["example_index"] for job in jobs) != list(range(1, len(examples) + 1)):
        raise RuntimeError("Expected one prediction per eligible real job.")
    return jobs, fold_choices, validation_scores


def run_experiment(source: Path, output: Path, seed: int, cap: int, synthetic_output: Path) -> dict:
    counts = synthetic_sizes(cap)
    names = (
        "summary.csv", "real_predictions.csv", "fold_choices.csv", "validation_scores.csv",
        "deployment_scores.csv", AUGMENTATION_REPORT, CATBOOST_FILENAME, PREDICTIONS_FILENAME, REPORT_FILENAME,
    )
    if source in {output / name for name in names}:
        raise ValueError("Use a measured input CSV outside the experiment output paths.")
    if not synthetic_output.is_dir():
        raise NotADirectoryError(f"The synthetic CSV folder does not exist: {synthetic_output}")
    examples, dataset = build_examples(read_table(source, RUN_FIELDS, "Measured benchmark runs CSV"))
    jobs, fold_choices, validation_scores = evaluate(examples, seed, counts)
    overall = [metrics(jobs, method, prediction_column=method + "_prediction_seconds") for method in METHODS]

    grouped = group_laptops(examples)
    final, _, deployment_scores, reason = select_candidate(grouped, validation_predictions(examples, grouped, seed), counts)
    sessions = simulate_sessions(examples, final.synthetic_laptops or 1, seed)
    train = training_examples(examples, sessions if final.synthetic_laptops else [])
    run_id = uuid4().hex
    bundle = fit_bundle(train, "catboost", run_id, **asdict(final.settings), form_inputs_only=True)
    bundle["training"] = {
        "devices": len(grouped), "examples": len(train), "evidence_scope": "nested_device_holdout",
    }
    report = {
        "training_run_id": run_id, "model_available": True, "evidence_scope": "nested_device_holdout",
        "dataset": dataset, "training": bundle["training"],
        "real_laptops": len(grouped), "real_jobs": len(jobs),
        "synthetic_ladder": counts, "max_synthetic_laptops": cap, "simulation_seed": seed,
        "target_pct": TARGET_PERCENT, "results": overall, "final_settings": asdict(final.settings),
        "final_synthetic_laptops": final.synthetic_laptops, "final_search_stop_reason": reason,
        "exported_synthetic_sessions": len(sessions),
        "synthetic_files": [f"synthetic_{session[0].example.session_id}.csv" for session in sessions],
    }
    predictions = [
        {**job, "training_run_id": run_id, PREDICTED: job["selected_prediction_seconds"]}
        for job in jobs
    ]
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".runtime-adaptive-", dir=output) as staging:
        temporary = Path(staging)
        write_csv(temporary / "summary.csv", METRIC_FIELDS, overall)
        write_csv(temporary / "real_predictions.csv", JOB_FIELDS, jobs)
        write_csv(temporary / "fold_choices.csv", tuple(fold_choices[0]), fold_choices)
        write_csv(temporary / "validation_scores.csv", tuple(validation_scores[0]), validation_scores)
        write_csv(temporary / "deployment_scores.csv", tuple(deployment_scores[0]), deployment_scores)
        (temporary / AUGMENTATION_REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        write_training_outputs(
            temporary, report, predictions, {CATBOOST_FILENAME: bundle},
            prediction_fields=(*JOB_FIELDS, "training_run_id", PREDICTED),
        )
        for name in names:
            if (output / name).is_dir():
                raise IsADirectoryError(f"Experiment output path is a directory: {output / name}")
        save_sessions(sessions, synthetic_output)
        for name in names:
            (temporary / name).replace(output / name)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-file", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--synthetic-output-dir", type=Path, default=LOCAL_BENCHMARK_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-synthetic-laptops", type=int, default=SYNTHETIC_SIZES[-1])
    args = parser.parse_args(argv)
    try:
        report = run_experiment(
            args.runs_file.expanduser().resolve(), args.output_dir.expanduser().resolve(),
            args.seed, args.max_synthetic_laptops, args.synthetic_output_dir.expanduser().resolve(),
        )
    except (OSError, ValueError, RuntimeError, CatBoostError) as exc:
        print(f"Synthetic augmentation experiment failed. {exc}", file=sys.stderr)
        return 2
    for row in report["results"]:
        print(f"{row['method']:10} {row['within_tolerance']}/{row['jobs']} within ±20% "
              f"({row['within_tolerance_pct']:.2f}%), MAE {row['mae_ms']:.3f} ms")
    print(f"Deployment uses {report['final_settings']} and {report['final_synthetic_laptops']} synthetic laptops.")
    print(f"Exported {report['exported_synthetic_sessions']} synthetic CSV(s) to {args.synthetic_output_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
