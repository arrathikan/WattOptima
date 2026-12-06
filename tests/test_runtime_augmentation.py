import csv
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from uuid import UUID

import pytest

from wattoptima import mock_data
from wattoptima import runtime_augmentation as augmentation
from wattoptima.analysis import RUN_FIELDS, read_table
from wattoptima.benchmarks import import_benchmarks, read_rows, validate_row
from wattoptima.runtime import CATBOOST_FILENAME, load_catboost_bundle
from wattoptima.runtime_data import build_examples

ROOT = Path(__file__).resolve().parents[1]


def test_generator_honors_count_seed_and_collector_format(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runs = ROOT / "datasets/wattoptima_runtime_v1.csv"
    options = ["--output-dir", str(tmp_path), "--runs-file", str(runs), "--num-laptops", "3", "--seed", "12"]
    assert mock_data.main(options) == 0
    original = {path.name: path.read_bytes() for path in tmp_path.glob("synthetic_*.csv")}
    assert len(original) == 3
    assert mock_data.main(options) == 0
    assert {path.name: path.read_bytes() for path in tmp_path.glob("synthetic_*.csv")} == original
    generated_ids = set()
    for name in original:
        path = tmp_path / name
        issues = []
        rows, count = read_rows(path, issues)
        assert count == len(rows) == 36
        assert all(validate_row(row, issues) for row in rows) and not issues
        assert path.name == f"synthetic_{rows[0].values['session_id']}.csv"
        assert UUID(rows[0].values["session_id"]).version == 4
        generated_ids.add(rows[0].values["device_id"])
    assert len(generated_ids) == 3
    assert generated_ids.isdisjoint(row["device_id"] for row in read_table(runs, RUN_FIELDS, "Measured"))

    assert mock_data.main([*options, "--seed", "13"]) == 0
    assert len(list(tmp_path.glob("synthetic_*.csv"))) == 6
    assert all((tmp_path / name).read_bytes() == content for name, content in original.items())


def test_synthetic_exports_alongside_measured_csv_leave_evaluation_jobs_unchanged(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    measured = raw / "collector.csv"
    copyfile(ROOT / "datasets/wattoptima_runtime_v1.csv", measured)
    before_dir = tmp_path / "before"
    before = import_benchmarks(raw, before_dir)
    assert mock_data.main(["--runs-file", str(measured), "--output-dir", str(raw), "--num-laptops", "2"]) == 0
    synthetic = sorted(raw.glob("synthetic_*.csv"))
    assert len(synthetic) == 2
    copyfile(synthetic[0], raw / "renamed.csv")
    after_dir = tmp_path / "after"
    after = import_benchmarks(raw, after_dir)
    assert after["totals"]["unique_runs"] == before["totals"]["unique_runs"]
    assert after["totals"]["skipped_simulated_files"] == 2
    assert after["totals"]["skipped_simulated_rows"] == 36
    before_csv, after_csv = before_dir / "benchmark_runs.csv", after_dir / "benchmark_runs.csv"
    assert before_csv.read_bytes() == after_csv.read_bytes()
    with before_csv.open(newline="") as source:
        real_rows = list(csv.DictReader(source))
    with synthetic[0].open(newline="") as source:
        simulated_rows = list(csv.DictReader(source))
    examples, report = build_examples(real_rows)
    mixed_examples, mixed_report = build_examples(real_rows + simulated_rows)
    assert mixed_examples == examples
    assert mixed_report["eligible_examples"] == report["eligible_examples"]
    assert mixed_report["discarded_rows"]["simulated_run"] == 36


def test_augmentation_validates_on_real_laptops_outside_training_and_generation(monkeypatch):
    templates = build_examples(read_table(ROOT / "tests/fixtures/sample_v3.csv", RUN_FIELDS, "Fixture"))[0]
    devices = {"one", "two", "three", "four"}
    examples = [
        replace(job, device_id=device, session_id=f"{device}-session", runtime_seconds=1.0)
        for device in sorted(devices) for job in templates
    ]
    actual_simulator = augmentation.simulate_sessions
    donor_splits = set()
    model_splits = set()

    def simulate(train, count, seed):
        donors = {job.device_id for job in train}
        assert donors < devices
        donor_splits.add(frozenset(donors))
        return actual_simulator(train, count, seed)

    def predict(train, validation, settings):
        donors = {job.device_id for job in train} & devices
        validation_laptops = {job.device_id for job in validation}
        assert validation_laptops <= devices
        assert donors == devices - validation_laptops
        model_splits.add((frozenset(donors), len({e.device_id for e in train} - devices), settings))
        return [2.0] * len(validation)

    monkeypatch.setattr(augmentation, "simulate_sessions", simulate)
    monkeypatch.setattr(augmentation, "predict_for_settings", predict)
    jobs, folds, validation = augmentation.evaluate(examples, seed=42, counts=augmentation.synthetic_sizes(32))
    assert len(donor_splits) == 10
    assert {count for donors, count, _ in model_splits if len(donors) == 2} == {0, 2, 4}
    assert len(validation) == 4 * 24
    assert len(jobs) == len(examples)
    assert sorted(job["example_index"] for job in jobs) == list(range(1, len(examples) + 1))
    assert all(row["synthetic_laptops"] == 0 for row in folds if row["method"] == "selected")
    assert all(row["search_stop_reason"] == "two_increases_without_improvement" for row in folds)


@pytest.mark.parametrize(("cap", "hits", "attempts", "selected_count", "reason"), [
    (32, {0: 1, 2: 8}, [0, 2], 2, "target_reached"),
    (32, {0: 5, 2: 5, 4: 5}, [0, 2, 4], 0, "two_increases_without_improvement"),
    (32, {0: 5, 2: 5, 4: 6, 8: 6, 16: 7, 32: 4}, [0, 2, 4, 8, 16, 32], 16, "cap_reached"),
    (3, {0: 1, 2: 5}, [0, 2], 2, "cap_reached"),
    (0, {0: 1}, [0], 0, "cap_reached"),
])
def test_adaptive_search_stops_early_and_breaks_ties_by_count_then_mae(cap, hits, attempts, selected_count, reason):
    attempted = []
    high_mae, low_mae = augmentation.CANDIDATES[:2]

    def scores(count):
        attempted.append(count)
        return [(high_mae, hits[count], 100 - count), (low_mae, hits[count], 90 - count)]

    result, real_only, _, stopped = augmentation.search_counts(augmentation.synthetic_sizes(cap), 10, scores)
    assert attempted == attempts
    assert result == augmentation.Candidate(selected_count, low_mae)
    assert real_only == augmentation.Candidate(0, low_mae)
    assert stopped == reason


def test_synthetic_generation_cannot_use_incomplete_single_configuration():
    templates = build_examples(read_table(ROOT / "tests/fixtures/sample_v3.csv", RUN_FIELDS, "Fixture"))[0]
    assert mock_data.simulate_sessions(templates[:1], 0, 11) == []
    with pytest.raises(ValueError, match="requires a complete"):
        mock_data.simulate_sessions(templates[:1], 1, 11)


@pytest.mark.parametrize(("helpful", "selected_count", "exported_count"), [(False, 0, 1), (True, 2, 2)])
def test_deployment_refits_all_real_laptops_and_exports_selected_simulations(
    tmp_path, monkeypatch, helpful, selected_count, exported_count,
):
    fixture = ROOT / "tests/fixtures/sample_v3.csv"
    rows = read_table(fixture, RUN_FIELDS, "Fixture")
    devices = {"one", "two", "three", "four"}
    measured = tmp_path / "measured.csv"
    with measured.open("w", newline="") as target:
        writer = csv.DictWriter(target, tuple(rows[0]))
        writer.writeheader()
        for device in sorted(devices):
            writer.writerows(
                {**row, "device_id": device, "session_id": device, "run_id": f"{device}-{index}"}
                for index, row in enumerate(rows)
            )

    def predict(train, validation, settings):
        simulated = any(job.device_id not in devices for job in train)
        assert all(job.device_id in devices for job in validation)
        multiplier = 1.0 if simulated == helpful else 2.0
        return [multiplier * job.runtime_seconds for job in validation]

    monkeypatch.setattr(augmentation, "predict_for_settings", predict)
    output = tmp_path / "deployment"
    exports = tmp_path / "exports"
    exports.mkdir()
    report = augmentation.run_experiment(measured, output, seed=123, cap=2, synthetic_output=exports)
    assert report["real_jobs"] == 48
    assert report["final_synthetic_laptops"] == selected_count
    assert report["exported_synthetic_sessions"] == exported_count
    for path in exports.glob("synthetic_*.csv"):
        issues = []
        examples, count = read_rows(path, issues)
        assert count == 36 and all(validate_row(row, issues) for row in examples)
        assert not issues
    assert sorted(path.name for path in exports.glob("synthetic_*.csv")) == sorted(report["synthetic_files"])
    bundle = load_catboost_bundle(output / CATBOOST_FILENAME)
    assert bundle["training"]["devices"] == 4
    assert bundle["training"]["examples"] == 48 + 12 * selected_count
