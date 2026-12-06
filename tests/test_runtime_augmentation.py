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
        return [1.0] * len(validation)

    monkeypatch.setattr(augmentation, "simulate_sessions", simulate)
    monkeypatch.setattr(augmentation, "predict_for_settings", predict)
    jobs, folds, validation = augmentation.evaluate(examples, seed=42)
    assert len(donor_splits) == 10
    assert {count for donors, count, _ in model_splits if len(donors) == 2} == {0, 5, 15}
    assert len(validation) == 4 * 24
    assert len(jobs) == len(examples)
    assert sorted(job["example_index"] for job in jobs) == list(range(1, len(examples) + 1))
    assert all(row["synthetic_laptops"] == 0 for row in folds if row["method"] == "allow_zero")


def test_synthetic_generation_cannot_use_incomplete_single_configuration():
    templates = build_examples(read_table(ROOT / "tests/fixtures/sample_v3.csv", RUN_FIELDS, "Fixture"))[0]
    assert mock_data.simulate_sessions(templates[:1], 0, 11) == []
    with pytest.raises(ValueError, match="requires a complete"):
        mock_data.simulate_sessions(templates[:1], 1, 11)
