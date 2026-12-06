from collections import Counter
from dataclasses import replace
from pathlib import Path
from uuid import UUID

import pytest

from wattoptima import runtime_accuracy as accuracy
from wattoptima.analysis import RUN_FIELDS, read_table
from wattoptima.benchmarks import read_rows, validate_row
from wattoptima.runtime import fit_bundle, predict_runtime
from wattoptima.runtime_data import build_examples

ROOT = Path(__file__).resolve().parents[1]


def test_nested_accuracy_uses_disjoint_laptops_and_selects_tolerance_then_mae(monkeypatch):
    sample = read_table(ROOT / "tests/fixtures/sample_v3.csv", RUN_FIELDS, "Fixture")
    example = build_examples(sample)[0][0]
    examples = [replace(example, device_id=device, runtime_seconds=10) for device in "ABCD"]
    boundary = accuracy.Settings(2, 75, "raw")
    best = accuracy.Settings(4, 75, "log")
    tested = set()

    def predict(train, test, settings):
        assert {e.device_id for e in train}.isdisjoint(e.device_id for e in test)
        tested.add(settings)
        return [8 if settings == boundary else 10 if settings == best else 13 for _ in test]

    monkeypatch.setattr(accuracy, "predict_for_settings", predict)
    folds, scores, jobs = accuracy.evaluate_accuracy(examples)
    assert tested == set(accuracy.CANDIDATES) and len(tested) == 8
    assert len(scores) == 4 * 8
    assert all(row["validation_jobs"] == 3 for row in scores)
    boundary_scores = [row for row in scores if row["depth"] == 2 and row["iterations"] == 75 and row["target"] == "raw"]
    assert [row["within_tolerance"] for row in boundary_scores] == [3, 3, 3, 3]
    assert {(row["depth"], row["iterations"], row["target"]) for row in scores if row["selected"]} == {
        (best.depth, best.iterations, best.target),
    }
    for row in folds:
        assert set(row["training_laptops"].split()) == set("ABCD") - {row["held_out_device_id"]}
    assert sorted(job["example_index"] for job in jobs) == [1, 2, 3, 4]
    assert accuracy.metrics(jobs, "original")["within_tolerance"] == 0
    assert accuracy.metrics(jobs, "tuned")["within_tolerance"] == 4


def test_raw_bundle_predicts_seconds_without_exponentiating():
    rows = read_table(ROOT / "tests/fixtures/sample_v3.csv", RUN_FIELDS, "Fixture")
    examples = [replace(example, runtime_seconds=0.75) for example in build_examples(rows)[0]]
    bundle = fit_bundle(examples, "catboost", "raw-test", target="raw", form_inputs_only=True)
    workload = examples[0].workload
    result = predict_runtime(bundle, {
        "workload": {"input_id": workload.input_id, "compression_level": workload.compression_level},
        "laptop": {"cpu_model": "Unseen CPU"},
    })
    assert result["predicted_runtime_seconds"] == pytest.approx(0.75)
    assert bundle["feature_schema"]["target"]["transform"] == "identity"


def test_mock_sessions_pass_collector_reader_in_isolation():
    source = ROOT / "datasets/wattoptima_runtime_v1.csv"
    before = source.read_bytes()
    rows = []
    for file in sorted((ROOT / "data/mock").glob("mock_laptop_*.csv")):
        issues = []
        imported, count = read_rows(file, issues)
        assert count == len(imported) == 36
        assert all(validate_row(row, issues) for row in imported) and not issues
        rows.extend(row.values for row in imported)
    assert sorted(Counter(row["session_id"] for row in rows).values()) == [36, 36]
    assert len(rows) == 72 and not build_examples(rows)[0]
    assert all(UUID(row[field]).version == 4 for row in rows for field in ("device_id", "session_id", "run_id"))
    assert not {row["device_id"] for row in rows} & {
        row["device_id"] for row in read_table(source, RUN_FIELDS, "Measured benchmarks")
    }
    assert source.read_bytes() == before
