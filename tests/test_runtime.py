import csv
import json
import os
import subprocess
import sys
from math import isfinite, log
from pathlib import Path

import pytest

from wattoptima import runtime
from wattoptima.benchmark_schema import CSV_FIELDS
from wattoptima.runtime_data import build_examples, feature_schema, feature_vector

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
BASELINE_INPUT = "mixed-shake256-v1:20260413:100000000"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows, fields=CSV_FIELDS):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fixture_runs(version):
    return read_csv(FIXTURES / f"sample_v{version}.csv")


def device_runs(device, runtimes, *, cpu_model="", cores=""):
    return [
        {
            **row, "device_id": device, "session_id": f"{device}-session", "run_id": f"{device}-{row['run_id']}",
            "runtime_seconds": str(runtimes[int(row["input_bytes"])]), "cpu_model": cpu_model,
            "logical_core_count": cores, "total_ram_bytes": "",
        }
        for row in fixture_runs(2)
    ]


def request_for(**laptop):
    return {"workload": {"input_id": BASELINE_INPUT, "compression_level": 6}, "laptop": laptop}


def test_aggregation_separates_power_modes_and_retains_incomplete_groups():
    source = [row for row in fixture_runs(3) if row["input_id"] == BASELINE_INPUT]
    for row, seconds in zip(source, ("1", "3", "99"), strict=True):
        row.update(runtime_seconds=seconds, power_source="battery", power_mode="low_power_off")
    source[-1]["power_mode"] = "low_power_on"
    examples, report = build_examples(source)

    assert len(examples) == 2
    assert [example.repetition_count for example in examples] == [2, 1]
    assert [example.runtime_seconds for example in examples] == [2, 99]
    assert [example.hardware["power_mode"] for example in examples] == ["low_power_off", "low_power_on"]
    assert report["incomplete_group_count"] == 2
    assert [issue["missing_repetitions"] for issue in report["group_issues"]] == [[3], [1, 2]]
    assert all(issue["used_for_training"] for issue in report["group_issues"])


def test_v2_and_v3_identify_same_generated_inputs_and_support_bundled_files():
    examples, report = build_examples(fixture_runs(2) + fixture_runs(3))
    shared = [example.workload for example in examples if example.workload.input_id == BASELINE_INPUT]
    assert len(shared) == 2 and shared[0] == shared[1]
    assert len(examples) == 15 and report["supported_configuration_count"] == 12
    assert {example.workload.input_type for example in examples} == {"generated", "txt", "csv", "jpg"}


def test_invalid_workloads_repetitions_and_runtimes_do_not_enter_training():
    rows = fixture_runs(3)[:9]
    rows[0]["runtime_seconds"] = "NaN"
    rows[1]["status"] = "failed"
    rows[2]["repetition"] = "4"
    rows[3]["input_bytes"] = "0"
    rows[4]["seed"] = "42"
    rows[8]["repetition"] = rows[7]["repetition"]
    examples, report = build_examples(rows)
    assert len(examples) == 1 and examples[0].repetition_count == 1
    assert report["discarded_rows"] == {
        "invalid_runtime": 1, "invalid_repetition": 1, "unsuccessful_run": 1, "unsupported_workload": 2,
    }
    excluded = [issue for issue in report["group_issues"] if not issue["used_for_training"]]
    assert any(issue["repeated_repetitions"] == [2] for issue in excluded)
    assert any(issue["valid_repetition_count"] == 0 for issue in excluded)


def test_only_pre_compression_fields_can_enter_feature_matrix():
    original = fixture_runs(3)[:3]
    changed = [{
        **row, "device_id": "different-device", "session_id": "different-session",
        "run_id": f"different-{row['run_id']}", "output_bytes": "99999999",
        "process_cpu_seconds": "9999", "energy_joules": "99999", "energy_batch_joules": "99999",
        "throughput_bytes_per_second": "99999", "runtime_seconds": "123",
    } for row in original]
    first, = build_examples(original)[0]
    second, = build_examples(changed)[0]
    assert first.runtime_seconds != second.runtime_seconds
    assert feature_vector(first.workload, first.hardware) == feature_vector(second.workload, second.hardware)
    schema = feature_schema()
    assert [entry["name"] for entry in schema["numeric"]] + schema["categorical"] == [
        "input_bytes", "compression_level", "logical_core_count", "total_ram_bytes",
        "input_type", "cpu_model", "cpu_architecture", "os", "power_source", "power_mode",
    ]
    assert feature_vector(first.workload, first.hardware)[0] == log(25_000_000)
    features = runtime.catboost_features([
        (first.workload, first.hardware), (second.workload, second.hardware), (first.workload, {}),
    ])
    assert features.iloc[0].equals(features.iloc[1])
    assert tuple(features.columns) == runtime.CATBOOST_FEATURES
    for name in runtime.NUMERIC_FEATURES:
        assert features[name].dtype.kind == "f"
    assert features.loc[2, list(runtime.CATEGORICAL_FEATURES[1:])].eq("unknown").all()
    assert features.loc[2, ["logical_core_count", "total_ram_bytes"]].isna().all()


def test_held_out_targets_and_features_cannot_leak_into_fit(monkeypatch):
    sizes = (25_000_000, 100_000_000, 250_000_000)
    base = dict(zip(sizes, (1, 4, 9), strict=True))
    first = device_runs("first", base, cpu_model="first CPU", cores="4")
    first += [{**row, "session_id": "first-extra-session", "run_id": f"extra-{row['run_id']}"} for row in first]
    second = device_runs("second", base, cpu_model="second CPU", cores="12")
    third = device_runs("third", base, cpu_model="third CPU", cores="20")
    original_fit = runtime.fit_ridge
    fit_details = {}
    actual_fit_catboost = runtime.fit_catboost
    catboost_training_devices = []

    def inspect_catboost_fit(examples):
        catboost_training_devices.append({example.device_id for example in examples})
        return actual_fit_catboost(examples)

    def inspect_fit(examples):
        model = original_fit(examples)
        features = model.named_steps["features"].named_transformers_
        numeric = features["numeric"].named_steps["impute"].statistics_
        categorical = features["categorical"].named_steps["encode"].categories_
        fit_details[frozenset(example.device_id for example in examples)] = (
            numeric[2], frozenset(categorical[1])
        )
        return model

    monkeypatch.setattr(runtime, "fit_ridge", inspect_fit)
    monkeypatch.setattr(runtime, "fit_catboost", inspect_catboost_fit)
    evaluation, predictions = runtime.evaluate(build_examples(first + second + third)[0], "run")
    assert len(evaluation["per_device"]) == 3
    device_ids = {row["held_out_device_id"] for row in predictions}
    assert device_ids == {"first", "second", "third"}
    for fold, trained_devices in zip(evaluation["per_device"], catboost_training_devices, strict=True):
        held_out_device = fold["held_out_device_id"]
        assert trained_devices.isdisjoint({held_out_device})
        assert set(fold["training_device_ids"]) == trained_devices == device_ids - {held_out_device}
        assert fold["training_devices"] == 2
    assert fit_details[frozenset({"second", "third"})] == (16, {"second CPU", "third CPU"})

    changed_first = [{**row, "runtime_seconds": "12345"} for row in first]
    _, changed = runtime.evaluate(build_examples(changed_first + second + third)[0], "run")
    held = [row for row in predictions if row["held_out_device_id"] == "first"]
    assert {row["session_id"] for row in held} == {"first-session", "first-extra-session"}
    assert len(held) == 6 and all(row["repetition_count"] == 3 for row in held)
    changed_held = [row for row in changed if row["held_out_device_id"] == "first"]
    for old, new in zip(held, changed_held, strict=True):
        assert new["observed_runtime_seconds"] == 12345
        assert old["baseline_prediction_seconds"] == new["baseline_prediction_seconds"] == base[old["input_bytes"]]
        assert old["ridge_prediction_seconds"] == new["ridge_prediction_seconds"]
        assert old["catboost_prediction_seconds"] == new["catboost_prediction_seconds"]
        for predictor in runtime.PREDICTORS:
            assert new[f"{predictor}_absolute_error_seconds"] == abs(
                new[f"{predictor}_prediction_seconds"] - new["observed_runtime_seconds"],
            )


def test_baseline_fallback_uses_overall_training_fold_median():
    examples, _ = build_examples(fixture_runs(2) + fixture_runs(3))
    evaluation, held = runtime.evaluate(examples, "run")
    file_held = [row for row in held if row["benchmark_group"] == "file_level_comparison"]
    assert len(file_held) == evaluation["baseline_fallbacks"] == 9
    assert all(row["baseline_fallback"] and row["baseline_prediction_seconds"] == 0.3 for row in file_held)
    assert evaluation["by_workload_group"]["size_baseline"]["devices"] == 2
    assert evaluation["by_workload_group"]["file_level_comparison"]["devices"] == 1


def test_reports_absolute_error_in_milliseconds_with_equal_laptop_weights(monkeypatch):
    sizes = (25_000_000, 100_000_000, 250_000_000)
    first = device_runs("one-workload", dict.fromkeys(sizes, 0.47))
    first = [row for row in first if row["input_bytes"] == str(sizes[0])]
    second = device_runs("three-workloads", dict.fromkeys(sizes, 0.62))
    examples, _ = build_examples(first + second)

    def fixed_catboost_predictions(model, inputs):
        return [0.42 for _ in inputs]

    monkeypatch.setattr(runtime, "predict_catboost", fixed_catboost_predictions)
    evaluation, predictions = runtime.evaluate(examples, "calculation-fixture")
    first_prediction = next(row for row in predictions if row["held_out_device_id"] == "one-workload")
    assert first_prediction["observed_runtime_seconds"] == 0.47
    assert first_prediction["catboost_prediction_seconds"] == 0.42
    assert first_prediction["catboost_absolute_error_seconds"] * 1000 == pytest.approx(50)

    one, three = evaluation["per_device"]
    assert (one["held_out_examples"], three["held_out_examples"]) == (1, 3)
    assert one["mae_milliseconds"]["catboost"] == pytest.approx(50)
    assert three["mae_milliseconds"]["catboost"] == pytest.approx(200)
    assert evaluation["macro_mae_milliseconds"]["catboost"] == pytest.approx(125)
    assert evaluation["macro_mae_milliseconds"]["baseline"] == pytest.approx(150)


def test_missing_benchmark_csv_reports_unverified_accuracy(tmp_path, capsys):
    exit_code = runtime.train_main(["--runs-file", str(tmp_path / "missing.csv"), "--output-dir", str(tmp_path)])
    assert exit_code == 2
    assert "Unseen-laptop accuracy is unverified" in capsys.readouterr().err
    assert not (tmp_path / runtime.REPORT_FILENAME).exists()


@pytest.mark.parametrize("second_times", [(10, 10, 10), (1, 100, 1)])
def test_predicted_seconds_survive_bundle_round_trip(tmp_path, second_times):
    sizes = (25_000_000, 100_000_000, 250_000_000)
    first = dict.fromkeys(sizes, 10)
    second = dict(zip(sizes, second_times, strict=True))
    source = tmp_path / "runs.csv"
    output = tmp_path / "model"
    rows = device_runs("one", first, cpu_model="known CPU") + device_runs("two", second)
    write_csv(source, rows)
    report = runtime.train_runtime(source, output)
    assert report["evidence_scope"] == "exploratory_two_devices"
    metrics = report["evaluation"]["macro_mae_seconds"]
    assert set(metrics) == set(runtime.PREDICTORS)
    winner = min(runtime.PREDICTORS, key=metrics.__getitem__)
    assert report["model_selection"]["predictor"] == winner
    assert report["live_predictor"] == "catboost"
    assert runtime.load_bundle(output / runtime.RIDGE_FILENAME)["predictor"] == "ridge"
    assert report["dataset"]["missing_optional_feature_counts"]["logical_core_count"] == 6
    assert runtime.load_bundle(output / runtime.MODEL_FILENAME)["predictor"] == winner
    bundle = runtime.load_catboost_bundle(output / runtime.CATBOOST_FILENAME)
    result = runtime.predict_runtime(bundle, request_for(cpu_model="unseen CPU", total_ram_bytes=None))
    assert result["predictor"] == "catboost"
    assert result["training_run_id"] == report["training_run_id"]
    assert isfinite(result["predicted_runtime_seconds"]) and result["predicted_runtime_seconds"] > 0
    assert bundle["feature_schema"]["target"]["unit"] == "seconds"
    assert len(bundle["supported_workloads"]) == 3
    assert bundle["training"]["examples"] == 6
    if second_times == (10, 10, 10):
        assert winner == "baseline" and metrics["baseline"] == 0
        assert result["predicted_runtime_seconds"] == pytest.approx(10)


def test_single_device_replaces_previous_model_and_evaluation(tmp_path, capsys):
    source = tmp_path / "runs.csv"
    output = tmp_path / "model"
    write_csv(source, fixture_runs(2) + fixture_runs(3))
    first = runtime.train_runtime(source, output)
    assert first["model_available"]
    assert read_csv(output / runtime.PREDICTIONS_FILENAME)
    assert (output / runtime.RIDGE_FILENAME).is_file()
    previous_bundle = (output / runtime.CATBOOST_FILENAME).read_bytes()

    write_csv(source, fixture_runs(3))
    assert runtime.train_main(["--runs-file", str(source), "--output-dir", str(output)]) == 0
    assert "Unseen-laptop accuracy is unverified" in capsys.readouterr().out
    second = json.loads((output / runtime.REPORT_FILENAME).read_text())
    assert first["training_run_id"] != second["training_run_id"]
    assert second["status"] == "insufficient_devices"
    assert second["dataset"]["eligible_devices"] == 1
    assert second["evaluation"] is None and second["model_selection"]["predictor"] is None
    assert not (output / runtime.MODEL_FILENAME).exists()
    assert not (output / runtime.RIDGE_FILENAME).exists()
    assert not (output / runtime.CATBOOST_FILENAME).exists()
    assert not read_csv(output / runtime.PREDICTIONS_FILENAME)

    (output / runtime.CATBOOST_FILENAME).write_bytes(previous_bundle)
    with pytest.raises(ValueError, match="different training runs"):
        runtime.load_catboost_bundle(output / runtime.CATBOOST_FILENAME)


@pytest.mark.parametrize(("request_update", "message"), [
    ({"workload": {"input_id": BASELINE_INPUT, "compression_level": 9}}, "Unsupported benchmark configuration"),
    ({"workload": {"input_id": "random.zip", "compression_level": 6}}, "Unsupported benchmark configuration"),
    ({"laptop": {"total_ram_bytes": -1}}, "total_ram_bytes must be a positive integer"),
    ({"laptop": {"logical_core_count": True}}, "logical_core_count must be a positive integer"),
    ({"laptop": {"process_cpu_seconds": 1}}, "only these optional fields"),
])
def test_prediction_rejects_unsupported_inputs(request_update, message):
    examples, _ = build_examples(fixture_runs(2))
    bundle = runtime.fit_bundle(examples, "baseline", "run")
    request = {**request_for(), **request_update}
    with pytest.raises(ValueError, match=message):
        runtime.predict_runtime(bundle, request)


def test_runtime_cli_with_no_ember_or_energy_columns(tmp_path):
    runs = tmp_path / "processed benchmark runs.csv"
    output = tmp_path / "saved models"
    fields = tuple(field for field in CSV_FIELDS if not field.startswith("energy_") and
                   field not in {"measurement_source", "measurement_scope"})
    rows = [{field: row.get(field, "") for field in fields} for row in fixture_runs(2) + fixture_runs(3)]
    write_csv(runs, rows, fields)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    trained = subprocess.run(
        [sys.executable, "-m", "wattoptima", "train-runtime", "--runs-file", str(runs), "--output-dir", str(output)],
        cwd=tmp_path, env=env, text=True, capture_output=True, check=False,
    )
    assert trained.returncode == 0, trained.stderr
    assert "two-device evaluation is exploratory" in trained.stdout
    assert "Held-out MAE (ms)" in trained.stdout
    assert "Overall (equal laptop weight)" in trained.stdout
    result = subprocess.run(
        [sys.executable, "-m", "wattoptima", "predict-runtime", "--model-file",
         str(output / runtime.CATBOOST_FILENAME), "--input-file", str(ROOT / "examples/runtime_prediction.json")],
        cwd=tmp_path, env=env, text=True, capture_output=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    prediction = json.loads(result.stdout)
    assert prediction["predictor"] == "catboost"
    assert 0 < prediction["predicted_runtime_seconds"] < float("inf")
    report = json.loads((output / runtime.REPORT_FILENAME).read_text())
    assert report["training_run_id"] == prediction["training_run_id"]
    assert {row["training_run_id"] for row in read_csv(output / runtime.PREDICTIONS_FILENAME)} == {
        report["training_run_id"]
    }
