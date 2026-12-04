import csv
import json
import pickle
import subprocess
import sys
from datetime import UTC, date, datetime, time, timedelta
from math import exp, log
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
from catboost import CatBoostError, CatBoostRegressor
from streamlit.testing.v1 import AppTest

from wattoptima.runtime import (
    CATBOOST_FEATURES, CATBOOST_FILENAME, MODEL_FILENAME, PREDICTIONS_FILENAME, REPORT_FILENAME, RIDGE_FILENAME,
    TRAIN_COMMAND, load_bundle, load_catboost_bundle, predict_runtime, train_runtime,
)
from wattoptima.runtime_demo import (
    DEFAULT_TIMEZONE, MODEL_PATH_ENV, deadline_at, gib_to_bytes, latest_estimated_start,
    make_request, supported_samples,
)

ROOT = Path(__file__).resolve().parents[1]
GENERATED = "mixed-shake256-v1:20260413:100000000"


@pytest.fixture(scope="module")
def candidates(tmp_path_factory):
    project = tmp_path_factory.mktemp("runtime_demo")
    copyfile(ROOT / "runtime_app.py", project / "runtime_app.py")
    (project / ".streamlit").mkdir()
    copyfile(ROOT / ".streamlit/runtime_demo.css", project / ".streamlit/runtime_demo.css")
    with (ROOT / "tests/fixtures/sample_v3.csv").open(newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames
        runs = list(reader)
    with (project / "runs.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for device in ("device-a", "device-b"):
            writer.writerows({
                **row, "device_id": device, "session_id": f"{device}-session", "run_id": f"{device}-{row['run_id']}",
            } for row in runs)
    output = project / "data/models/runtime"
    report = train_runtime(project / "runs.csv", output)
    assert report["model_selection"]["predictor"] == "baseline"
    return project, output


def test_sample_choices_come_from_the_saved_bundle(candidates):
    _, folder = candidates
    catboost = load_catboost_bundle(folder / CATBOOST_FILENAME)
    choices = supported_samples(catboost)
    assert [(sample.input_bytes, sample.levels) for sample in choices.values()] == [
        (25_000_000, (6,)), (100_000_000, (6,)), (250_000_000, (6,)),
        (480_000, (1, 6, 9)), (313_352, (1, 6, 9)), (144_638, (1, 6, 9)),
    ]
    without_level_nine = [
        row for row in catboost["supported_workloads"]
        if not (row["input_id"] == "wattoptima-txt-v1" and row["compression_level"] == 9)
    ]
    reduced = supported_samples({**catboost, "supported_workloads": without_level_nine})
    assert reduced["wattoptima-txt-v1"].levels == (1, 6)


def test_form_mapping_and_gib_conversion(candidates):
    _, folder = candidates
    sample = supported_samples(load_catboost_bundle(folder / CATBOOST_FILENAME))[GENERATED]
    hardware = {
        "cpu_model": "  Unseen CPU ", "cpu_architecture": "arm64", "logical_core_count": 8,
        "ram_gib": 16.5, "os": "macOS", "power_source": "battery", "power_mode": "low_power_off",
    }
    assert make_request(sample, 6, **hardware) == {
        "workload": {"input_id": GENERATED, "compression_level": 6},
        "laptop": {
            "cpu_model": "Unseen CPU", "cpu_architecture": "arm64", "logical_core_count": 8,
            "total_ram_bytes": 17_716_740_096, "os": "macOS",
            "power_source": "battery", "power_mode": "low_power_off",
        },
    }
    with pytest.raises(ValueError, match="compression level supported"):
        make_request(sample, 9, **hardware)
    assert make_request(sample, 6, **{**hardware, "cpu_architecture": " custom-arch "})["laptop"][
        "cpu_architecture"
    ] == "custom-arch"
    assert gib_to_bytes(None) is None
    with pytest.raises(ValueError, match="Installed RAM"):
        gib_to_bytes(float("inf"))


@pytest.mark.parametrize(("model", "message"), [
    ("missing", "No runtime bundle"),
    ("baseline", "must contain a versioned WattOptima CatBoost predictor"),
    ("ridge", "must contain a versioned WattOptima CatBoost predictor"),
    ("version", "Unsupported runtime bundle version"),
    ("schema", "incompatible runtime feature schema"),
])
def test_app_disables_prediction_for_missing_or_incompatible_model(candidates, tmp_path, monkeypatch, model, message):
    project, folder = candidates
    reference = {"baseline": MODEL_FILENAME, "ridge": RIDGE_FILENAME}.get(model)
    path = folder / reference if reference else tmp_path / CATBOOST_FILENAME
    if model in {"version", "schema"}:
        bundle = load_catboost_bundle(folder / CATBOOST_FILENAME)
        update = {"model_version": "future"} if model == "version" else {"feature_schema": {}}
        path.write_bytes(pickle.dumps({**bundle, **update}))
    monkeypatch.setenv(MODEL_PATH_ENV, str(path))
    app = AppTest.from_file(project / "runtime_app.py").run()
    assert not app.exception
    assert message in app.error[0].value
    assert TRAIN_COMMAND in app.error[0].value
    assert app.button[0].disabled
    assert not app.metric


def test_app_calls_catboost_and_matches_direct_and_cli_inference(candidates, tmp_path, monkeypatch):
    project, folder = candidates
    monkeypatch.delenv(MODEL_PATH_ENV, raising=False)
    catboost = load_catboost_bundle(folder / CATBOOST_FILENAME)
    winner = load_bundle(folder / MODEL_FILENAME)
    assert winner["predictor"] == "baseline" and catboost["predictor"] == "catboost"
    assert winner["training_run_id"] == catboost["training_run_id"]
    request = {
        "workload": {"input_id": GENERATED, "compression_level": 6},
        "laptop": {
            "cpu_model": "Unseen CPU", "cpu_architecture": "arm64", "logical_core_count": 8,
            "total_ram_bytes": 16 * 2**30, "os": "macOS", "power_source": "battery", "power_mode": "low_power_off",
        },
    }
    captured = []
    actual_predict = CatBoostRegressor.predict
    sentinel_seconds = 0.042

    def predict_sentinel(model, features, **kwargs):
        captured.append(features.copy())
        return np.array([log(sentinel_seconds)])

    monkeypatch.setattr(CatBoostRegressor, "predict", predict_sentinel)
    app = AppTest.from_file(project / "runtime_app.py").run()
    assert not app.exception
    assert app.title[0].value == "WattOptima Runtime Predictor"
    assert app.subheader[0].value == "Predict ZIP runtime for supported benchmark files"
    assert app.selectbox(key="sample").value == GENERATED
    assert "Bundled TXT · ZIP 1, 6, 9" in app.selectbox(key="sample").options
    assert app.radio(key=f"level:{GENERATED}").options == ["6 · Balanced"]
    assert app.radio(key=f"level:{GENERATED}").disabled
    assert any("This sample was benchmarked at level 6." in caption.value for caption in app.caption)
    assert any("Level 6 balances compression time and ZIP size." in caption.value for caption in app.caption)
    assert any("100,000,000 bytes" in caption.value for caption in app.caption)
    app.text_input(key="cpu_model").set_value("Unseen CPU")
    app.selectbox(key="cpu_architecture").select("arm64")
    app.number_input(key="logical_core_count").set_value(8)
    app.number_input(key="ram_gib").set_value(16.0)
    app.selectbox(key="os").select("macOS")
    app.selectbox(key="power_source").select("battery")
    app.selectbox(key="power_mode").select("low_power_off")
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.metric[0].value == "42 ms"
    assert app.session_state["last_prediction"]["prediction"]["predicted_runtime_seconds"] == pytest.approx(sentinel_seconds)
    features, = captured
    assert tuple(features.columns) == CATBOOST_FEATURES
    assert features.iloc[0].to_dict() == {
        "input_bytes": log(100_000_000), "compression_level": 6, "logical_core_count": 8,
        "total_ram_bytes": 16 * 2**30, "input_type": "generated", "cpu_model": "Unseen CPU",
        "cpu_architecture": "arm64", "os": "macOS", "power_source": "battery", "power_mode": "low_power_off",
    }
    assert "Unseen CPU" not in catboost["training_categories"]["cpu_model"]

    def predict_failure(*args, **kwargs):
        raise CatBoostError("forced inference failure")

    monkeypatch.setattr(CatBoostRegressor, "predict", predict_failure)
    app.button[0].click().run()
    assert not app.exception and "forced inference failure" in app.error[0].value
    assert not app.metric and "last_prediction" not in app.session_state

    monkeypatch.setattr(CatBoostRegressor, "predict", actual_predict)
    expected = predict_runtime(catboost, request)
    direct_seconds = exp(float(catboost["model"].predict(features, thread_count=1)[0]))
    assert expected["predicted_runtime_seconds"] == direct_seconds
    input_file = tmp_path / "prediction.json"
    input_file.write_text(json.dumps(request))
    cli = subprocess.run(
        [sys.executable, "-m", "wattoptima", "predict-runtime", "--input-file", str(input_file)],
        cwd=project, check=True, capture_output=True, text=True,
    )
    assert json.loads(cli.stdout) == expected

    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.session_state["last_prediction"]["prediction"] == expected
    displayed, unit = app.metric[0].value.split()
    assert unit == ("ms" if direct_seconds < 1 else "s")
    assert float(displayed) / (1000 if unit == "ms" else 1) == pytest.approx(direct_seconds, rel=1e-6)
    assert any("CatBoostRegressor · zip-catboost-v1" in caption.value for caption in app.caption)
    app.selectbox(key="sample").select("wattoptima-txt-v1").run()
    assert app.radio(key="level:wattoptima-txt-v1").options == ["1 · Fast", "6 · Balanced", "9 · Smaller ZIP"]
    assert not app.radio(key="level:wattoptima-txt-v1").disabled
    assert any("Level 1 favors speed" in caption.value and "Level 9 aims for a smaller ZIP" in caption.value
               for caption in app.caption)
    assert app.session_state["last_prediction"]["prediction"] == expected
    assert any("Generated 100 MB · ZIP level 6" in markdown.value for markdown in app.markdown)
    app.radio(key="level:wattoptima-txt-v1").set_value(9)
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["last_prediction"]["prediction"]["workload"]["compression_level"] == 9
    app.selectbox(key="sample").select(GENERATED).run()
    assert app.radio(key=f"level:{GENERATED}").value == 6


def test_app_rejects_empty_hardware_and_accepts_a_single_architecture(candidates, monkeypatch):
    project, _ = candidates
    monkeypatch.delenv(MODEL_PATH_ENV, raising=False)
    app = AppTest.from_file(project / "runtime_app.py").run()
    assert not app.error
    app.button[0].click().run()
    assert not app.exception
    assert "Enter at least one hardware detail" in app.error[0].value
    assert not app.metric
    assert "last_prediction" not in app.session_state

    options = app.selectbox(key="cpu_architecture").options
    assert {"AMD64", "aarch64", "armv7l", "riscv64"}.issubset(options)
    app.selectbox(key="cpu_architecture").select("riscv64")
    app.button[0].click().run()
    assert not app.error
    assert app.metric
    assert app.session_state["last_prediction"]["laptop"]["cpu_architecture"] == "riscv64"

    app.selectbox(key="cpu_architecture").select(None)
    app.button[0].click().run()
    assert "Enter at least one hardware detail" in app.error[0].value
    assert not app.metric
    assert "last_prediction" not in app.session_state


def test_deadline_estimate_uses_fixed_clock_and_safety_margin():
    deadline = deadline_at(date(2027, 1, 12), time(15, 0), DEFAULT_TIMEZONE)
    assert deadline is not None
    latest, passed = latest_estimated_start(
        deadline, 0.25, 60, now=datetime(2027, 1, 12, 9, 28, tzinfo=UTC),
    )
    assert latest.isoformat() == "2027-01-12T14:58:59.750000+05:30"
    assert not passed
    assert latest_estimated_start(deadline, 0.25, 60, now=latest + timedelta(seconds=1))[1]
    assert deadline_at(None, None, DEFAULT_TIMEZONE) is None
    with pytest.raises(ValueError, match="both a deadline date and time"):
        deadline_at(date(2027, 1, 12), None, DEFAULT_TIMEZONE)


@pytest.mark.parametrize("day", [date(2027, 3, 14), date(2027, 11, 7)])
def test_deadline_rejects_nonunique_local_times(day):
    clock = time(2, 30) if day.month == 3 else time(1, 30)
    with pytest.raises(ValueError, match="ambiguous or unavailable"):
        deadline_at(day, clock, "America/New_York")


def test_app_renders_submitted_deadline_with_timezone_and_margin(candidates, monkeypatch):
    project, _ = candidates
    monkeypatch.delenv(MODEL_PATH_ENV, raising=False)
    app = AppTest.from_file(project / "runtime_app.py").run()
    assert app.text_input(key="deadline_timezone").value == "Asia/Colombo"
    app.number_input(key="logical_core_count").set_value(8)
    app.date_input(key="deadline_date").set_value(date(2027, 1, 12))
    app.time_input(key="deadline_time").set_value(time(15))
    app.number_input(key="margin").set_value(42)
    app.button[0].click().run()
    assert not app.exception
    assert any("Latest estimated start" in markdown.value for markdown in app.markdown)
    assert any("Asia/Colombo · 42 s safety margin" in caption.value for caption in app.caption)
    assert app.session_state["last_prediction"]["prediction"]["predictor"] == "catboost"


def test_accuracy_uses_recorded_results_and_equal_laptop_weights(candidates, tmp_path, monkeypatch):
    project, folder = candidates
    with (folder / PREDICTIONS_FILENAME).open(newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames
        rows = list(reader)
    laptop_a, laptop_b = (next(row for row in rows if row["held_out_device_id"] == device)
                          for device in ("device-a", "device-b"))
    synthetic = []
    for row, predictions in [
        (laptop_a, (0.42, 0.51, 0.60)),
        ({**laptop_a, "session_id": "device-a-second-session"}, (0.42, 0.51, 0.60)),
        (laptop_b, (0.67, 0.68, 0.87)),
    ]:
        example = {**row, "observed_runtime_seconds": 0.47, "baseline_fallback": "True"}
        for method, seconds in zip(("catboost", "ridge", "baseline"), predictions, strict=True):
            example[f"{method}_prediction_seconds"] = seconds
            example[f"{method}_absolute_error_seconds"] = abs(seconds - 0.47)
        synthetic.append(example)
    with (tmp_path / PREDICTIONS_FILENAME).open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(synthetic)
    report = json.loads((folder / REPORT_FILENAME).read_text())
    report["evaluation"]["per_device"][0]["held_out_examples"] = 2
    report["evaluation"]["per_device"][1]["held_out_examples"] = 1
    (tmp_path / REPORT_FILENAME).write_text(json.dumps(report))
    monkeypatch.setenv(MODEL_PATH_ENV, str(tmp_path / CATBOOST_FILENAME))

    def unexpected_inference(*args, **kwargs):
        pytest.fail("Held-out comparisons must use recorded predictions.")

    monkeypatch.setattr(CatBoostRegressor, "predict", unexpected_inference)
    app = AppTest.from_file(project / "runtime_app.py").run()
    app.radio(key="prediction_mode").set_value("How accurate is it?").run()
    assert not app.exception and not app.error
    assert any("Evaluated **2 laptops**" in message.value for message in app.markdown)
    scores = app.table[0].value
    assert scores.loc["Laptop 1"].to_list() == ["0.05 s / 50 ms", "0.04 s / 40 ms", "0.13 s / 130 ms"]
    assert scores.loc["Laptop 2"].to_list() == ["0.2 s / 200 ms", "0.21 s / 210 ms", "0.4 s / 400 ms"]
    assert scores.loc["Overall MAE"].to_list() == ["0.125 s / 125 ms", "0.125 s / 125 ms", "0.265 s / 265 ms"]
    assert any("**Tied for lowest overall MAE**" in message.value and "Ridge" in message.value
               and "CatBoost" in message.value for message in app.markdown)

    assert app.selectbox(key="held_out_laptop").value == "device-a"
    workload = app.selectbox(key="held_out_workload:device-a")
    assert len(workload.options) == 2
    assert "Session device-a-session" in workload.options[0]
    assert "Session device-a-second-session" in workload.options[1]
    assert any("overall training-fold median" in caption.value for caption in app.caption)
    assert app.table[1].value.to_dict() == {"Recorded prediction": {
        "CatBoost": "420 ms", "Ridge": "510 ms", "Workload-median baseline": "600 ms",
    }}
    assert not app.metric
    assert app.button[0].label == "Reveal measured runtime"
    app.button[0].click().run()
    assert [(metric.label, metric.value) for metric in app.metric] == [("Measured median runtime", "470 ms")]
    assert app.table[1].value["Absolute error"].to_dict() == {
        "CatBoost": "50 ms", "Ridge": "40 ms", "Workload-median baseline": "130 ms",
    }
    assert any("Median of 3 successful repetitions" in caption.value for caption in app.caption)

    app.selectbox(key="held_out_workload:device-a").select(1).run()
    assert not app.metric and "Absolute error" not in app.table[1].value
    app.selectbox(key="held_out_workload:device-a").select(0).run()
    assert not app.metric and "Absolute error" not in app.table[1].value
    app.button[0].click().run()
    app.selectbox(key="held_out_laptop").select("device-b").run()
    assert not app.metric and "Absolute error" not in app.table[1].value
    app.selectbox(key="held_out_laptop").select("device-a").run()
    assert not app.metric and "Absolute error" not in app.table[1].value


@pytest.mark.parametrize(("case", "problem"), [
    ("different_run", "refer to different runs"),
    ("device_overlap", "other laptops as its training set"),
    ("version", "incompatible runtime model version"),
    ("missing_predictions", "Could not read held-out predictions"),
    ("bad_error", "absolute error does not match"),
    ("one_laptop", "unavailable with only one eligible laptop"),
])
def test_held_out_demo_rejects_invalid_or_unavailable_evaluation(candidates, tmp_path, monkeypatch, case, problem):
    project, folder = candidates
    if case != "missing_predictions":
        copyfile(folder / PREDICTIONS_FILENAME, tmp_path / PREDICTIONS_FILENAME)
    report = json.loads((folder / REPORT_FILENAME).read_text())
    if case == "different_run":
        report["training_run_id"] = "another-run"
    elif case == "device_overlap":
        fold = report["evaluation"]["per_device"][0]
        fold["training_device_ids"] = [fold["held_out_device_id"]]
    elif case == "version":
        report["model_version"] = "zip-runtime-v1"
    elif case == "bad_error":
        predictions = tmp_path / PREDICTIONS_FILENAME
        with predictions.open(newline="") as source:
            reader = csv.DictReader(source)
            fields = reader.fieldnames
            rows = list(reader)
        rows[0]["catboost_absolute_error_seconds"] = "999"
        with predictions.open("w", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    elif case == "one_laptop":
        train_runtime(ROOT / "tests/fixtures/sample_v3.csv", tmp_path)
        report = json.loads((tmp_path / REPORT_FILENAME).read_text())
    (tmp_path / REPORT_FILENAME).write_text(json.dumps(report))
    monkeypatch.setenv(MODEL_PATH_ENV, str(tmp_path / CATBOOST_FILENAME))
    app = AppTest.from_file(project / "runtime_app.py").run()
    app.radio(key="prediction_mode").set_value("How accurate is it?").run()
    assert not app.exception and problem in app.error[0].value
    assert app.code[0].value == f"{TRAIN_COMMAND} --output-dir {tmp_path}"
    assert not app.metric and not app.button and not app.table
