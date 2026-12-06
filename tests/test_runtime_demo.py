import csv
import json
import pickle
import subprocess
import sys
from math import exp, log
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
from catboost import CatBoostError, CatBoostRegressor
from streamlit.testing.v1 import AppTest

from wattoptima.runtime import (
    CATBOOST_FEATURES, CATBOOST_FILENAME, MODEL_FILENAME, RIDGE_FILENAME,
    TRAIN_COMMAND, load_bundle, load_catboost_bundle, predict_runtime, train_runtime,
)
from wattoptima.runtime_demo import MODEL_PATH_ENV, gib_to_bytes, make_request, supported_samples

ROOT = Path(__file__).resolve().parents[1]
GENERATED = "mixed-shake256-v1:20260413:100000000"
ESTIMATE_LABEL = "Estimated time to ZIP this sample on your laptop:"


def estimate_message(app):
    return next((element.value for element in app.markdown if element.value.startswith(ESTIMATE_LABEL)), None)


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
    assert estimate_message(app) is None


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
            "total_ram_bytes": 16 * 2**30, "os": None, "power_source": None, "power_mode": None,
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
    assert app.title[0].value == "Estimate ZIP compression time"
    assert app.markdown[0].value == (
        "Choose a sample and enter your laptop details to estimate how many seconds it would take to ZIP that sample."
    )
    assert not app.table and not app.dataframe
    assert [element.label for element in app.button] == ["Estimate ZIP time"]
    assert [element.label for element in app.selectbox] == ["Choose a sample", "CPU architecture"]
    assert [element.value for element in app.subheader] == ["Laptop hardware", "Runtime estimate"]
    assert any(element.value == "Enter at least one hardware detail." for element in app.caption)
    assert not app.date_input and not app.time_input
    assert all("deadline" not in item.label.lower() for item in [*app.expander, *app.button])
    assert {item.label for item in app.text_input} == {"CPU model"}
    assert {item.label for item in app.number_input} == {"Logical CPU cores", "Installed RAM (GiB)"}
    sample_picker = app.selectbox(key="sample")
    assert sample_picker.label == "Choose a sample"
    assert sample_picker.value == GENERATED
    assert {"AMD64", "aarch64", "armv7l", "riscv64"}.issubset(app.selectbox(key="cpu_architecture").options)
    assert sample_picker.options == [
        "25 MB test data", "100 MB test data", "250 MB test data",
        "Sample text file (.txt)", "Sample data table (.csv)", "Sample photo (.jpg)",
    ]
    for size in (25_000_000, 250_000_000, 100_000_000):
        app.selectbox(key="sample").select(f"mixed-shake256-v1:20260413:{size}").run()
        assert not app.radio
        assert all("Compression level" not in element.value for element in app.markdown)
    app.text_input(key="cpu_model").set_value("Unseen CPU")
    app.selectbox(key="cpu_architecture").select("arm64")
    app.number_input(key="logical_core_count").set_value(8)
    app.number_input(key="ram_gib").set_value(16.0)
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert estimate_message(app) == f"{ESTIMATE_LABEL} **0.042 seconds**"
    assert not app.table and not app.dataframe
    assert app.session_state["last_prediction"]["prediction"]["predicted_runtime_seconds"] == pytest.approx(sentinel_seconds)
    features, = captured
    assert tuple(features.columns) == CATBOOST_FEATURES
    assert features.iloc[0].to_dict() == {
        "input_bytes": log(100_000_000), "compression_level": 6, "logical_core_count": 8,
        "total_ram_bytes": 16 * 2**30, "input_type": "generated", "cpu_model": "Unseen CPU",
        "cpu_architecture": "arm64", "os": "unknown", "power_source": "unknown", "power_mode": "unknown",
    }
    assert "Unseen CPU" not in catboost["training_categories"]["cpu_model"]

    def predict_failure(*args, **kwargs):
        raise CatBoostError("forced inference failure")

    monkeypatch.setattr(CatBoostRegressor, "predict", predict_failure)
    app.button[0].click().run()
    assert not app.exception and "forced inference failure" in app.error[0].value
    assert estimate_message(app) is None and "last_prediction" not in app.session_state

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
    assert set(app.session_state["last_prediction"]) == {"sample", "prediction", "laptop"}
    assert not app.warning
    assert all("latest estimated start" not in item.value.lower() for item in app.markdown)
    assert estimate_message(app) == f"{ESTIMATE_LABEL} **{direct_seconds:.7g} seconds**"
    assert any("CatBoostRegressor · zip-catboost-v1" in caption.value for caption in app.caption)
    assert [element.value for element in app.text] == [
        "CPU model: Unseen CPU", "CPU architecture: arm64", "Logical CPU cores: 8", "Installed RAM (GiB): 16.0",
    ]

    previous = app.session_state["last_prediction"]
    app.session_state["last_prediction"] = {
        **previous, "laptop": {**previous["laptop"], "os": "macOS", "power_source": "battery", "power_mode": "low_power_off"},
    }
    app.run()
    assert not app.exception
    assert estimate_message(app) is None


def test_switching_photo_to_fixed_level_sample_passes_valid_levels_to_catboost(candidates, monkeypatch):
    project, _ = candidates
    monkeypatch.delenv(MODEL_PATH_ENV, raising=False)
    actual_predict = CatBoostRegressor.predict
    submitted_levels = []

    def capture_predict(model, features, **kwargs):
        submitted_levels.append(features["compression_level"].item())
        return actual_predict(model, features, **kwargs)

    monkeypatch.setattr(CatBoostRegressor, "predict", capture_predict)
    photo = "wattoptima-jpeg-v1"
    app = AppTest.from_file(project / "runtime_app.py").run()
    for sample_id in ("wattoptima-txt-v1", "wattoptima-csv-v1", photo):
        app.selectbox(key="sample").select(sample_id).run()
        level = app.radio(key=f"level:{sample_id}")
        assert level.label == "Compression level"
        assert level.options == ["Fast (1)", "Balanced (6)", "Maximum compression effort (9)"]
    level = app.radio(key=f"level:{photo}")
    level.set_value(9)
    app.text_input(key="cpu_model").set_value("Apple M2")
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert any(caption.value == "Sample photo (.jpg) · Maximum compression effort (9)" for caption in app.caption)

    app.selectbox(key="sample").select(GENERATED).run()
    assert estimate_message(app) is None
    assert not app.radio
    assert all("Compression level" not in element.value for element in app.markdown)
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert submitted_levels == [9, 6]
    assert app.session_state["last_prediction"]["prediction"]["workload"]["input_id"] == GENERATED


@pytest.mark.parametrize("control, field, value, empty_value", [
    ("text_input", "cpu_model", "Apple M2", ""),
    ("selectbox", "cpu_architecture", "riscv64", None),
    ("number_input", "logical_core_count", 8, None),
    ("number_input", "ram_gib", 16.0, None),
])
def test_app_rejects_empty_hardware_and_accepts_one_detail(candidates, monkeypatch, control, field, value, empty_value):
    project, _ = candidates
    monkeypatch.delenv(MODEL_PATH_ENV, raising=False)
    app = AppTest.from_file(project / "runtime_app.py").run()
    assert not app.error
    app.button[0].click().run()
    assert not app.exception
    assert "Enter at least one hardware detail" in app.error[0].value
    assert estimate_message(app) is None
    assert "last_prediction" not in app.session_state

    getattr(app, control)(key=field).set_value(value)
    app.button[0].click().run()
    assert not app.error
    assert estimate_message(app) is not None
    assert app.session_state["last_prediction"]["laptop"][field] == value

    getattr(app, control)(key=field).set_value(empty_value)
    app.button[0].click().run()
    assert "Enter at least one hardware detail" in app.error[0].value
    assert estimate_message(app) is None
    assert "last_prediction" not in app.session_state
