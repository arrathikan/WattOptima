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
    assert not app.table and not app.dataframe
    assert [element.label for element in app.radio] == ["ZIP compression level"]
    assert [element.label for element in app.button] == ["Predict Runtime"]
    assert all(element.label != "Held-out laptop" for element in app.selectbox)
    assert not app.date_input and not app.time_input
    assert all("deadline" not in item.label.lower() for item in [*app.expander, *app.button])
    assert {item.label for item in app.text_input} == {"CPU model"}
    assert {item.label for item in app.number_input} == {"Logical CPU cores", "Installed RAM (GiB)"}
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
    assert app.metric[0].label == "Predicted runtime"
    assert app.metric[0].value == "42 ms"
    assert not app.table and not app.dataframe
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
    assert set(app.session_state["last_prediction"]) == {"sample", "prediction", "laptop"}
    assert not app.warning
    assert all("latest estimated start" not in item.value.lower() for item in app.markdown)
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
