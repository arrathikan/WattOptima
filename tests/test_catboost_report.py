import csv

import pytest

from wattoptima.__main__ import main

COLUMNS = ("held_out_device_id", "observed_runtime_seconds", "catboost_prediction_seconds")


def run_check(tmp_path, rows, columns=COLUMNS, options=()):
    path = tmp_path / "held_out_predictions.csv"
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(columns)
        writer.writerows(rows)
    return main(["check-catboost", "--predictions-file", str(path), *options])


def parse_table(section):
    title, header, *rows = section.splitlines()
    assert header.split() == ["Evaluation", "metric", "Current", "result"]
    return title, dict(tuple(part.strip() for part in row.rsplit("  ", 1)) for row in rows)


def test_catboost_tables_weight_each_laptop_equally_and_handle_no_yes_decisions(tmp_path, capsys):
    assert run_check(tmp_path, [("A", 10, 8), ("A", 10, 12), ("B", 20, 25)]) == 0
    output = capsys.readouterr()
    assert not output.err
    summary, runtime, classification = output.out.strip().split("\n\n")
    assert summary.splitlines() == [
        "CatBoost model performance",
        "Evaluated jobs: 3 | Held-out laptops: 2",
    ]
    assert parse_table(runtime) == ("Runtime prediction performance", {
        "Predictions within ±20% of measured runtime": "66.67% (2 of 3)",
        "Mean absolute error (MAE)": "3500.000 ms",
        "Root mean squared error (RMSE)": "3316.625 ms",
        "R² score": "0.505",
    })
    assert parse_table(classification) == ("Does the ZIP job finish within 1 second?", {
        "Classification accuracy": "100.00% (3 of 3 correct decisions)",
        "Classification precision": "undefined",
        "Classification recall": "undefined",
        "Classification F1-score": "undefined",
        "True positives (TP)": "0",
        "False positives (FP)": "0",
        "True negatives (TN)": "3",
        "False negatives (FN)": "0",
    })


def test_combined_metrics_include_both_tolerances_and_threshold_equality(tmp_path, capsys):
    rows = [
        ("A", "1", "0.8"), ("A", "0.5", "0.6"), ("A", "1.1", "1"),
        ("B", "0.9", "1.1"), ("B", "1.5", "1.3"), ("B", "0.4", "1.2"),
    ]
    assert run_check(tmp_path, rows) == 0
    _, runtime, classification = capsys.readouterr().out.strip().split("\n\n")
    assert parse_table(runtime)[1] == {
        "Predictions within ±20% of measured runtime": "66.67% (4 of 6)",
        "Mean absolute error (MAE)": "266.667 ms",
        "Root mean squared error (RMSE)": "360.555 ms",
        "R² score": "0.049",
    }
    assert parse_table(classification)[1] == {
        "Classification accuracy": "50.00% (3 of 6 correct decisions)",
        "Classification precision": "66.67%",
        "Classification recall": "50.00%",
        "Classification F1-score": "57.14%",
        "True positives (TP)": "2",
        "False positives (FP)": "1",
        "True negatives (TN)": "1",
        "False negatives (FN)": "2",
    }


def test_custom_threshold_and_negative_r_squared(tmp_path, capsys):
    rows = [("A", "0.8", "1.4"), ("B", "1.2", "0.5")]
    assert run_check(tmp_path, rows, options=("--threshold-seconds", "0.5")) == 0
    _, runtime, classification = capsys.readouterr().out.strip().split("\n\n")
    assert parse_table(runtime)[1]["R² score"] == "-9.625"
    title, scores = parse_table(classification)
    assert title == "Does the ZIP job finish within 0.5 seconds?"
    assert scores["False positives (FP)"] == "1"
    assert scores["Classification precision"] == "0.00%"
    assert scores["Classification recall"] == "undefined"
    assert scores["Classification F1-score"] == "0.00%"


@pytest.mark.parametrize("threshold", ["NaN", "Infinity", "invalid"])
def test_invalid_threshold_is_rejected(tmp_path, capsys, threshold):
    with pytest.raises(SystemExit) as exc:
        run_check(tmp_path, [("A", 1, 1)], options=("--threshold-seconds", threshold))
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert "expected a finite number of seconds" in output.err
    assert not output.out


@pytest.mark.parametrize("rows, expected", [
    ([("A", "0.05", "0.04")], "100.00% (1 of 1)"),
    ([("A", "0.05", "0.06"), ("B", "0.05", "0.039999")], "50.00% (1 of 2)"),
])
def test_decimal_boundaries_and_undefined_r_squared(tmp_path, capsys, rows, expected):
    assert run_check(tmp_path, rows) == 0
    output = capsys.readouterr().out
    assert expected in output
    assert next(line for line in output.splitlines() if line.startswith("R² score")).endswith("undefined")


@pytest.mark.parametrize("rows, columns, message", [
    ([], COLUMNS, "no held-out examples"),
    ([("A", 10)], COLUMNS[:2], "missing columns: catboost_prediction_seconds"),
    ([("", 10, 8)], COLUMNS, "missing its held_out_device_id"),
    ([("A", "", 8)], COLUMNS, "numeric observed_runtime_seconds"),
    ([("A", "NaN", 8)], COLUMNS, "finite observed_runtime_seconds"),
    ([("A", 10, "inf")], COLUMNS, "finite catboost_prediction_seconds"),
    ([("A", 0, 8)], COLUMNS, "positive observed_runtime_seconds"),
    ([("A", -1, 8)], COLUMNS, "positive observed_runtime_seconds"),
])
def test_invalid_csv_reports_error_without_a_score(tmp_path, capsys, rows, columns, message):
    assert run_check(tmp_path, rows, columns) == 2
    output = capsys.readouterr()
    assert message in output.err
    assert not output.out


def test_missing_csv_shows_command_to_generate_predictions(tmp_path, capsys):
    assert main(["check-catboost", "--predictions-file", str(tmp_path / "missing.csv")]) == 2
    output = capsys.readouterr()
    assert not output.out
    assert "missing.csv" in output.err
    assert (
        ".venv/bin/python -m wattoptima train-runtime --runs-file datasets/wattoptima_runtime_v1.csv "
        "--output-dir data/models/runtime-dataset"
    ) in output.err
