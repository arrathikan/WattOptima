import csv

import pytest

from wattoptima.__main__ import main

COLUMNS = ("held_out_device_id", "observed_runtime_seconds", "catboost_prediction_seconds")


def run_check(tmp_path, rows, columns=COLUMNS):
    path = tmp_path / "held_out_predictions.csv"
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(columns)
        writer.writerows(rows)
    return main(["check-catboost", "--predictions-file", str(path)])


def test_catboost_table_includes_boundaries_and_weights_each_laptop_equally(tmp_path, capsys):
    assert run_check(tmp_path, [("A", 10, 8), ("A", 10, 12), ("B", 20, 25)]) == 0
    output = capsys.readouterr()
    assert not output.err
    title, counts, blank, *table = output.out.splitlines()
    assert title == "CatBoost model performance"
    assert counts == "Evaluated examples: 3 | Held-out laptops: 2"
    assert blank == ""
    assert [tuple(part.strip() for part in line.rsplit("  ", 1)) for line in table] == [
        ("Evaluation metric", "Current result"),
        ("Predictions within ±20% of measured runtime", "66.67% (2 of 3)"),
        ("Mean absolute error (MAE)", "3500.000 ms"),
        ("Root mean squared error (RMSE)", "3316.625 ms"),
        ("R² score", "0.505"),
    ]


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
