import csv
from collections import Counter
from pathlib import Path

import pytest

from wattoptima import runtime_tuning

FIXTURE = Path(__file__).parent / "fixtures" / "sample_v3.csv"


def test_nested_tuning_records_disjoint_folds_and_breaks_ties(tmp_path, monkeypatch, capsys):
    with FIXTURE.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames
        sample_runs = list(reader)
    runs = tmp_path / "runs.csv"
    targets = {"A": 1, "B": 2, "C": 3, "D": 4}
    with runs.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for device, seconds in targets.items():
            # A has twice as many examples, but should have the same MAE weight.
            for session in range(2 if device == "A" else 1):
                writer.writerows({
                    **row,
                    "device_id": device,
                    "session_id": f"{device}-{session}",
                    "run_id": f"{device}-{session}-{row['run_id']}",
                    "runtime_seconds": str(seconds),
                } for row in sample_runs)

    recorded_fits = Counter()

    def predict_fixed_time(training, testing, configuration):
        training_ids = frozenset(example.device_id for example in training)
        testing_ids = {example.device_id for example in testing}
        assert training_ids.isdisjoint(testing_ids)
        (test_device,) = testing_ids
        recorded_fits[training_ids, test_device, configuration] += 1
        return [0.5] * len(testing)

    monkeypatch.setattr(runtime_tuning, "predict_for_configuration", predict_fixed_time)
    output = tmp_path / "experiment"
    assert runtime_tuning.main(["--runs-file", str(runs), "--output-dir", str(output)]) == 0
    assert "Evaluated 60 examples across 4 held-out laptops." in capsys.readouterr().out

    all_devices = frozenset(targets)
    expected_fits = Counter()
    for held_out in all_devices:
        training = all_devices - {held_out}
        for validation in training:
            for config in ((2, 75), (2, 150), (4, 75), (4, 150)):
                expected_fits[training - {validation}, validation, config] += 1
        expected_fits[training, held_out, (2, 75)] += 1
        expected_fits[training, held_out, (4, 150)] += 1
    assert recorded_fits == expected_fits

    with (output / runtime_tuning.SUMMARY_FILE).open(encoding="utf-8", newline="") as file:
        summary = list(csv.DictReader(file))
    assert [(row["Held-out laptop"], row["Selected depth"], row["Selected iterations"]) for row in summary] == [
        ("A", "2", "75"), ("B", "2", "75"), ("C", "2", "75"), ("D", "2", "75"), ("Overall", "", ""),
    ]
    assert float(summary[-1]["Tuned MAE (ms)"]) == 2000
    assert float(summary[-1]["Original V1 MAE (ms)"]) == 2000
    assert float(summary[1]["Baseline MAE (ms)"]) == 0

    with (output / runtime_tuning.INNER_FILE).open(encoding="utf-8", newline="") as file:
        scores = list(csv.DictReader(file))
    assert len(scores) == 48
    assert sum(row["selected"] == "True" for row in scores) == 12
    for row in scores:
        train_ids = set(row["training_laptops"].split())
        assert train_ids == all_devices - {row["held_out_laptop"], row["validation_laptop"]}
    b_fold = [row for row in scores if row["held_out_laptop"] == "B"]
    for row in b_fold:
        assert float(row["mean_validation_mae_ms"]) == pytest.approx((500 + 2500 + 3500) / 3)

    with (output / runtime_tuning.PREDICTIONS_FILE).open(encoding="utf-8", newline="") as file:
        predictions = list(csv.DictReader(file))
    assert sorted(int(row["example_index"]) for row in predictions) == list(range(1, 61))
    assert {row["session_id"] for row in predictions if row["held_out_laptop"] == "A"} == {"A-0", "A-1"}
    assert all(set(row["training_laptops"].split()) == all_devices - {row["held_out_laptop"]} for row in predictions)
