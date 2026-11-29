import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from shutil import copyfile

import pytest

from wattoptima.analysis import analyze
from wattoptima.benchmark_schema import CSV_FIELDS
from wattoptima.carbon import FACTOR_FIELDS

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields=CSV_FIELDS):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def baseline_runs(version):
    return [
        row for row in read_csv(FIXTURES / f"sample_v{version}.csv")
        if row["input_bytes"] == "100000000"
    ]


def with_batch(rows):
    return [
        {
            **row, "energy_status": "batch_estimate", "energy_batch_id": "shared-batch",
            "energy_joules": "3600", "energy_batch_operations": "10", "energy_batch_joules": "36000",
            "energy_reason": "", "measurement_source": "synthetic-meter",
            "measurement_scope": "collector_process_cpu", "power_source": "battery",
        }
        for row in rows
    ]


def write_factor(path, **updates):
    values = {
        "country": "Sri Lanka", "year": "2025", "intensity": "500",
        "unit": "gCO2e/kWh", "source_filename": "synthetic-ember.csv",
    }
    write_csv(path, [{**values, **updates}], FACTOR_FIELDS)


def test_median_of_session_medians_and_observed_conditions(tmp_path):
    v2 = baseline_runs(2)
    v3 = baseline_runs(3)
    for row, value in zip(v2, ("1", "3", "99")):
        row["runtime_seconds"] = value
    for row, value in zip(v3, ("5", "7", "9")):
        row.update(device_id=v2[0]["device_id"], runtime_seconds=value,
                   power_source="battery", power_mode="low_power_off")
    faster = [
        {**row, "device_id": "another-device", "session_id": "another-session",
         "run_id": f"another-{row['run_id']}", "runtime_seconds": value}
        for row, value in zip(v3, ("4", "2", "3"))
    ]
    source = tmp_path / "runs.csv"
    output = tmp_path / "analysis"
    write_csv(source, v2 + v3 + faster)
    summary = analyze(source, output_dir=output)
    results = read_csv(output / "device_comparison.csv")

    assert summary["totals"]["input_devices"] == 2
    assert summary["totals"]["qualifying_comparison_sessions"] == 3
    assert summary["totals"]["qualifying_comparison_devices"] == 2
    assert not summary["comparison_exclusions"]
    assert [float(row["median_runtime_seconds"]) for row in results] == [3.0, 5.0]
    assert results[1] == {
        "device_id": v2[0]["device_id"], "cpu_model": "Example CPU", "os": "Synthetic OS",
        "power_source": "mixed", "power_mode": "mixed", "qualifying_sessions": "2",
        "successful_comparison_runs": "6", "median_runtime_seconds": "5.0",
    }


@pytest.mark.parametrize(("invalid", "reason", "missing"), [
    (None, "missing_successful_repetitions", ["3"]),
    ({"repetition": "2"}, "repeated_repetitions", ["3"]),
    ({"repetition": "4"}, "unexpected_repetitions", ["3"]),
    ({"runtime_seconds": "nan"}, "missing_successful_repetitions", ["3"]),
    ({"status": "failed"}, "missing_successful_repetitions", ["3"]),
    ({"device_id": "other"}, "conflicting_device_ids", []),
])
def test_incomplete_or_conflicting_sessions_are_excluded(tmp_path, invalid, reason, missing):
    valid = baseline_runs(2)
    incomplete = baseline_runs(3)
    if invalid is None:
        incomplete.pop()
    else:
        incomplete[2].update(invalid)
    source = tmp_path / "runs.csv"
    output = tmp_path / "analysis"
    write_csv(source, valid + incomplete)
    summary = analyze(source, output_dir=output)

    assert summary["totals"]["qualifying_comparison_devices"] == 1
    assert summary["totals"]["qualifying_comparison_sessions"] == 1
    excluded, = summary["comparison_exclusions"]
    assert excluded["session_id"] == "synthetic-v3"
    assert reason in excluded["reasons"]
    assert excluded["missing_successful_repetitions"] == missing
    result, = read_csv(output / "device_comparison.csv")
    assert result["power_source"] == result["power_mode"] == "unknown"


@pytest.mark.parametrize(("field", "value"), [
    ("benchmark_version", "unrelated-benchmark"),
    ("sample_version", "different-recipe"),
    ("seed", "42"),
    ("input_type", "jpg"),
    ("input_id", "different-input"),
    ("input_sha256", "f" * 64),
    ("compression_level", "9"),
])
def test_unrelated_workloads_of_the_same_size_are_excluded(tmp_path, field, value):
    rows = [{**row, field: value} for row in baseline_runs(3)]
    source = tmp_path / "runs.csv"
    write_csv(source, rows)
    result = analyze(source, output_dir=tmp_path / "analysis")
    assert result["totals"]["qualifying_comparison_devices"] == 0
    assert "no_matching_baseline" in result["comparison_exclusions"][0]["reasons"]


def test_three_repetitions_share_one_energy_estimate(tmp_path):
    source = tmp_path / "runs.csv"
    factor = tmp_path / "factor.csv"
    output = tmp_path / "analysis"
    runs = with_batch(baseline_runs(3))
    # Same batch ID on a separate session must be treated as a separate observation.
    second_session = [
        {**row, "session_id": "another-session", "run_id": f"another-{row['run_id']}",
         "measurement_scope": "whole_device", "power_source": "ac"}
        for row in runs
    ]
    write_csv(source, runs + second_session + baseline_runs(2))
    write_factor(factor)
    summary = analyze(source, factor, output)

    assert summary["totals"]["unique_usable_energy_batches"] == 2
    assert summary["totals"]["emitted_carbon_estimates"] == 2
    assert summary["totals"]["runs_missing_energy"] == 3
    assert not summary["energy_exclusions"]
    assert summary["carbon_estimation"]["status"] == "completed"
    ac, battery = read_csv(output / "carbon_estimates.csv")
    assert battery["estimated_gco2e_per_operation"] == "0.5"
    assert battery["energy_joules_per_operation"] == "3600.0"
    assert battery["input_id"] == runs[0]["input_id"]
    assert battery["compression_level"] == "6"
    assert battery["measurement_source"] == "synthetic-meter"
    assert battery["measurement_scope"] == "collector_process_cpu"
    assert battery["factor_year"] == "2025" and battery["factor_intensity_gco2e_per_kwh"] == "500"
    assert battery["factor_country"] == "Sri Lanka" and battery["factor_unit"] == "gCO2e/kWh"
    assert battery["factor_source_filename"] == "synthetic-ember.csv"
    assert "battery charging" in battery["charging_assumption"]
    assert ac["measurement_scope"] == "whole_device" and not ac["charging_assumption"]


@pytest.mark.parametrize(("field", "change"), [
    ("energy_joules", "3601"), ("input_id", "another-workload"),
    ("measurement_scope", "whole_device"), ("measurement_source", "different-meter"),
])
def test_conflicting_energy_batch_values_are_excluded(tmp_path, field, change):
    runs = with_batch(baseline_runs(3))
    runs[1][field] = change
    source = tmp_path / "runs.csv"
    factor = tmp_path / "factor.csv"
    output = tmp_path / "analysis"
    write_csv(source, runs)
    write_factor(factor)
    summary = analyze(source, factor, output)
    assert summary["totals"]["unique_usable_energy_batches"] == 0
    assert summary["totals"]["emitted_carbon_estimates"] == 0
    excluded, = summary["energy_exclusions"]
    assert excluded["energy_batch_id"] == "shared-batch"
    assert excluded["reasons"] == ["conflicting_batch_values"]
    assert excluded["conflicting_fields"] == [field]
    assert read_csv(output / "carbon_estimates.csv") == []


@pytest.mark.parametrize("updates", [
    {"intensity": "-1"}, {"intensity": "NaN"}, {"intensity": "inf"},
    {"unit": "kgCO2e/kWh"}, {"country": "Other country"}, {"source_filename": ""},
])
def test_invalid_factor_is_reported_and_replaces_estimates(tmp_path, updates):
    source = tmp_path / "runs.csv"
    factor = tmp_path / "factor.csv"
    output = tmp_path / "analysis"
    write_csv(source, with_batch(baseline_runs(3)))
    write_factor(factor)
    analyze(source, factor, output)
    write_factor(factor, **updates)
    summary = analyze(source, factor, output)
    assert summary["carbon_estimation"]["status"] == "invalid_factor"
    assert "Carbon factor CSV" in summary["carbon_estimation"]["reason"]
    assert summary["totals"]["qualifying_comparison_devices"] == 1
    assert read_csv(output / "carbon_estimates.csv") == []


def run_cli(directory, *args):
    return subprocess.run(
        [sys.executable, "-m", "wattoptima", *map(str, args)],
        cwd=directory, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True, text=True, check=False,
    )


def test_cli_import_then_analyze_with_and_without_factor(tmp_path):
    source = tmp_path / "data" / "raw" / "benchmarks"
    source.mkdir(parents=True)
    copyfile(FIXTURES / "sample_v2.csv", source / "sample-v2.csv")
    v3 = read_csv(FIXTURES / "sample_v3.csv")
    v3[3:6] = with_batch(v3[3:6])
    write_csv(source / "sample-v3.csv", v3)
    ember = tmp_path / "ember annual.csv"
    ember.write_text(
        "Area,Year,Electricity source,Emissions intensity (gCO2e/kWh)\n"
        "Sri Lanka,2025,Total generation,500\n",
        encoding="utf-8",
    )
    imported = run_cli(tmp_path, "--carbon-file", ember, "--carbon-year", "2025")
    assert imported.returncode == 0, imported.stderr
    runs = tmp_path / "data" / "processed" / "benchmark_runs.csv"
    factor = runs.with_name("sri_lanka_carbon_factor.csv")
    overridden = tmp_path / "overridden output"

    estimated = run_cli(tmp_path, "analyze", "--runs-file", runs, "--carbon-factor-file", factor,
                        "--output-dir", overridden)
    assert estimated.returncode == 0, estimated.stderr
    estimate, = read_csv(overridden / "carbon_estimates.csv")
    assert estimate["estimated_gco2e_per_operation"] == "0.5"
    assert "2 qualifying devices, 2 qualifying sessions" in estimated.stdout

    performance_only = run_cli(tmp_path, "analyze", "--output-dir", overridden)
    assert performance_only.returncode == 0, performance_only.stderr
    assert "Carbon estimation skipped" in performance_only.stdout
    summary = json.loads((overridden / "analysis_summary.json").read_text())
    assert summary["carbon_estimation"]["status"] == "skipped"
    assert summary["totals"]["unique_usable_energy_batches"] == 1
    assert summary["totals"]["emitted_carbon_estimates"] == 0
    carbon = overridden / "carbon_estimates.csv"
    assert len(carbon.read_text().splitlines()) == 1

    missing = run_cli(tmp_path, "analyze", "--carbon-factor-file", "missing.csv")
    assert missing.returncode == 2
    assert "Could not read carbon factor csv" in missing.stderr and "missing.csv" in missing.stderr
    out = tmp_path / "data" / "analysis"
    assert len(read_csv(out / "device_comparison.csv")) == 2
    assert not read_csv(out / "carbon_estimates.csv")
