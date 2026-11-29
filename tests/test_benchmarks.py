import csv
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import pytest

from wattoptima.benchmarks import import_benchmarks

FIXTURES = Path(__file__).parent / "fixtures"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def directories(tmp_path):
    source, output = tmp_path / "incoming", tmp_path / "processed"
    source.mkdir()
    return source, output


@pytest.mark.parametrize(("version", "attempts"), [(2, 9), (3, 36)])
def test_complete_export(directories, version, attempts):
    source, output = directories
    path = source / "export.csv"
    copyfile(FIXTURES / f"sample_v{version}.csv", path)
    before = path.read_bytes()
    report = import_benchmarks(source, output)
    runs = read_csv(output / "benchmark_runs.csv")
    session, = report["sessions"]

    assert report["status"] == "ok"
    assert report["totals"]["unique_runs"] == len(runs) == attempts
    assert report["totals"]["devices"] == report["totals"]["sessions"] == 1
    assert session["schema_versions"] == [str(version)]
    assert session["coverage_complete"]
    assert session["attempts"] == session["expected_attempts"] == session["succeeded_runs"] == attempts
    assert session["energy_batches"] == 0
    assert all(run["energy_joules"] == "" for run in runs)
    assert runs[0]["cpu_model"] == "Example CPU"
    assert runs[0]["benchmark_group"] == ("size_baseline" if version == 3 else "")
    assert path.read_bytes() == before
    assert json.loads((output / "validation_report.json").read_text()) == report
    assert report["benchmark_runs_sha256"] == hashlib.sha256(
        (output / "benchmark_runs.csv").read_bytes()
    ).hexdigest()


def test_repeated_imports_and_added_files(directories):
    source, output = directories
    copyfile(FIXTURES / "sample_v2.csv", source / "b.csv")
    assert import_benchmarks(source, output)["totals"]["unique_runs"] == 9
    copyfile(FIXTURES / "sample_v3.csv", source / "c.csv")
    report = import_benchmarks(source, output)
    snapshot = {path.name: path.read_bytes() for path in output.iterdir()}
    assert report["totals"]["sessions"] == 2
    assert report["totals"]["unique_runs"] == 45
    assert import_benchmarks(source, output) == report
    assert {path.name: path.read_bytes() for path in output.iterdir()} == snapshot

    copyfile(source / "c.csv", source / "a-copy.CSV")
    with_copy = import_benchmarks(source, output)
    assert with_copy["totals"]["unique_runs"] == 45
    assert with_copy["totals"]["duplicate_rows"] == 36
    assert (output / "benchmark_runs.csv").read_bytes() == snapshot["benchmark_runs.csv"]


def test_conflicting_run_is_excluded_even_if_one_variant_is_invalid(directories):
    source, output = directories
    copyfile(FIXTURES / "sample_v2.csv", source / "a.csv")
    changed = read_csv(source / "a.csv")[0]
    changed["runtime_seconds"] = "nan"
    save_csv(source / "b.csv", [changed])
    report = import_benchmarks(source, output)
    conflict, = [entry for entry in report["issues"] if entry["code"] == "conflicting_run_id"]
    assert conflict["run_id"] == changed["run_id"]
    assert conflict["locations"] == [
        {"source_file": "a.csv", "row_number": 2},
        {"source_file": "b.csv", "row_number": 2},
    ]
    assert report["status"] == "partial"
    assert report["totals"]["conflicting_run_ids"] == 1
    assert report["totals"]["unique_runs"] == 8
    assert changed["run_id"] not in {row["run_id"] for row in read_csv(output / "benchmark_runs.csv")}


def test_same_row_count_with_missing_and_repeated_combinations(directories):
    source, output = directories
    runs = read_csv(FIXTURES / "sample_v3.csv")
    runs[-1]["repetition"] = runs[-2]["repetition"]
    save_csv(source / "duplicate-combination.csv", runs)
    report = import_benchmarks(source, output)
    session, = report["sessions"]
    assert session["attempts"] == session["expected_attempts"] == 36
    assert not session["coverage_complete"]
    missing, = session["missing_combinations"]
    repeated, = session["repeated_combinations"]
    assert missing["repetition"] == 3
    assert repeated["repetition"] == 2
    assert repeated["locations"][-1]["row_number"] == 37


def test_unexpected_combination_stays_available_to_review(directories):
    source, output = directories
    runs = read_csv(FIXTURES / "sample_v3.csv")
    runs[-1]["input_id"] = "different-jpeg"
    save_csv(source / "unexpected.csv", runs)
    report = import_benchmarks(source, output)
    session, = report["sessions"]
    unexpected, = session["unexpected_combinations"]
    assert unexpected["input"] == "jpg:different-jpeg"
    assert not session["coverage_complete"]
    assert report["totals"]["unique_runs"] == 36


def test_complete_session_can_include_failed_and_cancelled_attempts(directories):
    source, output = directories
    runs = read_csv(FIXTURES / "sample_v3.csv")
    runs[0].update(status="failed", error="Synthetic failure", runtime_seconds="", output_bytes="")
    runs[1].update(status="cancelled", runtime_seconds="", output_bytes="")
    save_csv(source / "failed.csv", runs)
    report = import_benchmarks(source, output)
    session, = report["sessions"]
    assert session["coverage_complete"]
    assert session["succeeded_runs"] == 34
    assert session["failed_runs"] == session["cancelled_runs"] == 1
    assert report["totals"]["warnings"] == 2
    assert read_csv(output / "benchmark_runs.csv")[0]["error"] == "Synthetic failure"


def test_energy_batches_count_shared_observations_once(directories):
    source, output = directories
    runs = read_csv(FIXTURES / "sample_v3.csv")
    for run in runs[:3]:
        run.update(
            energy_status="batch_estimate", energy_joules="0.333333333", energy_batch_id="batch-a",
            energy_batch_operations="3", energy_batch_joules="1",
            measurement_source="test meter", measurement_scope="process",
        )
    runs[3].update(
        energy_status="batch_estimate", energy_joules="3", energy_batch_id="batch-b",
        energy_batch_operations="3", energy_batch_joules="6",
    )
    save_csv(source / "energy.csv", runs)
    report = import_benchmarks(source, output)
    assert report["sessions"][0]["energy_batches"] == 2
    mismatch, = [entry for entry in report["issues"] if entry["code"] == "energy_batch_mismatch"]
    assert mismatch["row_number"] == 5
    assert mismatch["expected_energy_joules"] == 2
    output_runs = read_csv(output / "benchmark_runs.csv")
    assert len(output_runs) == 36
    assert output_runs[0]["measurement_source"] == "test meter"
    assert output_runs[0]["measurement_scope"] == "process"
    assert output_runs[0]["energy_batch_id"] == "batch-a"
    assert output_runs[4]["energy_joules"] == ""
    assert float(output_runs[4]["runtime_seconds"]) > 0


@pytest.mark.parametrize(("field", "value"), [
    ("device_id", " "), ("session_id", ""), ("run_id", ""), ("runtime_seconds", "inf"),
    ("runtime_seconds", "0"), ("input_bytes", "25000000.0"), ("output_bytes", "-1"),
])
def test_invalid_required_data_has_a_source_location(directories, field, value):
    source, output = directories
    runs = read_csv(FIXTURES / "sample_v2.csv")
    runs[0][field] = value
    save_csv(source / "invalid.csv", runs)
    report = import_benchmarks(source, output)
    error, = [entry for entry in report["issues"] if entry["code"] == "invalid_row"]
    assert error["row_number"] == 2
    assert error["source_file"] == "invalid.csv"
    assert field in error["columns"]
    assert report["status"] == "partial"
    assert report["totals"]["unique_runs"] == 8


def test_invalid_files_are_reported_without_losing_valid_files(directories):
    source, output = directories
    copyfile(FIXTURES / "sample_v2.csv", source / "valid.csv")
    (source / "missing.csv").write_text("run_id,session_id\nsample,sample\n")
    (source / "malformed.csv").write_text((source / "valid.csv").read_text() + '"unfinished\n')
    rows = read_csv(source / "valid.csv")
    rows[0].update(schema_version="99", run_id="unsupported", session_id="unsupported-session")
    save_csv(source / "unsupported.csv", rows[:1])
    report = import_benchmarks(source, output)
    assert report["status"] == "partial"
    assert report["totals"]["unique_runs"] == 9
    assert report["totals"]["sessions"] == 1
    by_code = {entry["code"]: entry for entry in report["issues"]}
    assert by_code["missing_columns"]["source_file"] == "missing.csv"
    assert by_code["unreadable_csv"]["row_number"] == 11
    assert by_code["unsupported_schema_version"]["schema_version"] == "99"
    assert by_code["unsupported_schema_version"]["source_file"] == "unsupported.csv"


def test_blocked_publish_keeps_previous_csv_intact(directories):
    source, output = directories
    copyfile(FIXTURES / "sample_v2.csv", source / "v2.csv")
    import_benchmarks(source, output)
    previous = (output / "benchmark_runs.csv").read_bytes()
    report_path = output / "validation_report.json"
    report_path.unlink()
    report_path.mkdir()
    copyfile(FIXTURES / "sample_v3.csv", source / "v3.csv")
    with pytest.raises(IsADirectoryError):
        import_benchmarks(source, output)
    assert (output / "benchmark_runs.csv").read_bytes() == previous
    assert sorted(path.name for path in output.iterdir()) == ["benchmark_runs.csv", "validation_report.json"]
