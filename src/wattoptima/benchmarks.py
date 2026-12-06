"""Import local collector CSVs and publish a combined dataset and validation report."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from math import isclose, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from .benchmark_schema import (
    CSV_FIELDS,
    EXPECTED_COMBINATIONS,
    IDENTIFIERS,
    REQUIRED_COLUMNS,
    STATUSES,
    SYNTHETIC_PREFIX,
    V3_COLUMNS,
    Combination,
    combination,
    simulated_row,
)

RUNS_FILENAME = "benchmark_runs.csv"
REPORT_FILENAME = "validation_report.json"
DEFAULT_BENCHMARK_DIR = Path("data/raw/benchmarks")
LOCAL_BENCHMARK_DIR = Path("~/Desktop/WattOptima/WattOptima-Benchmark-Results")
DEFAULT_OUTPUT_DIR = Path("data/processed")


@dataclass(frozen=True)
class Row:
    values: dict[str, str]
    filename: str
    number: int

    def location(self) -> dict:
        return {"source_file": self.filename, "row_number": self.number}


def issue(issues: list[dict], code: str, message: str, **details) -> None:
    issues.append({"severity": "error", "code": code, "message": message, **details})


def read_rows(path: Path, issues: list[dict]) -> tuple[list[Row], int]:
    rows = []
    rows_read = 0
    line = 1
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source, strict=True)
            columns = next(reader, [])
            if len(columns) != len(set(columns)) or "" in columns:
                issue(issues, "invalid_header", "Header has blank or repeated column names.",
                      source_file=path.name, row_number=1)
                return [], 0
            missing = sorted(REQUIRED_COLUMNS.difference(columns))
            if missing:
                issue(issues, "missing_columns", "Required collector columns are missing.",
                      source_file=path.name, row_number=1, columns=missing)
                return [], 0
            while True:
                line = reader.line_num + 1
                fields = next(reader, None)
                if fields is None:
                    break
                if not fields:
                    continue
                rows_read += 1
                if len(fields) != len(columns) or any("\0" in value for value in fields):
                    issue(issues, "malformed_row", "Row must match the header and contain no NUL bytes.",
                          source_file=path.name, row_number=line)
                    continue
                values = dict(zip(columns, fields))
                for name in IDENTIFIERS:
                    values[name] = values[name].strip()
                rows.append(Row(values, path.name, line))
    except (OSError, UnicodeError, csv.Error) as exc:
        issue(issues, "unreadable_csv", f"Could not read the CSV: {exc}",
              source_file=path.name, row_number=line)
        return [], rows_read
    if not rows_read:
        issue(issues, "empty_csv", "The CSV contains a header but no benchmark rows.",
              source_file=path.name)
    return rows, rows_read


def positive_int(value: str) -> bool:
    try:
        return value.isascii() and value.isdecimal() and int(value) > 0
    except ValueError:
        return False


def valid_float(value: str, *, positive: bool = False) -> bool:
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return False
    return isfinite(number) and (number > 0 if positive else number >= 0)


def validate_row(row: Row, issues: list[dict]) -> bool:
    values = row.values
    location = row.location()
    version = values["schema_version"]
    if version not in EXPECTED_COMBINATIONS:
        issue(issues, "unsupported_schema_version", "Use a collector export with schema version 2 or 3.",
              **location, schema_version=version)
        return False
    if version == "3":
        missing = [name for name in V3_COLUMNS if name not in values]
        if missing:
            issue(issues, "missing_columns", "Required schema v3 columns are missing.",
                  **location, columns=missing)
            return False
    required = (*IDENTIFIERS, "compression_method", *(V3_COLUMNS if version == "3" else ()))
    invalid = [name for name in required if not values[name].strip()]
    invalid.extend(
        name for name in ("input_bytes", "compression_level", "repetition")
        if not positive_int(values[name])
    )
    status = values["status"]
    if status not in STATUSES:
        invalid.append("status")
    if status == "succeeded":
        if not valid_float(values["runtime_seconds"], positive=True):
            invalid.append("runtime_seconds")
        if not positive_int(values["output_bytes"]):
            invalid.append("output_bytes")
    if invalid:
        issue(issues, "invalid_row", "Check the identifiers, status, and required measurements.",
              **location, columns=invalid)
        return False
    if status != "succeeded":
        issue(issues, "unsuccessful_attempt", values.get("error") or f"Attempt {status}.",
              **location, severity="warning", run_id=values["run_id"], status=status)
        if values["output_bytes"] and not positive_int(values["output_bytes"]):
            issue(issues, "invalid_optional_measurement", "Output bytes must be a positive integer when supplied.",
                  **location, columns=["output_bytes"])
    optional = []
    for name in ("process_cpu_seconds", "energy_joules", "energy_batch_seconds", "energy_batch_joules"):
        if values.get(name) and not valid_float(values[name]):
            optional.append(name)
    for name in ("total_ram_bytes", "energy_batch_operations"):
        if values.get(name) and not positive_int(values[name]):
            optional.append(name)
    if optional:
        issue(issues, "invalid_optional_measurement", "Check the supplied optional measurements.",
              **location, columns=optional)
    energy_fields = ("energy_joules", "energy_batch_joules", "energy_batch_operations")
    if not set(optional).intersection(energy_fields) and all(values.get(name) for name in energy_fields):
        expected = float(Decimal(values["energy_batch_joules"]) / int(values["energy_batch_operations"]))
        if not isclose(float(values["energy_joules"]), expected, rel_tol=1e-6):
            issue(issues, "energy_batch_mismatch",
                  "energy_joules must equal energy_batch_joules divided by energy_batch_operations.",
                  **location, run_id=values["run_id"], expected_energy_joules=expected)
    return True


def select_runs(rows: list[Row], issues: list[dict]) -> tuple[list[Row], int, int]:
    by_run = defaultdict(list)
    for row in rows:
        by_run[row.values["run_id"]].append(row)

    imported = []
    duplicates = conflicts = 0
    for run_id, group in sorted(by_run.items()):
        if not run_id:
            for row in group:
                validate_row(row, issues)
            continue
        # Absent optional columns and explicitly empty cells represent the same missing value.
        variants = {}
        for row in group:
            key = frozenset((name, value) for name, value in row.values.items() if value != "")
            variants.setdefault(key, row)
        if len(variants) > 1:
            conflicts += 1
            issue(issues, "conflicting_run_id", "Run excluded because its records disagree.",
                  run_id=run_id, locations=[row.location() for row in group])
            for row in variants.values():
                validate_row(row, issues)
            continue
        duplicates += len(group) - 1
        row = group[0]
        if validate_row(row, issues):
            imported.append(row)
    return imported, duplicates, conflicts


def session_report(session_id: str, observed: list[Row], runs: list[Row], issues: list[dict]) -> dict:
    device_ids = sorted({row.values["device_id"] for row in observed if row.values["device_id"]})
    versions = sorted({row.values["schema_version"] for row in observed})
    filenames = sorted({row.filename for row in observed})
    expected = EXPECTED_COMBINATIONS.get(versions[0]) if len(versions) == 1 else None
    status_counts = Counter(row.values["status"] for row in runs)
    by_combination: dict[Combination, list[Row]] = defaultdict(list)
    for row in runs:
        by_combination[combination(row.values)].append(row)
    missing = sorted(expected.difference(by_combination)) if expected is not None else []
    unexpected = sorted(by_combination.keys() - expected) if expected is not None else []
    repeated = sorted(key for key, rows in by_combination.items() if len(rows) > 1)
    complete = (
        expected is not None and len(device_ids) == 1 and len(runs) == len(expected)
        and not (missing or unexpected or repeated)
    )
    if not complete:
        issue(issues, "invalid_session_coverage",
              "Check the device and schema, and review missing, repeated, or unexpected combinations.",
              session_id=session_id, source_files=filenames)
    return {
        "session_id": session_id, "device_ids": device_ids, "schema_versions": versions,
        "source_files": filenames, "attempts": len(runs),
        "expected_attempts": len(expected) if expected is not None else None,
        "coverage_complete": complete,
        "succeeded_runs": status_counts["succeeded"], "failed_runs": status_counts["failed"],
        "cancelled_runs": status_counts["cancelled"],
        "energy_batches": len({row.values["energy_batch_id"].strip() for row in runs
                               if row.values.get("energy_batch_id", "").strip()}),
        "missing_combinations": [key._asdict() for key in missing],
        "repeated_combinations": [
            {**key._asdict(), "locations": [row.location() for row in by_combination[key]]}
            for key in repeated
        ],
        "unexpected_combinations": [
            {**key._asdict(), "locations": [row.location() for row in by_combination[key]]}
            for key in unexpected
        ],
    }


def write_outputs(output_dir: Path, runs: list[Row], report: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    extensions = sorted({field for row in runs for field in row.values}.difference(CSV_FIELDS))
    with TemporaryDirectory(prefix=".wattoptima-", dir=output_dir) as staging:
        temporary = Path(staging)
        staged_csv = temporary / RUNS_FILENAME
        staged_report = temporary / REPORT_FILENAME
        with staged_csv.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=(*CSV_FIELDS, *extensions), lineterminator="\n")
            writer.writeheader()
            writer.writerows(run.values for run in runs)
        with staged_csv.open("rb") as output:
            report["benchmark_runs_sha256"] = hashlib.file_digest(output, "sha256").hexdigest()
        with staged_report.open("w", encoding="utf-8") as output:
            json.dump(report, output, ensure_ascii=False, indent=2)
            output.write("\n")
        for filename in (RUNS_FILENAME, REPORT_FILENAME):
            if (output_dir / filename).is_dir():
                raise IsADirectoryError(f"Output path is a directory: {output_dir / filename}")
        # The report is the completion record and identifies the exact CSV it describes.
        staged_csv.replace(output_dir / RUNS_FILENAME)
        staged_report.replace(output_dir / REPORT_FILENAME)


def import_benchmarks(
    benchmark_dir: str | Path = DEFAULT_BENCHMARK_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    excluded_file: Path | None = None,
) -> dict:
    """Import top-level CSVs in stable order and return the written validation report."""
    source = Path(benchmark_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if source == destination:
        raise ValueError("Benchmark and output directories must be different.")
    if not source.is_dir():
        raise NotADirectoryError(f"Benchmark directory does not exist or is not a directory: {source}")
    excluded = excluded_file.expanduser().resolve() if excluded_file is not None else None
    csv_paths = sorted(
        path for path in source.iterdir()
        if path.suffix.lower() == ".csv" and path.is_file() and path.resolve() != excluded
    )
    paths = [path for path in csv_paths if not path.name.lower().startswith((SYNTHETIC_PREFIX, "mock_laptop_"))]
    issues: list[dict] = []
    if not paths:
        issue(issues, "no_csv_files", "Place collector CSV files in the benchmark directory.")
    rows = []
    rows_read = skipped_simulated_rows = 0
    for path in paths:
        file_rows, file_count = read_rows(path, issues)
        measured = [row for row in file_rows if not simulated_row(row.values)]
        rows.extend(measured)
        skipped_simulated_rows += len(file_rows) - len(measured)
        rows_read += file_count
    imported, duplicates, conflicts = select_runs(rows, issues)
    observed_sessions = defaultdict(list)
    imported_sessions = defaultdict(list)
    for row in rows:
        if row.values["session_id"]:
            observed_sessions[row.values["session_id"]].append(row)
    for row in imported:
        imported_sessions[row.values["session_id"]].append(row)
    sessions = [
        session_report(session_id, observed_sessions[session_id], imported_sessions.get(session_id, []), issues)
        for session_id in sorted(observed_sessions)
    ]
    errors = sum(entry["severity"] == "error" for entry in issues)
    status_counts = Counter(row.values["status"] for row in imported)
    report = {
        "status": ("partial" if errors else "ok") if imported else "failed",
        "totals": {
            "files_scanned": len(paths), "rows_read": rows_read,
            "skipped_simulated_files": len(csv_paths) - len(paths), "skipped_simulated_rows": skipped_simulated_rows,
            "devices": len({row.values["device_id"] for row in imported}),
            "sessions": len(imported_sessions),
            "unique_runs": len(imported), "duplicate_rows": duplicates,
            "conflicting_run_ids": conflicts,
            "succeeded_runs": status_counts["succeeded"], "failed_runs": status_counts["failed"],
            "cancelled_runs": status_counts["cancelled"], "errors": errors,
            "warnings": len(issues) - errors,
        },
        "sessions": sessions,
        "issues": issues,
    }
    write_outputs(destination, imported, report)
    return report
