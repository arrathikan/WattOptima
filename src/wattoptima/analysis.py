"""Compare the collector's size baseline and estimate per-operation emissions."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import median, median_high, median_low
from tempfile import TemporaryDirectory

from .benchmark_schema import IDENTIFIERS
from .benchmarks import DEFAULT_OUTPUT_DIR as PROCESSED_DIR
from .benchmarks import RUNS_FILENAME, positive_int, valid_float
from .carbon import COUNTRY, FACTOR_FIELDS, UNIT

DEFAULT_RUNS_FILE = PROCESSED_DIR / RUNS_FILENAME
DEFAULT_ANALYSIS_DIR = Path("data/analysis")
COMPARISON_FILENAME = "device_comparison.csv"
ESTIMATES_FILENAME = "carbon_estimates.csv"
SUMMARY_FILENAME = "analysis_summary.json"

# The same deterministic 100 MB sample recipe is used by collector v2 and v3.
BASELINE = {
    "benchmark_version": "zip-deflate-v1", "sample_version": "mixed-shake256-v1",
    "seed": "20260413", "input_bytes": "100000000", "compression_method": "ZIP_DEFLATED",
    "compression_level": "6",
}
BASELINE_INPUT_ID = "mixed-shake256-v1:20260413:100000000"
BASELINE_SHA256 = "dd5eebcddd5ab83dec466695c2a346fe363b60cfe647b961b7423bc1d518f61f"
BASELINE_INPUT_FIELDS = {
    "benchmark_group": "size_baseline", "input_type": "generated", "input_id": BASELINE_INPUT_ID,
}
REPETITIONS = {"1", "2", "3"}
RUN_FIELDS = (*IDENTIFIERS, *BASELINE, "schema_version", "repetition", "status", "runtime_seconds")
WORKLOAD_FIELDS = (*BASELINE, "benchmark_group", "input_id", "input_type", "input_sha256")
MEASUREMENT_FIELDS = ("measurement_source", "measurement_scope")
COMPARISON_FIELDS = (
    "device_id", "cpu_model", "os", "power_source", "power_mode",
    "qualifying_sessions", "successful_comparison_runs", "median_runtime_seconds",
)
ESTIMATE_FIELDS = (
    "device_id", "session_id", "energy_batch_id", *WORKLOAD_FIELDS,
    *MEASUREMENT_FIELDS, "power_source", "power_mode", "energy_joules_per_operation",
    "factor_country", "factor_year", "factor_intensity_gco2e_per_kwh", "factor_unit",
    "factor_source_filename", "estimated_gco2e_per_operation", "estimate_basis", "charging_assumption",
)


def read_table(path: Path, required: tuple[str, ...], label: str) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source, strict=True)
            columns = reader.fieldnames or []
            if missing := sorted(set(required).difference(columns)):
                raise ValueError(f"{label} {path.name} is missing columns: {', '.join(missing)}.")
            if len(columns) != len(set(columns)):
                raise ValueError(f"{label} {path.name} has repeated column names.")
            rows = []
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{label} {path.name} has a malformed row at line {reader.line_num}.")
                rows.append(row)
            return rows
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ValueError(f"Could not read {label.lower()} {path}: {exc}") from exc


def read_factor(path: Path) -> dict[str, str]:
    rows = read_table(path, FACTOR_FIELDS, "Carbon factor CSV")
    if len(rows) != 1:
        raise ValueError(f"Carbon factor CSV {path.name} must contain exactly one data row.")
    row = {field: rows[0][field].strip() for field in FACTOR_FIELDS}
    if row["country"] != COUNTRY or row["unit"] != UNIT:
        raise ValueError(f"Carbon factor CSV {path.name} must specify {COUNTRY} and {UNIT}.")
    if len(row["year"]) != 4 or not positive_int(row["year"]) or not row["source_filename"]:
        raise ValueError(f"Carbon factor CSV {path.name} needs a four-digit year and source filename.")
    if not valid_float(row["intensity"]):
        raise ValueError(f"Carbon factor CSV {path.name} needs a finite, nonnegative intensity.")
    return row


def recorded_value(rows: list[dict[str, str]], field: str) -> str:
    values = {row.get(field, "").strip() or "unknown" for row in rows}
    return values.pop() if len(values) == 1 else "mixed"


def matches_baseline(row: dict[str, str]) -> bool:
    if any(row.get(field) != expected for field, expected in BASELINE.items()):
        return False
    if row.get("input_sha256", "").lower() not in ("", BASELINE_SHA256):
        return False
    if row["schema_version"] == "2":
        # The v2 exporter omits the v3 input fields.
        return all(row.get(field, "") in ("", value) for field, value in BASELINE_INPUT_FIELDS.items())
    return row["schema_version"] == "3" and all(
        row.get(field) == value for field, value in BASELINE_INPUT_FIELDS.items()
    )


def compare_devices(sessions: dict[str, list[dict]]) -> tuple[list[dict], list[dict]]:
    qualifying = defaultdict(list)
    exclusions = []
    for session_id, rows in sorted(sessions.items()):
        baseline_runs = [row for row in rows if matches_baseline(row)]
        successful = [
            row for row in baseline_runs
            if row["status"] == "succeeded" and valid_float(row["runtime_seconds"], positive=True)
        ]
        devices = sorted({row["device_id"] for row in rows})
        attempts = Counter(row["repetition"] for row in baseline_runs)
        missing = sorted(REPETITIONS - {row["repetition"] for row in successful})
        repeated = sorted(rep for rep, count in attempts.items() if count > 1)
        unexpected = sorted(attempts.keys() - REPETITIONS)
        reasons = [
            reason for condition, reason in (
                (len(devices) != 1, "conflicting_device_ids"),
                (len({row["schema_version"] for row in rows}) != 1, "conflicting_schema_versions"),
                (not baseline_runs, "no_matching_baseline"),
                (missing, "missing_successful_repetitions"),
                (repeated, "repeated_repetitions"),
                (unexpected, "unexpected_repetitions"),
                (len({row["run_id"] for row in baseline_runs}) != len(baseline_runs), "repeated_run_ids"),
            )
            if condition
        ]
        if reasons:
            exclusions.append({
                "session_id": session_id, "device_ids": devices, "reasons": reasons,
                "missing_successful_repetitions": missing, "repeated_repetitions": repeated,
                "unexpected_repetitions": unexpected,
            })
        else:
            qualifying[devices[0]].append(successful)

    comparison = []
    for device_id, device_sessions in qualifying.items():
        session_medians = [
            median(float(row["runtime_seconds"]) for row in runs) for runs in device_sessions
        ]
        low = median_low(session_medians)
        # Average the middle values without adding two potentially large floats.
        device_median = low + (median_high(session_medians) - low) / 2
        runs = [row for session in device_sessions for row in session]
        comparison.append({
            "device_id": device_id, "cpu_model": recorded_value(runs, "cpu_model"),
            "os": recorded_value(runs, "os"), "power_source": recorded_value(runs, "power_source"),
            "power_mode": recorded_value(runs, "power_mode"), "qualifying_sessions": len(device_sessions),
            "successful_comparison_runs": len(runs), "median_runtime_seconds": device_median,
        })
    comparison.sort(key=lambda row: (row["median_runtime_seconds"], row["device_id"]))
    return comparison, exclusions


def usable_batches(rows: list[dict]) -> tuple[list[tuple[list[dict], float]], list[dict], int]:
    batches = defaultdict(list)
    exclusions = []
    missing_energy = 0
    for row in rows:
        batch_id = row.get("energy_batch_id", "").strip()
        missing_energy += not row.get("energy_joules", "").strip()
        if batch_id:
            batches[row["device_id"], row["session_id"], batch_id].append(row)
        elif row.get("energy_status") == "batch_estimate" or row.get("energy_joules", "").strip():
            exclusions.append({
                "device_id": row["device_id"], "session_id": row["session_id"], "run_id": row["run_id"],
                "reasons": ["missing_batch_id" if row.get("energy_status") == "batch_estimate"
                            else "unsupported_energy_status"],
            })

    usable = []
    for (device_id, session_id, batch_id), batch in sorted(batches.items()):
        disagreements = [
            field for field in (*WORKLOAD_FIELDS, *MEASUREMENT_FIELDS)
            if len({row.get(field, "") for row in batch}) > 1
        ]
        energy_values = [row.get("energy_joules", "") for row in batch]
        valid_energy = all(valid_float(value) for value in energy_values)
        if valid_energy and len({float(value) for value in energy_values}) > 1:
            disagreements.append("energy_joules")
        reasons = [
            reason for condition, reason in (
                (any(row.get("energy_status") != "batch_estimate" for row in batch), "invalid_energy_status"),
                (any(row["status"] != "succeeded" for row in batch), "unsuccessful_run"),
                (not valid_energy, "missing_or_invalid_energy_joules"),
                (any(not row.get(field, "").strip() for row in batch for field in MEASUREMENT_FIELDS),
                 "missing_measurement_provenance"),
                (disagreements, "conflicting_batch_values"),
            )
            if condition
        ]
        if reasons:
            exclusions.append({
                "device_id": device_id, "session_id": session_id, "energy_batch_id": batch_id,
                "reasons": reasons, "conflicting_fields": disagreements,
            })
        else:
            usable.append((batch, float(energy_values[0])))
    return usable, exclusions, missing_energy


def estimate_carbon(batches: list[tuple[list[dict], float]], factor: dict[str, str]) -> tuple[list[dict], list[dict]]:
    estimates = []
    exclusions = []
    intensity = float(factor["intensity"])
    for batch, energy in batches:
        first = batch[0]
        identity = {field: first[field] for field in ("device_id", "session_id")}
        identity["energy_batch_id"] = first["energy_batch_id"].strip()
        estimate = energy / 3_600_000 * intensity
        if not isfinite(estimate):
            exclusions.append({**identity, "reasons": ["nonfinite_carbon_estimate"]})
            continue
        power_source = recorded_value(batch, "power_source")
        charging = any(row.get("power_source", "").strip().lower() == "battery" for row in batch)
        estimates.append({
            **identity, **{field: first.get(field, "") for field in (*WORKLOAD_FIELDS, *MEASUREMENT_FIELDS)},
            "power_source": power_source, "power_mode": recorded_value(batch, "power_mode"),
            "energy_joules_per_operation": energy, "factor_country": factor["country"],
            "factor_year": factor["year"], "factor_intensity_gco2e_per_kwh": factor["intensity"],
            "factor_unit": factor["unit"], "factor_source_filename": factor["source_filename"],
            "estimated_gco2e_per_operation": estimate,
            "estimate_basis": "Sri Lanka annual grid emissions intensity",
            "charging_assumption": "Sri Lanka annual grid factor assumed for battery charging" if charging else "",
        })
    return estimates, exclusions


def write_analysis(output: Path, comparison: list[dict], estimates: list[dict], summary: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wattoptima-analysis-", dir=output) as staging:
        temporary = Path(staging)
        for filename, fields, rows in (
            (COMPARISON_FILENAME, COMPARISON_FIELDS, comparison), (ESTIMATES_FILENAME, ESTIMATE_FIELDS, estimates),
        ):
            with (temporary / filename).open("w", encoding="utf-8", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        with (temporary / SUMMARY_FILENAME).open("w", encoding="utf-8") as target:
            json.dump(summary, target, ensure_ascii=False, indent=2)
            target.write("\n")
        for filename in (COMPARISON_FILENAME, ESTIMATES_FILENAME, SUMMARY_FILENAME):
            if (output / filename).is_dir():
                raise IsADirectoryError(f"Analysis output path is a directory: {output / filename}")
        for filename in (ESTIMATES_FILENAME, COMPARISON_FILENAME, SUMMARY_FILENAME):
            (temporary / filename).replace(output / filename)


def analyze(
    runs_file: str | Path = DEFAULT_RUNS_FILE,
    carbon_factor_file: str | Path | None = None,
    output_dir: str | Path = DEFAULT_ANALYSIS_DIR,
) -> dict:
    """Analyze Step 1 outputs and return the summary written to disk."""
    runs_path = Path(runs_file).expanduser().resolve()
    factor_path = Path(carbon_factor_file).expanduser().resolve() if carbon_factor_file is not None else None
    output = Path(output_dir).expanduser().resolve()
    if {runs_path, factor_path}.intersection(output / name for name in (
        COMPARISON_FILENAME, ESTIMATES_FILENAME, SUMMARY_FILENAME,
    )):
        raise ValueError("Analysis inputs must be separate from the generated output files.")
    rows = read_table(runs_path, RUN_FIELDS, "Benchmark runs CSV")
    sessions = defaultdict(list)
    for row in rows:
        if any(not row[field].strip() for field in IDENTIFIERS):
            raise ValueError(f"Benchmark runs CSV {runs_path.name} contains a missing device, session, or run ID.")
        sessions[row["session_id"]].append(row)
    comparison, comparison_exclusions = compare_devices(sessions)
    batches, energy_exclusions, missing_energy = usable_batches(rows)
    carbon = {"status": "skipped", "reason": "No carbon factor file supplied."}
    estimates, carbon_exclusions = [], []
    if factor_path is not None:
        try:
            factor = read_factor(factor_path)
        except ValueError as exc:
            carbon = {"status": "invalid_factor", "reason": str(exc)}
        else:
            carbon = {"status": "completed", "factor": factor, "factor_file": factor_path.name}
            estimates, carbon_exclusions = estimate_carbon(batches, factor)

    summary = {
        "runs_file": runs_path.name,
        "comparison_workload": {**BASELINE, **BASELINE_INPUT_FIELDS, "input_sha256": BASELINE_SHA256},
        "comparison_interpretation": "Observed benchmark performance under the recorded conditions.",
        "totals": {
            "input_runs": len(rows), "input_devices": len({row["device_id"] for row in rows}),
            "input_sessions": len(sessions), "qualifying_comparison_devices": len(comparison),
            "qualifying_comparison_sessions": sum(row["qualifying_sessions"] for row in comparison),
            "successful_comparison_runs": sum(row["successful_comparison_runs"] for row in comparison),
            "runs_missing_energy": missing_energy, "unique_usable_energy_batches": len(batches),
            "emitted_carbon_estimates": len(estimates),
        },
        "carbon_estimation": carbon,
        "comparison_exclusions": comparison_exclusions,
        "energy_exclusions": energy_exclusions,
        "carbon_exclusions": carbon_exclusions,
    }
    write_analysis(output, comparison, estimates, summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m wattoptima analyze",
        description="Compare observed benchmark performance and optionally estimate emissions.",
    )
    parser.add_argument("--runs-file", type=Path, default=DEFAULT_RUNS_FILE,
                        help="Step 1 benchmark runs CSV (default: %(default)s)")
    parser.add_argument("--carbon-factor-file", type=Path, help="optional Step 1 Sri Lanka carbon factor CSV")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ANALYSIS_DIR,
                        help="folder for analysis outputs (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        summary = analyze(args.runs_file, args.carbon_factor_file, args.output_dir)
    except (OSError, ValueError) as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        return 2
    counts = summary["totals"]
    print(
        f"Analysis results: {counts['qualifying_comparison_devices']} qualifying devices, "
        f"{counts['qualifying_comparison_sessions']} qualifying sessions, "
        f"{counts['emitted_carbon_estimates']} carbon estimates. "
        f"Summary: {args.output_dir / SUMMARY_FILENAME}"
    )
    carbon = summary["carbon_estimation"]
    if carbon["status"] == "invalid_factor":
        print(f"Carbon estimation failed: {carbon['reason']}", file=sys.stderr)
        return 2
    if carbon["status"] == "skipped":
        print(f"Carbon estimation skipped. {carbon['reason']}")
    return 0
