"""CSV fields and coverage for the collector's v2 and v3 sessions."""

from typing import NamedTuple

CSV_FIELDS = (
    "schema_version", "benchmark_version", "run_id", "started_at_utc", "sample_version",
    "seed", "input_bytes", "compression_method", "compression_level", "runtime_seconds",
    "output_bytes", "status", "session_id", "repetition", "process_cpu_seconds",
    "device_id", "os", "cpu_architecture", "cpu_model", "logical_core_count",
    "total_ram_bytes", "python_version", "zlib_runtime_version", "benchmark_group",
    "input_id", "input_type", "input_sha256", "power_source", "power_mode", "error",
    "energy_joules", "energy_status", "energy_reason", "measurement_source",
    "measurement_scope", "energy_batch_id", "energy_batch_seconds",
    "energy_batch_operations", "energy_batch_joules",
)
IDENTIFIERS = ("device_id", "session_id", "run_id")
REQUIRED_COLUMNS = frozenset((
    *IDENTIFIERS, "schema_version", "input_bytes", "compression_method",
    "compression_level", "runtime_seconds", "output_bytes", "repetition", "status",
))
V3_COLUMNS = ("benchmark_group", "input_id", "input_type")
STATUSES = ("succeeded", "failed", "cancelled")


class Combination(NamedTuple):
    benchmark_group: str
    input: str
    compression_method: str
    compression_level: int
    repetition: int


def combination(values: dict[str, str]) -> Combination:
    group = values.get("benchmark_group", "") if values["schema_version"] == "3" else "size_baseline"
    if group == "size_baseline" and (
        values["schema_version"] == "2" or values["input_type"] == "generated"
    ):
        input_label = str(int(values["input_bytes"]))
    else:
        input_label = f"{values['input_type']}:{values['input_id']}"
    return Combination(
        group, input_label, values["compression_method"],
        int(values["compression_level"]), int(values["repetition"]),
    )


BASELINE = frozenset(
    Combination("size_baseline", str(size), "ZIP_DEFLATED", 6, repetition)
    for size in (25_000_000, 100_000_000, 250_000_000)
    for repetition in range(1, 4)
)
FILE_COMPARISONS = frozenset(
    Combination("file_level_comparison", input_label, "ZIP_DEFLATED", level, repetition)
    for input_label in ("txt:wattoptima-txt-v1", "csv:wattoptima-csv-v1", "jpg:wattoptima-jpeg-v1")
    for level in (1, 6, 9)
    for repetition in range(1, 4)
)
EXPECTED_COMBINATIONS = {"2": BASELINE, "3": BASELINE | FILE_COMPARISONS}
