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
SYNTHETIC_PREFIX = "synthetic_"
SIMULATED_ENERGY_REASON = "simulated"


def simulated_row(row: dict[str, str]) -> bool:
    return row.get("energy_reason", "").strip().lower() == SIMULATED_ENERGY_REASON

GENERATED_BENCHMARK = {
    "benchmark_version": "zip-deflate-v1", "sample_version": "mixed-shake256-v1",
    "seed": "20260413", "compression_method": "ZIP_DEFLATED",
}
GENERATED_HASHES = {
    25_000_000: "68ed3fc9202c8cf19d16eef5fc94a29c28654ce3ea8320dee58a03283ba6fffc",
    100_000_000: "dd5eebcddd5ab83dec466695c2a346fe363b60cfe647b961b7423bc1d518f61f",
    250_000_000: "383579bd0c974e1d0801feed75d71edd5ba588bd0d83f6153d5986c66be5d617",
}
BUNDLED_INPUTS = {
    "wattoptima-txt-v1": ("txt", 480_000, "112a2045b3b8805cc009ac2b73338dac09a665be04ffa46f25321dfa203c75fa"),
    "wattoptima-csv-v1": ("csv", 313_352, "2f7d54646b3a54d6fba3f6cae93392323039ef2da97eb60831c8a64398d8da5b"),
    "wattoptima-jpeg-v1": ("jpg", 144_638, "99ecbf3825e167473d3115ee0b405a587ad7a463ce55e2c2f503079095737399"),
}


def generated_input_fields(input_bytes: int) -> dict[str, str]:
    return {
        "benchmark_group": "size_baseline", "input_type": "generated",
        "input_id": f"{GENERATED_BENCHMARK['sample_version']}:{GENERATED_BENCHMARK['seed']}:{input_bytes}",
    }


def matches_size_baseline(row: dict[str, str], input_bytes: int) -> bool:
    if input_bytes not in GENERATED_HASHES:
        return False
    if any(row.get(field) != value for field, value in GENERATED_BENCHMARK.items()):
        return False
    if row.get("input_bytes") != str(input_bytes) or row.get("compression_level") != "6":
        return False
    if row.get("input_sha256", "").lower() not in ("", GENERATED_HASHES[input_bytes]):
        return False
    expected = generated_input_fields(input_bytes)
    if row["schema_version"] == "2":
        return all(row.get(field, "") in ("", value) for field, value in expected.items())
    return row["schema_version"] == "3" and all(row.get(field) == value for field, value in expected.items())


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
    for size in GENERATED_HASHES
    for repetition in range(1, 4)
)
FILE_COMPARISONS = frozenset(
    Combination("file_level_comparison", f"{kind}:{input_id}", "ZIP_DEFLATED", level, repetition)
    for input_id, (kind, _, _) in BUNDLED_INPUTS.items()
    for level in (1, 6, 9)
    for repetition in range(1, 4)
)
EXPECTED_COMBINATIONS = {"2": BASELINE, "3": BASELINE | FILE_COMPARISONS}
