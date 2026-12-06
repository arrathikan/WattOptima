"""Build leakage-safe runtime examples from the processed benchmark export."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from math import isfinite, log, nan
from statistics import median_low, median_high

from .benchmark_schema import (
    BUNDLED_INPUTS, FILE_COMPARISONS, Combination, generated_input_fields, matches_size_baseline, simulated_row,
)
from .benchmarks import positive_int, valid_float

NUMERIC_HARDWARE = ("logical_core_count", "total_ram_bytes")
CATEGORICAL_HARDWARE = ("cpu_model", "cpu_architecture", "os", "power_source", "power_mode")
HARDWARE_FIELDS = (*NUMERIC_HARDWARE, *CATEGORICAL_HARDWARE)
NUMERIC_FEATURES = ("input_bytes", "compression_level", *NUMERIC_HARDWARE)
CATEGORICAL_FEATURES = ("input_type", *CATEGORICAL_HARDWARE)
FEATURE_UNITS = {"input_bytes": "bytes", "compression_level": "level", "logical_core_count": "cores",
                 "total_ram_bytes": "bytes"}
EXPECTED_REPETITIONS = {1, 2, 3}


@dataclass(frozen=True, order=True)
class Workload:
    benchmark_group: str
    benchmark_version: str
    sample_version: str
    seed: str
    input_id: str
    input_type: str
    input_bytes: int
    compression_method: str
    compression_level: int

    @property
    def key(self) -> tuple[str, int]:
        return self.input_id, self.compression_level


@dataclass(frozen=True)
class RuntimeExample:
    device_id: str
    session_id: str
    workload: Workload
    hardware: dict
    repetition_count: int
    runtime_seconds: float


def identify_workload(row: dict[str, str]) -> Workload | None:
    if not positive_int(row["input_bytes"]) or not positive_int(row["compression_level"]):
        return None
    size, level = int(row["input_bytes"]), int(row["compression_level"])
    if matches_size_baseline(row, size):
        identity = generated_input_fields(size)
    else:
        input_id = row.get("input_id", "")
        if row["schema_version"] != "3" or input_id not in BUNDLED_INPUTS:
            return None
        kind, expected_size, digest = BUNDLED_INPUTS[input_id]
        combination = Combination(
            row.get("benchmark_group", ""), f"{row.get('input_type', '')}:{input_id}",
            row["compression_method"], level, 1,
        )
        if (
            combination not in FILE_COMPARISONS or size != expected_size
            or row["benchmark_version"] != "zip-file-deflate-v1"
            or row["sample_version"] != "bundled-inputs-v1" or row["seed"]
            or row.get("input_sha256", "").lower() not in ("", digest)
        ):
            return None
        identity = {"benchmark_group": combination.benchmark_group, "input_id": input_id, "input_type": kind}
    return Workload(
        **identity, benchmark_version=row["benchmark_version"], sample_version=row["sample_version"],
        seed=row["seed"], input_bytes=size, compression_method=row["compression_method"], compression_level=level,
    )


def category(value: str) -> str | None:
    value = value.strip()
    return value if value and value.lower() != "unknown" else None


def numeric_hardware(value: str) -> int | None:
    return int(value) if positive_int(value) and valid_float(value, positive=True) else None


def hardware_from_runs(rows: list[dict[str, str]]) -> tuple[dict, list[str]]:
    hardware = {}
    conflicts = []
    for field in HARDWARE_FIELDS:
        parse = numeric_hardware if field in NUMERIC_HARDWARE else category
        values = {parse(row.get(field, "")) for row in rows} - {None}
        hardware[field] = next(iter(values)) if len(values) == 1 else None
        if len(values) > 1:
            conflicts.append(field)
    return hardware, conflicts


def runtime_median(values: list[float]) -> float:
    low = median_low(values)
    return low + (median_high(values) - low) / 2


def build_examples(rows: list[dict[str, str]]) -> tuple[list[RuntimeExample], dict]:
    groups = defaultdict(list)
    discarded = Counter()
    for row in rows:
        if simulated_row(row):
            discarded["simulated_run"] += 1
            continue
        device, session, run = (row[field].strip() for field in ("device_id", "session_id", "run_id"))
        if not all((device, session, run)):
            discarded["missing_identifier"] += 1
            continue
        workload = identify_workload(row)
        if workload is None:
            discarded["unsupported_workload"] += 1
            continue
        power_source = category(row.get("power_source", "")) or ""
        power_mode = category(row.get("power_mode", "")) or ""
        candidates = groups[device, session, workload, power_source, power_mode]
        if row["status"] != "succeeded":
            discarded["unsuccessful_run"] += 1
        elif not valid_float(row["runtime_seconds"], positive=True):
            discarded["invalid_runtime"] += 1
        elif not positive_int(row["repetition"]) or int(row["repetition"]) not in EXPECTED_REPETITIONS:
            discarded["invalid_repetition"] += 1
        else:
            candidates.append(row)

    examples = []
    group_issues = []
    for (device, session, workload, power_source, power_mode), candidates in sorted(groups.items()):
        repetitions = Counter(int(row["repetition"]) for row in candidates)
        missing = sorted(EXPECTED_REPETITIONS - repetitions.keys())
        repeated = sorted(rep for rep, count in repetitions.items() if count > 1)
        repeated_ids = len({row["run_id"].strip() for row in candidates}) != len(candidates)
        use_group = bool(candidates and not repeated and not repeated_ids)
        hardware, conflicts = hardware_from_runs(candidates)
        if missing or repeated or repeated_ids or conflicts:
            group_issues.append({
                "device_id": device, "session_id": session, **asdict(workload),
                "power_source": power_source or "unknown", "power_mode": power_mode or "unknown",
                "valid_repetition_count": len(repetitions), "used_for_training": use_group,
                "missing_repetitions": missing, "repeated_repetitions": repeated,
                "repeated_run_ids": repeated_ids, "conflicting_optional_fields": conflicts,
            })
        if use_group:
            runtime = runtime_median([float(row["runtime_seconds"]) for row in candidates])
            examples.append(RuntimeExample(device, session, workload, hardware, len(repetitions), runtime))

    return examples, {
        "input_rows": len(rows),
        "eligible_examples": len(examples),
        "eligible_devices": len({example.device_id for example in examples}),
        "eligible_sessions": len({(example.device_id, example.session_id) for example in examples}),
        "supported_configuration_count": len({example.workload.key for example in examples}),
        "discarded_rows": dict(sorted(discarded.items())),
        "incomplete_group_count": sum(bool(issue["missing_repetitions"]) for issue in group_issues),
        "group_issues": group_issues,
        "missing_optional_feature_counts": {
            field: sum(example.hardware[field] is None for example in examples) for field in HARDWARE_FIELDS
        },
    }


def feature_vector(workload: Workload, hardware: dict) -> list:
    """Return only pre-compression features, without identifiers or measurements."""
    return [
        log(workload.input_bytes), workload.compression_level,
        *[hardware[field] if hardware.get(field) is not None else nan for field in NUMERIC_HARDWARE],
        workload.input_type,
        *[hardware[field] if hardware.get(field) is not None else nan for field in CATEGORICAL_HARDWARE],
    ]


def feature_schema() -> dict:
    return {
        "numeric": [
            {"name": name, "unit": FEATURE_UNITS[name], "transform": "ln" if name == "input_bytes" else "identity"}
            for name in NUMERIC_FEATURES
        ],
        "categorical": list(CATEGORICAL_FEATURES),
        "target": {"name": "runtime_seconds", "unit": "seconds", "transform": "ln"},
    }


def validate_hardware(hardware: object) -> dict:
    if not isinstance(hardware, dict) or hardware.keys() - set(HARDWARE_FIELDS):
        raise ValueError(f"laptop must contain only these optional fields: {', '.join(HARDWARE_FIELDS)}.")
    parsed = {}
    for field in HARDWARE_FIELDS:
        value = hardware.get(field)
        if value is None:
            parsed[field] = None
        elif field in NUMERIC_HARDWARE:
            try:
                valid = type(value) is int and value > 0 and isfinite(value)
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError(f"laptop.{field} must be a positive integer or null.")
            parsed[field] = value
        else:
            if not isinstance(value, str):
                raise ValueError(f"laptop.{field} must be a string or null.")
            parsed[field] = category(value)
    return parsed
