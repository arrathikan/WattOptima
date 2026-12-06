"""Model and form adapters for the local compression runtime demo."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

from .runtime_data import Workload, category

MODEL_PATH_ENV = "WATTOPTIMA_CATBOOST_MODEL"
BYTES_PER_GIB = 2**30
FILE_TYPES = {
    "generated": "Generated data",
    "txt": "Text document",
    "csv": "CSV spreadsheet",
    "jpg": "JPEG image",
}


@dataclass(frozen=True)
class Sample:
    input_id: str
    input_type: str
    input_bytes: int
    levels: tuple[int, ...]

    @property
    def label(self) -> str:
        if self.input_type == "generated":
            return f"{self.size_label} test file"
        return FILE_TYPES[self.input_type]

    @property
    def size_label(self) -> str:
        if self.input_bytes >= 1_000_000:
            return f"{self.input_bytes / 1_000_000:g} MB"
        if self.input_bytes >= 1_000:
            return f"{self.input_bytes / 1_000:g} kB"
        return f"{self.input_bytes} bytes"


def supported_samples(bundle: dict) -> dict[str, Sample]:
    try:
        workloads = [Workload(**row) for row in bundle["supported_workloads"]]
    except (TypeError, KeyError) as exc:
        raise ValueError("The CatBoost bundle has invalid supported workload definitions.") from exc
    if not workloads:
        raise ValueError("The CatBoost bundle contains no supported workloads.")
    by_input = defaultdict(list)
    for workload in workloads:
        if (
            not isinstance(workload.input_type, str) or workload.input_type not in FILE_TYPES
            or type(workload.input_bytes) is not int
            or workload.input_bytes <= 0 or not isinstance(workload.input_id, str) or not workload.input_id.strip()
            or type(workload.compression_level) is not int or workload.compression_level not in (1, 6, 9)
            or workload.compression_method != "ZIP_DEFLATED"
        ):
            raise ValueError("The CatBoost bundle has an invalid supported ZIP workload.")
        by_input[workload.input_id].append(workload)
    samples = []
    for input_id, rows in by_input.items():
        if len({(row.input_type, row.input_bytes) for row in rows}) != 1:
            raise ValueError(f"The CatBoost bundle contains conflicting definitions for {input_id}.")
        levels = tuple(sorted(row.compression_level for row in rows))
        if len(levels) != len(set(levels)):
            raise ValueError(f"The CatBoost bundle repeats a compression level for {input_id}.")
        samples.append(Sample(input_id, rows[0].input_type, rows[0].input_bytes, levels))
    kind_order = tuple(FILE_TYPES)
    return {
        sample.input_id: sample
        for sample in sorted(samples, key=lambda item: (kind_order.index(item.input_type), item.input_bytes, item.input_id))
    }


def gib_to_bytes(value: float | None) -> int | None:
    if value is None:
        return None
    size = value * BYTES_PER_GIB
    if not isfinite(size) or size < 1:
        raise ValueError("Installed RAM must be a positive number of GiB or left blank.")
    return round(size)


def make_request(
    sample: Sample, compression_level: int, *, cpu_model: str, cpu_architecture: str | None,
    logical_core_count: int | None, ram_gib: float | None, os: str | None,
    power_source: str | None, power_mode: str | None,
) -> dict:
    if compression_level not in sample.levels:
        raise ValueError("Select a compression level supported for this sample.")
    cpu_model = category(cpu_model)
    cpu_architecture = category(cpu_architecture or "")
    if all(value is None for value in (cpu_model, cpu_architecture, logical_core_count, ram_gib)):
        raise ValueError("Enter at least one hardware detail: CPU model, CPU architecture, logical cores, or RAM.")
    return {
        "workload": {"input_id": sample.input_id, "compression_level": compression_level},
        "laptop": {
            "cpu_model": cpu_model, "cpu_architecture": cpu_architecture,
            "logical_core_count": logical_core_count, "total_ram_bytes": gib_to_bytes(ram_gib),
            "os": os, "power_source": power_source, "power_mode": power_mode,
        },
    }
