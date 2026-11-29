"""Model and form adapters for the local Ridge demo."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from math import isfinite
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .runtime import load_bundle
from .runtime_data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, Workload, category, feature_schema

MODEL_PATH_ENV = "WATTOPTIMA_RIDGE_MODEL"
DEFAULT_TIMEZONE = "Asia/Colombo"
DEFAULT_MARGIN_SECONDS = 60
BYTES_PER_GIB = 2**30
FILE_TYPES = {"generated": "Generated data", "txt": "TXT", "csv": "CSV", "jpg": "JPEG"}


@dataclass(frozen=True)
class Sample:
    input_id: str
    input_type: str
    input_bytes: int
    levels: tuple[int, ...]

    @property
    def label(self) -> str:
        if self.input_type == "generated":
            return f"Generated {self.input_bytes / 1_000_000:g} MB"
        return f"Bundled {FILE_TYPES[self.input_type]}"

    @property
    def option_label(self) -> str:
        levels = ", ".join(str(level) for level in self.levels)
        return f"{self.label} · ZIP {levels}"


def load_ridge_bundle(path: Path) -> dict:
    bundle = load_bundle(path)
    if bundle.get("predictor") != "ridge":
        raise ValueError(f"{path} contains the {bundle.get('predictor', 'unknown')} predictor. The demo requires Ridge.")
    run_id = bundle.get("training_run_id")
    if bundle.get("feature_schema") != feature_schema() or not isinstance(run_id, str) or not run_id:
        raise ValueError(f"{path} has an incompatible runtime feature schema or training run ID.")
    training = bundle.get("training")
    if training is not None and (
        not isinstance(training, dict) or type(training.get("devices")) is not int
        or type(training.get("examples")) is not int or not isinstance(training.get("evidence_scope"), str)
    ):
        raise ValueError(f"{path} has incompatible Ridge training metadata.")
    model = bundle.get("model")
    if (
        not isinstance(model, Pipeline) or not isinstance(model.named_steps.get("ridge"), Ridge)
        or not isinstance(model.named_steps.get("features"), ColumnTransformer)
    ):
        raise ValueError(f"{path} does not contain the WattOptima Ridge pipeline.")
    try:
        check_is_fitted(model.named_steps["features"])
        check_is_fitted(model.named_steps["ridge"])
        categories = model.named_steps["features"].named_transformers_["categorical"].named_steps["encode"].categories_
        if len(categories) != len(CATEGORICAL_FEATURES) or (
            model.n_features_in_ != len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)
        ):
            raise ValueError(f"{path} has an incompatible Ridge pipeline.")
    except (NotFittedError, AttributeError, KeyError) as exc:
        raise ValueError(f"{path} does not contain a fitted WattOptima Ridge pipeline.") from exc
    return bundle


def supported_samples(bundle: dict) -> dict[str, Sample]:
    try:
        workloads = [Workload(**row) for row in bundle["supported_workloads"]]
    except (TypeError, KeyError) as exc:
        raise ValueError("The Ridge bundle has invalid supported workload definitions.") from exc
    if not workloads:
        raise ValueError("The Ridge bundle contains no supported workloads.")
    by_input = defaultdict(list)
    for workload in workloads:
        if (
            not isinstance(workload.input_type, str) or workload.input_type not in FILE_TYPES
            or type(workload.input_bytes) is not int
            or workload.input_bytes <= 0 or not isinstance(workload.input_id, str) or not workload.input_id.strip()
            or type(workload.compression_level) is not int or workload.compression_level not in (1, 6, 9)
            or workload.compression_method != "ZIP_DEFLATED"
        ):
            raise ValueError("The Ridge bundle has an invalid supported ZIP workload.")
        by_input[workload.input_id].append(workload)
    samples = []
    for input_id, rows in by_input.items():
        if len({(row.input_type, row.input_bytes) for row in rows}) != 1:
            raise ValueError(f"The Ridge bundle contains conflicting definitions for {input_id}.")
        levels = tuple(sorted(row.compression_level for row in rows))
        if len(levels) != len(set(levels)):
            raise ValueError(f"The Ridge bundle repeats a compression level for {input_id}.")
        samples.append(Sample(input_id, rows[0].input_type, rows[0].input_bytes, levels))
    kind_order = tuple(FILE_TYPES)
    return {
        sample.input_id: sample
        for sample in sorted(samples, key=lambda item: (kind_order.index(item.input_type), item.input_bytes, item.input_id))
    }


def training_categories(bundle: dict) -> dict[str, list[str]]:
    pipeline = bundle["model"].named_steps["features"]
    encoder = pipeline.named_transformers_["categorical"].named_steps["encode"]
    return {
        field: [str(value) for value in values if value != "unknown"]
        for field, values in zip(CATEGORICAL_FEATURES, encoder.categories_, strict=True)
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


def deadline_at(day: date | None, clock: time | None, timezone_name: str) -> datetime | None:
    if day is None and clock is None:
        return None
    if day is None or clock is None:
        raise ValueError("Enter both a deadline date and time, or leave both blank.")
    try:
        zone = ZoneInfo(timezone_name.strip())
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError("Enter an IANA timezone such as Asia/Colombo.") from exc
    local = datetime.combine(day, clock)
    candidates = {
        local.replace(tzinfo=zone, fold=fold).astimezone(UTC)
        for fold in (0, 1)
    }
    valid = [instant for instant in candidates if instant.astimezone(zone).replace(tzinfo=None) == local]
    if len(valid) != 1:
        raise ValueError("That deadline time is ambiguous or unavailable in this timezone. Choose another time.")
    return valid[0].astimezone(zone)


def latest_estimated_start(
    deadline: datetime, duration_seconds: float, margin_seconds: float, *, now: datetime,
) -> tuple[datetime, bool]:
    if deadline.utcoffset() is None or now.utcoffset() is None:
        raise ValueError("The deadline and current time must include a timezone.")
    if not isfinite(duration_seconds) or duration_seconds <= 0 or not isfinite(margin_seconds) or margin_seconds < 0:
        raise ValueError("Enter a nonnegative safety margin in seconds for the deadline estimate.")
    try:
        latest = deadline.astimezone(UTC) - timedelta(seconds=duration_seconds + margin_seconds)
    except OverflowError as exc:
        raise ValueError("The predicted duration and safety margin exceed the supported deadline range.") from exc
    return latest.astimezone(deadline.tzinfo), latest <= now.astimezone(UTC)
