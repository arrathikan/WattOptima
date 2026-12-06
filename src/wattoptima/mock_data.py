"""Generate reproducible simulated collector CSVs from eligible benchmark sessions."""

import argparse
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from os import link
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from uuid import UUID

from .analysis import RUN_FIELDS, read_table
from .benchmark_schema import (
    BUNDLED_INPUTS, CSV_FIELDS, GENERATED_HASHES, SIMULATED_ENERGY_REASON, SYNTHETIC_PREFIX,
)
from .benchmarks import LOCAL_BENCHMARK_DIR
from .runtime_data import RuntimeExample, build_examples, runtime_median
from .runtime_tuning import write_csv

DEFAULT_RUNS = Path("datasets/wattoptima_runtime_v1.csv")
PROFILE_SEED = 42


@dataclass(frozen=True)
class SimulatedJob:
    example: RuntimeExample
    repetitions: tuple[float, ...]


def random_uuid(random: Random) -> str:
    return str(UUID(int=random.getrandbits(128), version=4))


def simulate_sessions(
    train: list[RuntimeExample], num_laptops: int, seed: int,
) -> list[list[SimulatedJob]]:
    """Sample complete sessions from the supplied split and add correlated runtime variation."""
    if num_laptops < 0:
        raise ValueError("The number of synthetic laptops must be nonnegative.")
    if not num_laptops:
        return []
    sessions = defaultdict(list)
    for example in train:
        sessions[(example.device_id, example.session_id,
                  example.hardware.get("power_source"), example.hardware.get("power_mode"))].append(example)
    complete = defaultdict(list)
    for (device, _, _, _), jobs in sessions.items():
        if len(jobs) == len({job.workload.key for job in jobs}) == 12 and all(
            job.repetition_count == 3 for job in jobs
        ):
            complete[device].append(jobs)
    if not complete:
        raise ValueError("Simulation requires a complete 12-workload session in the supplied training laptops.")
    donors = sorted(complete)
    random = Random(seed)
    synthetic = []
    for _ in range(num_laptops):
        template = random.choice(complete[random.choice(donors)])
        device_id, session_id = random_uuid(random), random_uuid(random)
        device_factor = random.uniform(0.80, 1.25)
        jobs = []
        for example in template:
            center = example.runtime_seconds * device_factor * random.uniform(0.90, 1.10)
            repetitions = tuple(center * random.uniform(0.94, 1.06) for _ in range(3))
            jobs.append(SimulatedJob(replace(
                example, device_id=device_id, session_id=session_id,
                runtime_seconds=runtime_median(list(repetitions)), repetition_count=len(repetitions),
                hardware=example.hardware.copy(),
            ), repetitions))
        synthetic.append(jobs)
    return synthetic


def collector_rows(jobs: list[SimulatedJob]) -> list[dict]:
    # A separate deterministic stream gives each repetition a distinct collector-compatible run ID.
    random = Random(jobs[0].example.session_id)
    started = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []
    configs = sorted(jobs, key=lambda job: (
        ("generated", "txt", "csv", "jpg").index(job.example.workload.input_type),
        job.example.workload.input_bytes, job.example.workload.compression_level,
    ))
    for job in configs:
        example, runtimes = job.example, job.repetitions
        workload = example.workload
        if workload.input_type == "generated":
            digest = GENERATED_HASHES[workload.input_bytes]
        else:
            digest = BUNDLED_INPUTS[workload.input_id][2]
        archive_ratio = {"generated": 0.255, "txt": 0.004, "csv": 0.44, "jpg": 0.997}[workload.input_type]
        for index, runtime in enumerate(runtimes, 1):
            rows.append({
                **asdict(workload), **example.hardware,
                "schema_version": 3, "status": "succeeded", "device_id": example.device_id,
                "session_id": example.session_id, "run_id": random_uuid(random), "repetition": index,
                "started_at_utc": started.isoformat(timespec="milliseconds"),
                "runtime_seconds": runtime, "process_cpu_seconds": runtime * random.uniform(0.85, 0.97),
                "output_bytes": round(workload.input_bytes * archive_ratio),
                "input_sha256": digest, "python_version": "3.11.9", "zlib_runtime_version": "1.2.13",
                "energy_status": "unavailable", "energy_reason": SIMULATED_ENERGY_REASON,
            })
            started += timedelta(seconds=runtime + 0.1)
    return rows


def save_sessions(sessions: list[list[SimulatedJob]], destination: Path) -> None:
    if not destination.is_dir():
        raise NotADirectoryError(f"The benchmark folder does not exist: {destination}")
    if not sessions:
        return
    with TemporaryDirectory(prefix=".synthetic-", dir=destination) as temporary:
        staged = []
        for session in sessions:
            filename = f"{SYNTHETIC_PREFIX}{session[0].example.session_id}.csv"
            source, target = Path(temporary) / filename, destination / filename
            write_csv(source, CSV_FIELDS, collector_rows(session))
            staged.append((source, target))
        for source, target in staged:
            if target.exists() and source.read_bytes() != target.read_bytes():
                raise FileExistsError(f"{target.name} already exists with different content. Choose a different seed.")
        for source, target in staged:
            try:
                link(source, target)
            except FileExistsError:
                if source.read_bytes() != target.read_bytes():
                    raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-laptops", type=int, default=2)
    parser.add_argument("--seed", type=int, default=PROFILE_SEED)
    parser.add_argument("--runs-file", type=Path, default=DEFAULT_RUNS, help="measured benchmark runs CSV")
    parser.add_argument("--output-dir", type=Path, default=LOCAL_BENCHMARK_DIR, help="existing raw benchmark folder")
    args = parser.parse_args(argv)
    destination = args.output_dir.expanduser()
    try:
        examples, _ = build_examples(read_table(args.runs_file, RUN_FIELDS, "Measured benchmark runs CSV"))
        sessions = simulate_sessions(examples, args.num_laptops, args.seed)
        save_sessions(sessions, destination)
    except (OSError, ValueError) as exc:
        print(f"Could not generate simulated benchmarks. {exc}", file=sys.stderr)
        return 2
    print(f"Saved {len(sessions)} simulated sessions to {destination}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
