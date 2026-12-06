"""Edit the settings below, then run this script to import local data."""

from pathlib import Path

from wattoptima.__main__ import main
from wattoptima.benchmarks import LOCAL_BENCHMARK_DIR

# Paste the path to the folder containing the benchmark CSVs.
BENCHMARK_DIR = str(LOCAL_BENCHMARK_DIR)

# Paste the path to the Ember CSV, or leave this empty for benchmark-only imports.
CARBON_FILE = ""
CARBON_YEAR = 2025

OUTPUT_DIR = "data/processed"


def import_local_data() -> int:
    project_dir = Path(__file__).resolve().parent
    benchmark_dir = project_dir / Path(BENCHMARK_DIR).expanduser()
    output_dir = project_dir / Path(OUTPUT_DIR).expanduser()
    args = ["--benchmark-dir", str(benchmark_dir), "--output-dir", str(output_dir)]
    if CARBON_FILE:
        carbon_file = project_dir / Path(CARBON_FILE).expanduser()
        args.extend(["--carbon-file", str(carbon_file), "--carbon-year", str(CARBON_YEAR)])
    return main(args)


if __name__ == "__main__":
    raise SystemExit(import_local_data())
