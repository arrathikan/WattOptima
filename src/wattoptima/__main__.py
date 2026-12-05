"""Command-line entry point for local import and analysis."""

import argparse
import sys
from pathlib import Path

from .analysis import main as analyze_main
from .benchmarks import (
    DEFAULT_BENCHMARK_DIR, DEFAULT_OUTPUT_DIR, REPORT_FILENAME, RUNS_FILENAME, import_benchmarks,
)
from .carbon import CARBON_FILENAME, write_carbon_factor
from .catboost_report import main as check_catboost_main


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["analyze"]:
        return analyze_main(argv[1:])
    if argv[:1] == ["check-catboost"]:
        return check_catboost_main(argv[1:])
    if argv and argv[0] in {"train-runtime", "predict-runtime"}:
        try:
            from .runtime import predict_main, train_main
        except ModuleNotFoundError as exc:
            if exc.name not in {"catboost", "pandas", "sklearn"}:
                raise
            print("Install the runtime extra with python -m pip install -e '.[runtime]'.", file=sys.stderr)
            return 2
        command = train_main if argv[0] == "train-runtime" else predict_main
        return command(argv[1:])
    parser = argparse.ArgumentParser(
        description="Import WattOptima benchmark exports.",
        epilog="For other commands, use analyze, train-runtime, predict-runtime, or check-catboost with --help.",
    )
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR,
                        help="folder with collector CSVs (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="folder for generated files (default: %(default)s)")
    parser.add_argument("--carbon-file", type=Path, help="optional Ember annual electricity CSV")
    parser.add_argument("--carbon-year", type=int, help="year for the Sri Lanka carbon factor")
    args = parser.parse_args(argv)
    if (args.carbon_file is None) != (args.carbon_year is None):
        parser.error("--carbon-file and --carbon-year must be supplied together")

    output = args.output_dir.expanduser().resolve()
    if args.carbon_file is not None:
        carbon_source = args.carbon_file.expanduser().resolve()
        if carbon_source in {output / name for name in (RUNS_FILENAME, REPORT_FILENAME, CARBON_FILENAME)}:
            parser.error("--carbon-file must point to a separate source file, outside the generated output paths")
    exit_code = 0
    try:
        report = import_benchmarks(args.benchmark_dir, output, excluded_file=args.carbon_file)
    except (OSError, ValueError) as exc:
        print(f"Benchmark import could not write results: {exc}", file=sys.stderr)
        exit_code = 2
    else:
        totals = report["totals"]
        sessions, runs = totals["sessions"], totals["unique_runs"]
        session_label = "session" if sessions == 1 else "sessions"
        run_label = "run" if runs == 1 else "runs"
        print(
            f"Benchmark import {report['status']}: {sessions} {session_label}, "
            f"{runs} unique {run_label}, {totals['errors']} errors, "
            f"{totals['warnings']} warnings. Report: {output / REPORT_FILENAME}"
        )
        exit_code = int(totals["errors"] > 0)
    if args.carbon_file is not None:
        try:
            factor = write_carbon_factor(args.carbon_file, args.carbon_year, output)
        except (OSError, ValueError) as exc:
            print(f"Carbon factor was not updated: {exc}", file=sys.stderr)
            exit_code = max(exit_code, 1)
        else:
            print(
                f"{factor['country']} {factor['year']} carbon factor: "
                f"{factor['intensity']} {factor['unit']}. CSV: {output / CARBON_FILENAME}"
            )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
