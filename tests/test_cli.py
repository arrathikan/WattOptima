import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from shutil import copyfile

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def inputs(tmp_path):
    benchmarks = tmp_path / "friends' benchmark files"
    benchmarks.mkdir()
    for fixture in (ROOT / "tests" / "fixtures").glob("*.csv"):
        copyfile(fixture, benchmarks / fixture.name)
    carbon = tmp_path / "ember annual.csv"
    carbon.write_text(
        "Area,Year,Electricity source,Emissions intensity (gCO2e/kWh)\n"
        "Sri Lanka,2022,Total generation,400.5\n"
        "Sri Lanka,2023,Total generation,\n"
        "Sri Lanka,2024,Total generation,350.123\n"
        "Sri Lanka,2024,Coal,901\n"
        "India,2024,Total generation,665\n",
        encoding="utf-8",
    )
    return benchmarks, carbon


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "wattoptima", *map(str, args)],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_accepts_benchmark_and_ember_paths_independently(tmp_path, inputs):
    benchmarks, carbon = inputs
    output = tmp_path / "processed output"
    result = run_cli(
        "--benchmark-dir", benchmarks, "--output-dir", output,
        "--carbon-file", carbon, "--carbon-year", 2024,
    )
    assert result.returncode == 0, result.stderr
    assert "2 sessions, 45 unique runs" in result.stdout
    report = json.loads((output / "validation_report.json").read_text())
    assert report["totals"]["files_scanned"] == 2
    assert report["totals"]["unique_runs"] == 45
    factor_path = output / "sri_lanka_carbon_factor.csv"
    with factor_path.open(newline="") as source:
        assert list(csv.DictReader(source)) == [{
            "country": "Sri Lanka", "year": "2024", "intensity": "350.123",
            "unit": "gCO2e/kWh", "source_filename": "ember annual.csv",
        }]
    copyfile(benchmarks / "sample_v3.csv", benchmarks / "copied_v3.csv")
    snapshot = factor_path.read_bytes()
    result = run_cli("--benchmark-dir", benchmarks, "--output-dir", output)
    assert result.returncode == 0, result.stderr
    assert "2 sessions, 45 unique runs" in result.stdout
    assert factor_path.read_bytes() == snapshot


@pytest.mark.parametrize("include_carbon", [False, True])
def test_editable_import_script_runs_without_arguments(tmp_path, inputs, include_carbon):
    benchmarks, carbon = inputs
    project = tmp_path / "project"
    project.mkdir()
    script = project / "import_data.py"
    settings = (ROOT / script.name).read_text()
    for name, value in {
        "BENCHMARK_DIR": str(benchmarks),
        "CARBON_FILE": str(carbon) if include_carbon else "",
        "CARBON_YEAR": 2024,
    }.items():
        settings, count = re.subn(rf"^{name} = .*$", lambda _: f"{name} = {value!r}", settings, flags=re.MULTILINE)
        assert count == 1
    script.write_text(settings)
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "2 sessions, 45 unique runs" in result.stdout
    output = project / "data" / "processed"
    assert (output / "benchmark_runs.csv").is_file()
    assert (output / "validation_report.json").is_file()
    factor = output / "sri_lanka_carbon_factor.csv"
    assert factor.exists() == include_carbon
    if include_carbon:
        with factor.open(newline="") as source:
            row, = csv.DictReader(source)
        assert row["year"] == "2024"
        assert row["intensity"] == "350.123"


@pytest.mark.parametrize(("year", "message"), [
    (2025, "2025 is missing"), (2023, "2023 has no usable emissions intensity"),
])
def test_carbon_year_errors_list_available_years_and_keep_benchmark_results(
    tmp_path, inputs, year, message,
):
    benchmarks, carbon = inputs
    output = tmp_path / "processed"
    result = run_cli(
        "--benchmark-dir", benchmarks, "--output-dir", output,
        "--carbon-file", carbon, "--carbon-year", year,
    )
    assert result.returncode == 1
    assert message in result.stderr
    assert "Available years: 2022, 2023, 2024" in result.stderr
    assert "Years with a usable intensity: 2022, 2024" in result.stderr
    assert (output / "benchmark_runs.csv").is_file()
    assert not (output / "sri_lanka_carbon_factor.csv").exists()
