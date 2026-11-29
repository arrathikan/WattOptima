"""Read Sri Lanka annual generation intensity from a local Ember electricity CSV."""

import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory

CARBON_FILENAME = "sri_lanka_carbon_factor.csv"
COUNTRY = "Sri Lanka"
UNIT = "gCO2e/kWh"
FACTOR_FIELDS = ("country", "year", "intensity", "unit", "source_filename")
INTENSITY_COLUMN = f"Emissions intensity ({UNIT})"
EMBER_COLUMNS = {"Area", "Electricity source", "Year", INTENSITY_COLUMN}


def select_carbon_factor(path: Path, year: int) -> dict:
    years: dict[int, dict[Decimal, str]] = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        missing = EMBER_COLUMNS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing Ember columns: {', '.join(sorted(missing))}")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"{path.name} has repeated Ember column names.")
        for row in reader:
            if None in row or any(row.get(name) is None for name in EMBER_COLUMNS):
                raise ValueError(f"{path.name} has a malformed row at line {reader.line_num}.")
            if row["Area"] != COUNTRY or row["Electricity source"] != "Total generation":
                continue
            try:
                row_year = int(row["Year"])
            except ValueError:
                raise ValueError(f"{path.name} has an invalid year at line {reader.line_num}.") from None
            intensities = years.setdefault(row_year, {})
            raw = row[INTENSITY_COLUMN].strip()
            try:
                intensity = Decimal(raw)
            except InvalidOperation:
                continue
            if intensity.is_finite() and intensity >= 0:
                intensities.setdefault(intensity, raw)

    available = ", ".join(str(value) for value in sorted(years)) or "none"
    usable = ", ".join(str(value) for value, readings in sorted(years.items()) if len(readings) == 1) or "none"
    if year not in years:
        problem = "is missing"
    elif not years[year]:
        problem = "has no usable emissions intensity"
    elif len(years[year]) > 1:
        problem = "has conflicting emissions intensities"
    else:
        return {
            "country": COUNTRY, "year": year, "intensity": next(iter(years[year].values())),
            "unit": UNIT, "source_filename": path.name,
        }
    raise ValueError(
        f"{COUNTRY} Total generation for {year} {problem} in {path.name}. "
        f"Available years: {available}. Years with a usable intensity: {usable}."
    )


def write_carbon_factor(carbon_file: Path, year: int, output_dir: Path) -> dict:
    """Write one annual factor without changing the benchmark outputs."""
    source = carbon_file.expanduser().resolve()
    destination = output_dir.expanduser().resolve() / CARBON_FILENAME
    if source == destination:
        raise ValueError("The Ember source and carbon factor output must be different files.")
    try:
        factor = select_carbon_factor(source, year)
    except (UnicodeError, csv.Error) as exc:
        raise ValueError(f"Could not read Ember CSV {source.name}: {exc}") from exc
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wattoptima-carbon-", dir=destination.parent) as staging:
        temporary = Path(staging) / CARBON_FILENAME
        with temporary.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=FACTOR_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerow(factor)
        temporary.replace(destination)
    return factor
