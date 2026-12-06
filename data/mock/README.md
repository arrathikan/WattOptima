# Simulated benchmark sessions

These CSVs contain simulated ZIP benchmark measurements for testing. The IDs identify fictional devices and sessions. The sample hashes, columns, and units follow the collector's schema v3.

| File | Simulated hardware | Runs |
|---|---|---:|
| `mock_laptop_fast.csv` | 16 logical cores, 32 GiB RAM | 36 |
| `mock_laptop_slow.csv` | 4 logical cores, 8 GiB RAM | 36 |

Each file covers all 12 workload configurations with three repetitions per configuration. Elapsed runtime and process CPU time are simulated seconds. Input and archive sizes are in bytes. Energy measurements are blank and marked unavailable with the reason `simulated`.

Generate a configurable number of simulated collector CSVs in the existing raw benchmark folder.

```bash
.venv/bin/python -m wattoptima.mock_data --num-laptops 2 --seed 42
```

Each file is named `synthetic_<session_id>.csv`. Use `--output-dir` for a different existing folder and `--runs-file` for a different measured source. Rerunning with the same seed and source reproduces the same sessions. Existing files are preserved.

The normal importer skips filenames beginning with `synthetic_` or `mock_laptop_`. The training data loader also drops rows tagged `simulated`, including rows copied into a mixed CSV. The [augmentation experiment](../../reports/runtime-accuracy/augmentation/README.md) generates its training simulations separately for each split and scores measured jobs.
