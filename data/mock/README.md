# Simulated benchmark sessions

These CSVs contain simulated ZIP benchmark measurements for testing. The IDs identify fictional devices and sessions. The sample hashes, columns, and units follow the collector's schema v3.

| File | Simulated hardware | Runs |
|---|---|---:|
| `mock_laptop_fast.csv` | 16 logical cores, 32 GiB RAM | 36 |
| `mock_laptop_slow.csv` | 4 logical cores, 8 GiB RAM | 36 |

Each file covers all 12 workload configurations with three repetitions per configuration. Elapsed runtime and process CPU time are in seconds. Input and archive sizes are in bytes. Energy measurements are blank and marked unavailable.

Import these sessions into a separate output directory from the repository root.

```bash
python -m wattoptima --benchmark-dir data/mock --output-dir data/processed/mock
```

Use `datasets/wattoptima_runtime_v1.csv` for evaluation on measured workloads.
