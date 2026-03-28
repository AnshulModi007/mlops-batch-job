# MLOps Batch Job — Rolling Mean Signal Generator

A minimal, production-style MLOps batch job that demonstrates **reproducibility**, **observability**, and **deployment readiness**.

The pipeline loads OHLCV market data, computes a rolling mean on the `close` column, generates a binary trading signal, and writes structured metrics and detailed logs.

---

## Project Structure

```
.
├── run.py              # Main pipeline script
├── config.yaml         # Job configuration (seed, window, version)
├── data.csv            # Input OHLCV dataset (10,000 rows)
├── requirements.txt    # Python dependencies (pinned)
├── Dockerfile          # Docker build definition
├── generate_data.py    # Utility to regenerate data.csv
├── metrics.json        # Sample output — structured metrics
├── run.log             # Sample output — execution log
└── README.md           # This file
```

---

## Quick Start

### Prerequisites

- Python 3.9+
- Docker (for containerized runs)

### Local Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the pipeline
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

### Docker Run

```bash
# 1. Build the image
docker build -t mlops-task .

# 2. Run the container
docker run --rm mlops-task
```

The container prints `metrics.json` to stdout and exits with code `0` on success.

---

## Configuration

`config.yaml` controls the job parameters:

| Key       | Type   | Description                              |
|-----------|--------|------------------------------------------|
| `seed`    | int    | Random seed for reproducibility          |
| `window`  | int    | Rolling mean window size (in rows)       |
| `version` | string | Version tag included in metrics output   |

---

## Pipeline Steps

1. **Load & validate config** — Parse YAML, check required keys, set `numpy.random.seed`.
2. **Load & validate data** — Read CSV, verify `close` column exists, check for empty files.
3. **Rolling mean** — Compute rolling mean on `close` with configurable window. First `window - 1` rows produce `NaN`.
4. **Signal generation** — Binary signal: `1` if `close > rolling_mean`, else `0`. `NaN` rows default to `0`.
5. **Metrics & timing** — Write `rows_processed`, `signal_rate`, `latency_ms` to a structured JSON file.

---

## Example Output

### metrics.json

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4989,
  "latency_ms": 14,
  "seed": 42,
  "status": "success"
}
```

### Error output (when something goes wrong)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Missing required column(s): ['close']"
}
```

---

## Error Handling

The pipeline handles the following error cases gracefully, writing an error metrics JSON in every case:

| Error Case              | Behavior                                       |
|-------------------------|-------------------------------------------------|
| Missing input file      | `FileNotFoundError` → error metrics + log       |
| Empty input file        | `ValueError` → error metrics + log              |
| Invalid CSV format      | `ValueError` → error metrics + log              |
| Missing `close` column  | `ValueError` → error metrics + log              |
| Invalid config structure| `ValueError` → error metrics + log              |
| Missing config keys     | `ValueError` → error metrics + log              |

---

## Logging

Logs are written to the file specified by `--log-file` and also streamed to `stderr`. Format:

```
2026-03-28T14:05:22 | INFO     | JOB STARTED
2026-03-28T14:05:22 | INFO     | Config loaded and validated: {'seed': 42, 'window': 5, 'version': 'v1'}
2026-03-28T14:05:22 | INFO     | Data loaded: 10000 rows, columns=['open', 'high', 'low', 'close', 'volume']
2026-03-28T14:05:22 | INFO     | Rolling mean computed (window=5). NaN rows (first 4): 4
2026-03-28T14:05:22 | INFO     | Signal generated. Total=1: 5051, Total=0: 4949
2026-03-28T14:05:22 | INFO     | JOB COMPLETED SUCCESSFULLY
```

---

## Reproducibility

Running with the same `config.yaml` and `data.csv` always produces identical results:

- `numpy.random.seed(seed)` ensures deterministic behavior
- All paths are parameterized via CLI — no hard-coded values
- Dependencies are version-pinned in `requirements.txt`

---

## File Descriptions

| File               | Purpose                                                        |
|--------------------|----------------------------------------------------------------|
| `run.py`           | Main pipeline — config loading, data validation, processing    |
| `config.yaml`      | Job configuration (seed, window size, version tag)             |
| `data.csv`         | 10,000-row OHLCV dataset                                      |
| `requirements.txt` | Pinned Python dependencies                                    |
| `Dockerfile`       | Container definition using `python:3.9-slim`                   |
| `generate_data.py` | Utility to regenerate the synthetic dataset                    |
| `metrics.json`     | Sample structured output from a successful run                 |
| `run.log`          | Sample log output from a successful run                        |
| `README.md`        | Project documentation                                          |
