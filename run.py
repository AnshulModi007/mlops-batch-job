#!/usr/bin/env python3
"""
MLOps Batch Job — Rolling Mean Signal Generator

Loads OHLCV data, computes a rolling mean on the 'close' column,
generates a binary signal (close > rolling_mean), and writes
structured metrics and detailed logs.

Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}
REQUIRED_COLUMNS = {"close"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and return CLI arguments."""
    parser = argparse.ArgumentParser(
        description="MLOps batch job: rolling-mean signal generation.",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to the input OHLCV CSV file.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path for the output metrics JSON file.",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        required=True,
        help="Path for the output log file.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    """Configure the root logger to write to both file and stderr."""
    logger = logging.getLogger("mlops_batch")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # Stream handler (stderr) — keeps stdout clean for metrics JSON
    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(logging.INFO)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


# ---------------------------------------------------------------------------
# Config loading & validation
# ---------------------------------------------------------------------------

def load_config(config_path: str, logger: logging.Logger) -> Dict[str, Any]:
    """Load and validate the YAML configuration file."""
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Invalid config structure: expected a YAML mapping.")

    missing = REQUIRED_CONFIG_KEYS - config.keys()
    if missing:
        raise ValueError(f"Missing required config keys: {sorted(missing)}")

    # Type / range checks
    if not isinstance(config["seed"], int):
        raise ValueError(f"'seed' must be an integer, got {type(config['seed']).__name__}.")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got {config['window']}.")
    if not isinstance(config["version"], str) or not config["version"].strip():
        raise ValueError("'version' must be a non-empty string.")

    logger.info("Config loaded and validated: %s", config)
    return config


# ---------------------------------------------------------------------------
# Data loading & validation
# ---------------------------------------------------------------------------

def load_data(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Load and validate the input OHLCV CSV."""
    path = Path(input_path)

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if path.stat().st_size == 0:
        raise ValueError(f"Input file is empty: {input_path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.ParserError as exc:
        raise ValueError(f"Invalid CSV format: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV contains no data rows.")

    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required column(s): {sorted(missing_cols)}")

    logger.info("Data loaded: %d rows, columns=%s", len(df), list(df.columns))
    return df


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def compute_rolling_mean(
    df: pd.DataFrame,
    window: int,
    logger: logging.Logger,
) -> pd.Series:
    """Compute the rolling mean on the 'close' column."""
    rolling_mean = df["close"].rolling(window=window).mean()
    nan_count = rolling_mean.isna().sum()
    logger.info(
        "Rolling mean computed (window=%d). NaN rows (first %d): %d",
        window,
        window - 1,
        nan_count,
    )
    return rolling_mean


def generate_signal(
    close: pd.Series,
    rolling_mean: pd.Series,
    logger: logging.Logger,
) -> pd.Series:
    """Generate a binary signal: 1 if close > rolling_mean, else 0.
    Rows where rolling_mean is NaN receive signal = 0."""
    signal = (close > rolling_mean).astype(int)
    # NaN comparisons yield False → 0, which is a safe, consistent default
    logger.info(
        "Signal generated. Total=1: %d, Total=0: %d",
        signal.sum(),
        (signal == 0).sum(),
    )
    return signal


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def build_success_metrics(
    version: str,
    seed: int,
    rows_processed: int,
    signal: pd.Series,
    latency_ms: float,
) -> Dict[str, Any]:
    """Build the structured success metrics dict."""
    return {
        "version": version,
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": round(float(signal.mean()), 4),
        "latency_ms": round(latency_ms),
        "seed": seed,
        "status": "success",
    }


def build_error_metrics(version: str, error_message: str) -> Dict[str, Any]:
    """Build the structured error metrics dict."""
    return {
        "version": version,
        "status": "error",
        "error_message": error_message,
    }


def write_metrics(metrics: Dict[str, Any], output_path: str) -> None:
    """Write metrics dict to a JSON file and print to stdout."""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    # Print to stdout so Docker `docker run` shows the result
    print(json.dumps(metrics, indent=2))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """Run the batch job end-to-end. Returns 0 on success, 1 on failure."""
    args = parse_args(argv)
    logger = setup_logging(args.log_file)

    # Default version for error reporting before config is loaded
    version = "unknown"

    try:
        start_time = time.perf_counter()
        logger.info("="* 60)
        logger.info("JOB STARTED")
        logger.info("="* 60)
        logger.info("Arguments: input=%s, config=%s, output=%s, log_file=%s",
                     args.input, args.config, args.output, args.log_file)

        # --- Step 1: Config ---
        config = load_config(args.config, logger)
        version = config["version"]
        seed = config["seed"]
        window = config["window"]

        # Set global seed for reproducibility
        np.random.seed(seed)
        logger.info("Random seed set to %d", seed)

        # --- Step 2: Data ---
        df = load_data(args.input, logger)

        # --- Step 3: Rolling mean ---
        rolling_mean = compute_rolling_mean(df, window, logger)

        # --- Step 4: Signal ---
        signal = generate_signal(df["close"], rolling_mean, logger)

        # --- Step 5: Metrics ---
        elapsed_ms = (time.perf_counter() - start_time) * 1_000
        metrics = build_success_metrics(
            version=version,
            seed=seed,
            rows_processed=len(df),
            signal=signal,
            latency_ms=elapsed_ms,
        )

        write_metrics(metrics, args.output)

        logger.info("Metrics summary: %s", json.dumps(metrics))
        logger.info("="* 60)
        logger.info("JOB COMPLETED SUCCESSFULLY")
        logger.info("="* 60)
        return 0

    except Exception as exc:
        logger.exception("Job failed with error: %s", exc)
        error_metrics = build_error_metrics(version, str(exc))
        write_metrics(error_metrics, args.output)

        logger.info("="* 60)
        logger.info("JOB COMPLETED WITH ERROR")
        logger.info("="* 60)
        return 1


if __name__ == "__main__":
    sys.exit(main())
