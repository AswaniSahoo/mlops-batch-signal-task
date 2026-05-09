"""MLOps batch job: rolling-mean signal pipeline.

Reads OHLCV data, computes a rolling mean on the close price, and generates
a binary signal (1 when close exceeds the rolling mean, 0 otherwise).
All parameters are driven by a YAML config to ensure reproducible,
deterministic runs across local and containerized environments.

Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

import argparse
import csv
import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class JobConfig:
    """Immutable job configuration parsed from YAML.

    Using frozen=True guarantees config values cannot be accidentally
    mutated after validation, which is critical for reproducibility.
    """

    seed: int
    window: int
    version: str


class ValidationError(ValueError):
    """Raised for any input/config validation failure.

    A single exception type keeps the error-handling path in main()
    simple: every ValidationError produces a structured error metric
    and a non-zero exit code.
    """


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments. No paths are hard-coded."""
    parser = argparse.ArgumentParser(description="Run rolling-mean signal batch job.")
    parser.add_argument("--input", required=True, help="Path to input OHLCV CSV.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON.")
    parser.add_argument("--log-file", required=True, help="Path to output log file.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> None:
    """Configure file-based logging with structured key=value messages."""
    logging.basicConfig(
        filename=log_file,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )


# ---------------------------------------------------------------------------
# Config loading & validation
# ---------------------------------------------------------------------------

def read_config(config_path: str) -> dict[str, Any]:
    """Load raw YAML config from disk, returning the parsed dict."""
    path = Path(config_path)
    if not path.exists():
        raise ValidationError(f"Invalid config: file not found: {config_path}")
    if not path.is_file():
        raise ValidationError(f"Invalid config: path is not a file: {config_path}")

    try:
        with path.open("r", encoding="utf-8") as handle:
            raw_config = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ValidationError(f"Invalid config: YAML parse failed: {exc}") from exc
    except OSError as exc:
        raise ValidationError(f"Invalid config: cannot read {config_path}: {exc}") from exc

    if not isinstance(raw_config, dict):
        raise ValidationError("Invalid config: expected a YAML mapping")
    return raw_config


def version_from_raw_config(raw_config: dict[str, Any]) -> str:
    """Extract version early so error metrics can include it even if
    validation fails on other fields."""
    version = raw_config.get("version")
    if isinstance(version, str) and version.strip():
        return version
    return "unknown"


def validate_config(raw_config: dict[str, Any]) -> JobConfig:
    """Validate all required fields and return an immutable JobConfig.

    Uses ``type(x) is int`` instead of ``isinstance`` to reject booleans,
    which are a subclass of int in Python and would silently pass otherwise.
    """
    required_fields = ("seed", "window", "version")
    missing = [field for field in required_fields if field not in raw_config]
    if missing:
        raise ValidationError(f"Invalid config: missing required field(s): {', '.join(missing)}")

    seed = raw_config["seed"]
    window = raw_config["window"]
    version = raw_config["version"]

    if type(seed) is not int:
        raise ValidationError("Invalid config: seed must be an integer")
    if type(window) is not int or window <= 0:
        raise ValidationError("Invalid config: window must be a positive integer")
    if not isinstance(version, str) or not version.strip():
        raise ValidationError("Invalid config: version must be a non-empty string")

    return JobConfig(seed=seed, window=window, version=version)


# ---------------------------------------------------------------------------
# Data loading & validation
# ---------------------------------------------------------------------------

def read_close_values(input_path: str) -> list[float]:
    """Read the 'close' column from an OHLCV CSV file.

    Validates structure at every level: file existence, header presence,
    required column, per-row field counts, and numeric parsing.
    Uses utf-8-sig encoding to handle CSVs exported with a BOM.
    """
    path = Path(input_path)
    if not path.exists():
        raise ValidationError(f"Invalid input: file not found: {input_path}")
    if not path.is_file():
        raise ValidationError(f"Invalid input: path is not a file: {input_path}")
    if path.stat().st_size == 0:
        raise ValidationError(f"Invalid input: file is empty: {input_path}")

    closes: list[float] = []
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle, strict=True)
            fieldnames = reader.fieldnames
            if not fieldnames:
                raise ValidationError("Invalid CSV: missing header row")
            if "close" not in fieldnames:
                raise ValidationError("Invalid CSV: missing required column: close")

            # Line numbers start at 2 (1 = header row) for clear error messages.
            for line_number, row in enumerate(reader, start=2):
                if None in row:
                    raise ValidationError(f"Invalid CSV: line {line_number} has extra fields")
                missing_fields = [field for field in fieldnames if row.get(field) is None]
                if missing_fields:
                    raise ValidationError(
                        f"Invalid CSV: line {line_number} is missing field(s): {', '.join(missing_fields)}"
                    )

                close_text = row.get("close", "")
                if close_text == "":
                    raise ValidationError(f"Invalid CSV: line {line_number} has empty close value")
                try:
                    closes.append(float(close_text))
                except ValueError as exc:
                    raise ValidationError(
                        f"Invalid CSV: line {line_number} has non-numeric close value: {close_text}"
                    ) from exc
    except csv.Error as exc:
        raise ValidationError(f"Invalid CSV format: {exc}") from exc
    except OSError as exc:
        raise ValidationError(f"Invalid input: cannot read {input_path}: {exc}") from exc

    if not closes:
        raise ValidationError("Invalid input: no data rows found")
    return closes


# ---------------------------------------------------------------------------
# Signal computation
# ---------------------------------------------------------------------------

def generate_signals(close_values: list[float], window: int) -> list[int]:
    """Compute binary signals from close prices vs their rolling mean.

    Rolling-mean policy for the first (window - 1) rows:
        The mean is computed over all available rows so far (expanding
        window). Once enough rows exist, it switches to a fixed sliding
        window. This avoids NaN values and ensures every row gets a signal.

    The algorithm runs in O(n) time using a running sum instead of
    recomputing the window sum on each iteration.

    Returns:
        List of binary signals (1 = close > rolling_mean, 0 = otherwise).
    """
    signals: list[int] = []
    rolling_sum = 0.0

    for index, close_value in enumerate(close_values):
        rolling_sum += close_value
        if index >= window:
            # Slide the window: drop the element that just fell out.
            rolling_sum -= close_values[index - window]

        count = min(index + 1, window)
        rolling_mean = rolling_sum / count
        signals.append(1 if close_value > rolling_mean else 0)

    return signals


# ---------------------------------------------------------------------------
# Metrics output
# ---------------------------------------------------------------------------

def write_metrics(output_path: str, metrics: dict[str, Any]) -> None:
    """Write metrics dict as formatted JSON. Called on both success and error
    to guarantee the output file always exists for downstream consumers."""
    with Path(output_path).open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    """Run the full batch pipeline and return a shell exit code.

    Pipeline stages:
        1. Parse CLI args and configure logging
        2. Load and validate YAML config
        3. Set random seed for reproducibility
        4. Load and validate input CSV
        5. Compute rolling mean and binary signals
        6. Write structured metrics JSON and print to stdout

    Returns 0 on success, 1 on any failure. Metrics JSON is written in
    both cases so that orchestrators can always inspect the result.
    """
    args = parse_args()
    started_at = time.perf_counter()
    setup_logging(args.log_file)
    logging.info("Job start timestamp=%s", datetime.now(timezone.utc).isoformat())

    # Track version early so error metrics can include it even when
    # config validation itself fails on other fields.
    version_for_errors = "unknown"
    try:
        raw_config = read_config(args.config)
        version_for_errors = version_from_raw_config(raw_config)
        config = validate_config(raw_config)
        np.random.seed(config.seed)

        logging.info(
            "Config loaded and validated seed=%s window=%s version=%s",
            config.seed,
            config.window,
            config.version,
        )

        close_values = read_close_values(args.input)
        logging.info("Rows loaded rows=%s", len(close_values))

        logging.info("Processing step=rolling_mean window=%s prefix_policy=available_rows", config.window)
        signals = generate_signals(close_values, config.window)
        logging.info("Processing step=signal_generation signals=%s", len(signals))

        signal_rate = float(np.mean(signals))
        latency_ms = int(round((time.perf_counter() - started_at) * 1000))
        metrics = {
            "version": config.version,
            "rows_processed": len(close_values),
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": config.seed,
            "status": "success",
        }
        write_metrics(args.output, metrics)
        logging.info("Metrics summary %s", json.dumps(metrics, sort_keys=True))
        logging.info("Job end status=success")
        print(json.dumps(metrics, indent=2))
        return 0
    except Exception as exc:
        error_metrics = {
            "version": version_for_errors,
            "status": "error",
            "error_message": str(exc),
        }
        logging.exception("Job failed status=error error_message=%s", exc)
        write_metrics(args.output, error_metrics)
        logging.info("Metrics summary %s", json.dumps(error_metrics, sort_keys=True))
        logging.info("Job end status=error")
        print(json.dumps(error_metrics, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
