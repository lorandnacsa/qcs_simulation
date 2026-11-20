"""Input/Output and CSV serialization utilities for simulation data."""

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

STANDARD_COLUMNS = [
    "round_id",
    "node",
    "t_nominal",
    "t_local",
    "t_wait_memory",
    "measurement_outcome",
    "exp_val_x",
    "std_err_x",
    "noise_model",
]


def save_raw_row(
    filepath: Path,
    row_data: Dict[str, Any],
    fieldnames: Optional[List[str]] = None,
) -> None:
    """Append a single row dictionary to a CSV file, writing header if new.

    Args:
        filepath: Path to output CSV.
        row_data: Mapping of column names to values.
        fieldnames: List of column names (defaults to STANDARD_COLUMNS).
    """
    if fieldnames is None:
        fieldnames = STANDARD_COLUMNS

    filepath.parent.mkdir(parents=True, exist_ok=True)
    file_exists = filepath.exists() and filepath.stat().st_size > 0

    with open(filepath, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_data)


def reset_csv(filepath: Path) -> None:
    """Delete an output CSV so that the next run starts from an empty file.

    Every experiment calls this once at start-up, guaranteeing that a CSV holds exactly one run.

    Args:
        filepath: Path to the CSV file to reset.
    """
    filepath = Path(filepath)
    if filepath.exists():
        filepath.unlink()


def save_raw_rows(
    filepath: Path,
    rows: List[Dict[str, Any]],
    fieldnames: Optional[List[str]] = None,
) -> None:
    """Write many rows at once (overwrites the file).

    Args:
        filepath: Destination CSV path.
        rows: Row dictionaries.
        fieldnames: Column order (defaults to the union of keys in insertion order).
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_raw_data(filepath: Path) -> pd.DataFrame:
    """Load raw CSV telemetry data into a pandas DataFrame.

    Args:
        filepath: Path to the target CSV file.

    Returns:
        pd.DataFrame: Loaded dataset.

    Raises:
        FileNotFoundError: If the specified file does not exist.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Data file does not exist: {filepath}")
    return pd.read_csv(filepath)
