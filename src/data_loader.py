"""Shared data-loading and configuration utilities."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load pipeline configuration from a YAML file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML configuration in {path}")
    return config


def extract_scanner_id(file_path: Path) -> int:
    """Extract the trailing integer scanner ID from a CSV filename."""
    match = re.search(r"(\d+)\.csv$", file_path.name, flags=re.IGNORECASE)
    if not match:
        raise ValueError(
            f"Could not extract trailing integer scanner ID from filename: {file_path.name}"
        )
    return int(match.group(1))


def _drop_trailing_empty_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop trailing columns that have blank headers and contain no non-empty values."""
    cleaned = df.copy()
    while len(cleaned.columns) > 1:
        last_col        = cleaned.columns[-1]
        is_blank_header = str(last_col).strip() == ""
        col_values      = cleaned[last_col]
        is_empty_values = (col_values.isna() | (col_values.astype(str).str.strip() == "")).all()
        if is_blank_header and is_empty_values:
            cleaned = cleaned.iloc[:, :-1]
        else:
            break
    return cleaned


def load_scanner_csv(
    file_path: Path, num_wavenumbers: int = 257
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load a single scanner CSV, clean trailing blank columns, and validate schema."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Scanner CSV not found: {file_path}")

    raw_df = pd.read_csv(file_path)
    if raw_df.empty:
        raise ValueError(f"Scanner CSV is empty: {file_path}")

    df = _drop_trailing_empty_columns(raw_df)
    sample_id_col = df.columns[0]
    wn_cols = list(df.columns[1:])

    if len(wn_cols) != num_wavenumbers:
        raise ValueError(
            f"{file_path.name}: expected {num_wavenumbers} wavenumber columns, "
            f"found {len(wn_cols)}"
        )

    try:
        wavenumbers = np.array([float(str(col).strip()) for col in wn_cols], dtype=float)
    except ValueError as exc:
        raise ValueError(
            f"{file_path.name}: non-numeric wavenumber column header detected"
        ) from exc

    if not np.all(np.isfinite(wavenumbers)):
        raise ValueError(f"{file_path.name}: non-finite wavenumber values in header")

    # Normalize wavenumber column names to exact string representations of their floats.
    normalized_wn_cols = [str(col).strip() for col in wn_cols]
    df.columns = [str(sample_id_col).strip(), *normalized_wn_cols]

    for col in normalized_wn_cols:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.isna().any() and not df[col].isna().any():
            raise ValueError(
                f"{file_path.name}: non-numeric reflectance values in column '{col}'"
            )
        df[col] = converted.astype(float)

    return df, wavenumbers


def load_all_scanners(
    data_dir: str | Path, num_wavenumbers: int = 257
) -> dict[int, tuple[pd.DataFrame, np.ndarray]]:
    """Load all scanner CSV files from data_dir keyed by sorted scanner_id."""
    directory = Path(data_dir)
    if not directory.is_dir():
        raise NotADirectoryError(f"Data directory not found: {directory}")

    csv_files = sorted(directory.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {directory}")

    scanners: dict[int, tuple[pd.DataFrame, np.ndarray]] = {}
    for file_path in csv_files:
        scanner_id = extract_scanner_id(file_path)
        if scanner_id in scanners:
            raise ValueError(
                f"Duplicate scanner_id={scanner_id} detected for file {file_path.name}"
            )
        scanners[scanner_id] = load_scanner_csv(
            file_path, num_wavenumbers=num_wavenumbers
        )

    return dict(sorted(scanners.items()))


def load_reference_values(
    ref_path    : str | Path,
    sample_id_col      : str = "Sample ID",
    target_cols : list[str] | None = None,
) -> pd.DataFrame:
    """Load and validate the reference targets Excel workbook."""
    path = Path(ref_path)
    if not path.is_file():
        raise FileNotFoundError(f"Reference file not found: {path}")

    targets = target_cols or ["TLC/SUM", "Starch/SUM"]
    df      = pd.read_excel(path)

    required = [sample_id_col, *targets]

    df = df[required].copy()

    df[sample_id_col] = pd.to_numeric(df[sample_id_col], errors="raise").astype(int)
    if df[sample_id_col].duplicated().any():
        dups = df.loc[df[sample_id_col].duplicated(), sample_id_col].tolist()
        raise ValueError(f"Reference file {path.name} has duplicate Sample IDs: {dups}")

    for target in targets:
        df[target] = pd.to_numeric(df[target], errors="raise").astype(float)

    return df.sort_values(sample_id_col).reset_index(drop=True)
