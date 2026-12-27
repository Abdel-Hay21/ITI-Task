"""Decode reading IDs into sample IDs and repeat indices."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def make_channel_columns(
    n_channels : int
) -> list[str]:
    """Return canonical spectral channel column names (ch_000 .. ch_NNN)."""
    width = max(3, len(str(n_channels - 1)))
    return [f"ch_{idx:0{width}d}" for idx in range(n_channels)]


def decode_reading_id(
    reading_id : Any
) -> tuple[int, int]:
    """Decode a reading ID integer into (sample_id, repeat).

    The last decimal digit identifies the repeat (e.g., 303 -> sample 30, repeat 3).
    """
    allowed_repeats = {1, 2, 3}

    if isinstance(reading_id, bool) or pd.isna(reading_id):
        raise ValueError(f"Invalid reading_id (null or boolean): {reading_id!r}")

    if isinstance(reading_id, (int, np.integer)):
        rid_int = int(reading_id)
    else:
        raise ValueError(f"Non-integer reading_id type {type(reading_id)}: {reading_id!r}")

    if rid_int <= 0:
        raise ValueError(f"reading_id must be positive, got {rid_int}")

    repeat    = rid_int % 10
    sample_id = rid_int // 10

    if sample_id < 1:
        raise ValueError(f"Decoded sample_id must be >= 1, sample_id={sample_id} => reading_id={rid_int}")
    if repeat not in allowed_repeats:
        raise ValueError(f"Decoded repeat={repeat} from reading_id={rid_int} not in {sorted(allowed_repeats)}")

    return sample_id, repeat


def decode_scanner_readings(
    df            : pd.DataFrame,
    scanner_id    : int,
) -> pd.DataFrame:
    """Decode all reading IDs for one scanner into a standardized DataFrame."""
    if df.empty:
        raise ValueError(f"Scanner {scanner_id}: input DataFrame is empty")

    id_col       = df.columns[0]
    wn_cols      = list(df.columns[1:])
    channel_cols = make_channel_columns(len(wn_cols))

    decoded_pairs = [
        decode_reading_id(val) for val in df[id_col].tolist()
    ]
    sample_ids  = [pair[0] for pair in decoded_pairs]
    repeats     = [pair[1] for pair in decoded_pairs]
    reading_ids = [
        sample_id * 10 + repeat for sample_id, repeat in zip(sample_ids, repeats)
    ]

    spectra         = df[wn_cols].copy()
    spectra.columns = channel_cols

    meta = pd.DataFrame(
        {
            "scanner_id" : np.full  (len(df)     , int(scanner_id) , dtype=int),
            "reading_id" : np.array (reading_ids                   , dtype=int),
            "sample_id"  : np.array (sample_ids                    , dtype=int),
            "repeat"     : np.array (repeats                       , dtype=int),
        }
    )

    return pd.concat([meta, spectra.reset_index(drop=True)], axis=1)


def decode_all_scanners(
    scanners: dict[int, tuple[pd.DataFrame, np.ndarray]],
) -> tuple[pd.DataFrame, dict[int, np.ndarray], list[str]]:
    """Decode all scanners into one combined DataFrame plus per-scanner wavenumber grids."""
    if not scanners:
        raise ValueError("No scanners provided to decode_all_scanners")

    frames      : list[pd.DataFrame]    = []
    grids       : dict[int, np.ndarray] = {}
    channel_cols: list[str] | None      = None

    for scanner_id, (df, wavenumbers) in sorted(scanners.items()):
        decoded = decode_scanner_readings(df, scanner_id = scanner_id)
        current_channels = [col for col in decoded.columns if col.startswith("ch_")]
        if channel_cols is None:
            channel_cols = current_channels
        elif len(current_channels) != len(channel_cols):
            raise ValueError(
                f"Scanner {scanner_id} has {len(current_channels)} channels, "
                f"expected {len(channel_cols)}"
            )
        frames.append(decoded)
        grids[int(scanner_id)] = wavenumbers

    combined = pd.concat(frames, axis=0, ignore_index=True)
    assert channel_cols is not None
    return combined, grids, channel_cols
