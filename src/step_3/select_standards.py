"""Select paired transfer standards using source calibration data alone."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_source_sample_spectra(
    source_avg_df: pd.DataFrame,
    sample_ids: list[int],
    channel_cols: list[str],
) -> tuple[list[int], np.ndarray]:
    """Compute one mean source spectrum per sample across the source scanners."""
    subset = source_avg_df.loc[source_avg_df["sample_id"].isin(sample_ids)]
    if subset.empty:
        raise ValueError("No source spectra found for the requested sample_ids")

    grouped = (
        subset.groupby("sample_id", sort=True)[channel_cols]
        .mean()
        .reindex(sorted(int(s) for s in sample_ids))
    )
    if grouped.isna().any().any():
        missing = grouped.index[grouped.isna().any(axis=1)].tolist()
        raise ValueError(f"Missing source spectra for sample_ids: {missing}")

    ordered_ids = [int(s) for s in grouped.index.tolist()]
    return ordered_ids, grouped.to_numpy(dtype=float)


def select_kennard_stone_standards(
    spectra: np.ndarray,
    sample_ids: list[int],
    n_standards: int = 6,
) -> list[int]:
    """Select representative standards spanning the spectral space via Kennard-Stone.

    Starts from the sample farthest from the spectral centroid, then iteratively adds
    the candidate maximizing its minimum Euclidean distance to already-selected standards.
    Ties break deterministically by lowest sample_id.
    """
    arr = np.asarray(spectra, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D spectra array, got shape {arr.shape}")
    if len(sample_ids) != arr.shape[0]:
        raise ValueError(
            f"Length mismatch: len(sample_ids)={len(sample_ids)} vs spectra rows={arr.shape[0]}"
        )
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Duplicate sample_ids passed to select_kennard_stone_standards")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values in spectra passed to Kennard-Stone")
    if n_standards < 1 or n_standards > arr.shape[0]:
        raise ValueError(
            f"n_standards={n_standards} must be between 1 and {arr.shape[0]}"
        )

    ids = [int(s) for s in sample_ids]
    centroid = np.mean(arr, axis=0, keepdims=True)
    centroid_dists = np.linalg.norm(arr - centroid, axis=1)

    # Deterministic tie-breaking: maximize distance, break ties by smallest sample_id.
    first_idx = max(range(len(ids)), key=lambda i: (round(float(centroid_dists[i]), 12), -ids[i]))
    selected_indices = [first_idx]
    remaining = set(range(len(ids))) - {first_idx}

    pairwise_dists = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=2)

    while len(selected_indices) < n_standards:
        best_idx = max(
            remaining,
            key=lambda cand: (
                round(float(min(pairwise_dists[cand, sel] for sel in selected_indices)), 12),
                -ids[cand],
            ),
        )
        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    return [ids[i] for i in selected_indices]
