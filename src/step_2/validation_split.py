"""Validation split design and sample-level aggregation for Step 2."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def filter_source_labeled_scans(
    labeled_df: pd.DataFrame,
    source_scanners: list[int],
) -> pd.DataFrame:
    """Filter labeled scans strictly to the designated source scanners."""
    allowed = {int(s) for s in source_scanners}
    filtered = labeled_df.loc[labeled_df["scanner_id"].isin(allowed)].copy()
    if filtered.empty:
        raise ValueError(f"No labeled scans found for source scanners {sorted(allowed)}")
    return filtered.sort_values(["scanner_id", "sample_id", "repeat"]).reset_index(drop=True)


def average_repeats_per_sample_scanner(
    scan_df: pd.DataFrame,
    channel_cols: list[str],
    target_cols: list[str],
) -> pd.DataFrame:
    """Average repeat scans for each (scanner_id, sample_id) pair.

    Verifies that target values are identical across repeats of each sample.
    """
    if scan_df.empty:
        raise ValueError("Input scan_df is empty")

    for target in target_cols:
        nunique_per_sample = scan_df.groupby("sample_id")[target].nunique(dropna=False)
        inconsistent = nunique_per_sample[nunique_per_sample != 1]
        if not inconsistent.empty:
            raise ValueError(
                f"Inconsistent target '{target}' across repeats for sample IDs: "
                f"{inconsistent.index.tolist()}"
            )

    grouped = scan_df.groupby(["scanner_id", "sample_id"], sort=True)
    spectral_means = grouped[channel_cols].mean()
    target_meta = grouped[target_cols].first()
    repeat_counts = grouped["repeat"].count().rename("n_repeats")

    averaged = pd.concat([target_meta, repeat_counts, spectral_means], axis=1).reset_index()
    return averaged.sort_values(["scanner_id", "sample_id"]).reset_index(drop=True)


def create_grouped_sample_splits(
    sample_ids: list[int] | np.ndarray,
    n_splits: int = 6,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Create non-overlapping K-fold splits over unique physical sample IDs."""
    unique_ids = np.array(sorted({int(sid) for sid in sample_ids}), dtype=int)
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    if n_splits > len(unique_ids):
        raise ValueError(
            f"n_splits={n_splits} exceeds unique sample count ({len(unique_ids)})"
        )

    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits: list[dict[str, Any]] = []

    for fold_idx, (train_pos, val_pos) in enumerate(splitter.split(unique_ids), start=1):
        train_ids = sorted(int(x) for x in unique_ids[train_pos])
        val_ids = sorted(int(x) for x in unique_ids[val_pos])

        if not set(train_ids).isdisjoint(set(val_ids)):
            raise AssertionError(f"Fold {fold_idx} has overlapping train/val sample IDs")

        splits.append(
            {
                "fold": fold_idx,
                "train_sample_ids": train_ids,
                "val_sample_ids": val_ids,
                "n_train_samples": len(train_ids),
                "n_val_samples": len(val_ids),
            }
        )

    return splits


def verify_split_disjointness(
    df: pd.DataFrame,
    splits: list[dict[str, Any]],
) -> pd.DataFrame:
    """Verify zero sample-ID overlap on the dataset across all repeats and scanners."""
    rows: list[dict[str, Any]] = []
    all_val_samples: list[int] = []

    for split in splits:
        train_set = set(split["train_sample_ids"])
        val_set = set(split["val_sample_ids"])

        train_rows = df.loc[df["sample_id"].isin(train_set)]
        val_rows = df.loc[df["sample_id"].isin(val_set)]

        row_train_ids = set(int(x) for x in train_rows["sample_id"].unique())
        row_val_ids = set(int(x) for x in val_rows["sample_id"].unique())
        overlap = sorted(row_train_ids & row_val_ids)
        if overlap:
            raise AssertionError(
                f"Fold {split['fold']} has overlapping row-level sample IDs: {overlap}"
            )

        all_val_samples.extend(sorted(row_val_ids))
        rows.append(
            {
                "fold": int(split["fold"]),
                "n_train_samples": len(row_train_ids),
                "n_val_samples": len(row_val_ids),
                "n_train_rows": int(len(train_rows)),
                "n_val_rows": int(len(val_rows)),
                "overlap_sample_count": len(overlap),
                "train_sample_ids": ",".join(str(x) for x in sorted(row_train_ids)),
                "val_sample_ids": ",".join(str(x) for x in sorted(row_val_ids)),
            }
        )

    unique_dataset_ids = sorted(int(x) for x in df["sample_id"].unique())
    if sorted(all_val_samples) != unique_dataset_ids:
        raise AssertionError(
            "Out-of-fold validation samples do not partition the full sample set cleanly"
        )

    return pd.DataFrame(rows)
