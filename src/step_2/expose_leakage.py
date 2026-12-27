"""Expose data leakage via random scan-level splits vs grouped sample splits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

from src.step_2.baseline_and_change import compute_regression_metrics


def run_leakage_diagnostic(
    scan_df: pd.DataFrame,
    grouped_splits: list[dict[str, Any]],
    channel_cols: list[str],
    target_cols: list[str],
    n_components: int = 10,
    pls_scale: bool = False,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Compare a deliberately flawed random scan split against a grouped sample split.

    Both splits evaluate the exact same scan-level PLS model capacity on the unaveraged
    source scans. Keep this diagnostic strictly out of model selection.
    """
    if scan_df.empty:
        raise ValueError("Input scan_df is empty")

    n_folds = len(grouped_splits)
    if n_folds < 2:
        raise ValueError(f"Need at least 2 folds, got {n_folds}")

    # Build random scan-level KFold splits over individual rows.
    random_kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    random_row_splits = [
        (fold_idx, tr_idx, va_idx)
        for fold_idx, (tr_idx, va_idx) in enumerate(random_kf.split(scan_df), start=1)
    ]

    # Validate n_components against minimum training rows across both split schemes.
    min_random_train = min(len(tr_idx) for _, tr_idx, _ in random_row_splits)
    min_grouped_train = min(
        int(scan_df["sample_id"].isin(split["train_sample_ids"]).sum())
        for split in grouped_splits
    )
    max_feasible = min(min_random_train - 1, min_grouped_train - 1, len(channel_cols))
    if n_components < 1 or n_components > max_feasible:
        raise ValueError(
            f"leakage_n_components={n_components} out of valid range [1, {max_feasible}]"
        )

    x_all = scan_df[channel_cols].to_numpy(dtype=float)
    sample_all = scan_df["sample_id"].to_numpy(dtype=int)

    fold_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for target in target_cols:
        y_all = scan_df[target].to_numpy(dtype=float)

        for split_strategy in ("random_scan_split", "grouped_sample_split"):
            oof_pred = np.empty(len(scan_df), dtype=float)
            shared_counts: list[int] = []

            if split_strategy == "random_scan_split":
                iterator = [
                    (fold_idx, tr_idx, va_idx)
                    for fold_idx, tr_idx, va_idx in random_row_splits
                ]
            else:
                iterator = [
                    (
                        int(split["fold"]),
                        np.flatnonzero(
                            scan_df["sample_id"].isin(split["train_sample_ids"]).to_numpy()
                        ),
                        np.flatnonzero(
                            scan_df["sample_id"].isin(split["val_sample_ids"]).to_numpy()
                        ),
                    )
                    for split in grouped_splits
                ]

            for fold_idx, tr_idx, va_idx in iterator:
                train_samples = set(int(x) for x in sample_all[tr_idx])
                val_samples = set(int(x) for x in sample_all[va_idx])
                shared_samples = sorted(train_samples & val_samples)
                shared_counts.append(len(shared_samples))

                if split_strategy == "grouped_sample_split" and shared_samples:
                    raise AssertionError(
                        f"Grouped split leaked sample IDs in fold {fold_idx}: {shared_samples}"
                    )

                model = PLSRegression(n_components=n_components, scale=pls_scale)
                model.fit(x_all[tr_idx], y_all[tr_idx])
                preds = model.predict(x_all[va_idx]).ravel()
                oof_pred[va_idx] = preds

                fold_metrics = compute_regression_metrics(y_all[va_idx], preds)
                fold_rows.append(
                    {
                        "target": target,
                        "split_strategy": split_strategy,
                        "fold": fold_idx,
                        "n_train_scans": int(len(tr_idx)),
                        "n_val_scans": int(len(va_idx)),
                        "shared_sample_ids_count": len(shared_samples),
                        "shared_sample_ids": ",".join(str(x) for x in shared_samples),
                        **fold_metrics,
                    }
                )

            overall = compute_regression_metrics(y_all, oof_pred)
            summary_rows.append(
                {
                    "target": target,
                    "split_strategy": split_strategy,
                    "n_components": int(n_components),
                    "mean_shared_sample_ids": float(np.mean(shared_counts)),
                    "min_shared_sample_ids": int(np.min(shared_counts)),
                    "max_shared_sample_ids": int(np.max(shared_counts)),
                    "total_unique_samples": int(scan_df["sample_id"].nunique()),
                    **overall,
                }
            )

    return {
        "leakage_fold_results": pd.DataFrame(fold_rows),
        "leakage_summary": pd.DataFrame(summary_rows),
    }


def save_leakage_plot(
    output_dir: Path,
    leakage_summary: pd.DataFrame,
    target_cols: list[str],
) -> Path:
    """Save visual comparison of random scan split vs grouped sample split RMSEP."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))

    x = np.arange(len(target_cols))
    width = 0.35

    random_vals = [
        float(
            leakage_summary.loc[
                (leakage_summary["target"] == t)
                & (leakage_summary["split_strategy"] == "random_scan_split"),
                "rmsep",
            ].iloc[0]
        )
        for t in target_cols
    ]
    grouped_vals = [
        float(
            leakage_summary.loc[
                (leakage_summary["target"] == t)
                & (leakage_summary["split_strategy"] == "grouped_sample_split"),
                "rmsep",
            ].iloc[0]
        )
        for t in target_cols
    ]

    ax.bar(x - width / 2, random_vals, width, label="Flawed Random Scan Split (Leaky)")
    ax.bar(x + width / 2, grouped_vals, width, label="Grouped Sample Split (Honest)")
    ax.set_xticks(x)
    ax.set_xticklabels(target_cols)
    ax.set_ylabel("Scan-Level RMSEP (percentage points)")
    ax.set_title("Data Leakage Diagnostic: Random Scan Split vs Grouped Split")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    plot_path = output_dir / "leakage_diagnostic.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path
