"""Leave-one-standard-out sensitivity analysis for Step 3."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.step_2.baseline_and_change import compute_regression_metrics
from src.step_3.transfer_calibration import (
    SSTTransfer,
    _index_spectra_by_sample,
    predict_with_source_model,
)


def evaluate_leave_one_standard_out(
    ref_scanner_df: pd.DataFrame,
    target_scanner_df: pd.DataFrame,
    step2_bundle: dict[str, Any],
    standards_manifest: pd.DataFrame,
    full_oof_df: pd.DataFrame,
    channel_cols: list[str],
    target_cols: list[str],
    sst_n_components: int = 2,
    target_scanner_id: int = 41,
) -> dict[str, pd.DataFrame]:
    """Repeat SST correction after removing each selected standard in turn.

    Keeps the source model fixed and compares 5-standard runs against the 6-standard
    reference on each fold, as well as the worst-case vs average impact across folds.
    """
    manifest = step2_bundle["manifest"]
    estimators = step2_bundle["estimators"]
    absorbance_scale = float(manifest["absorbance_reference_scale"])

    full_s41 = full_oof_df.loc[
        (full_oof_df["scanner_id"] == int(target_scanner_id))
        & (full_oof_df["method"] == "sst")
    ]
    full_unchanged = full_oof_df.loc[
        (full_oof_df["scanner_id"] == int(target_scanner_id))
        & (full_oof_df["method"] == "unchanged")
    ]

    drop_fold_rows: list[dict[str, Any]] = []
    drop_pred_frames: list[pd.DataFrame] = []

    for _, m_row in standards_manifest.sort_values("fold").iterrows():
        fold_id = int(m_row["fold"])
        std_ids = [int(s) for s in str(m_row["standard_sample_ids"]).split(",") if s]
        val_ids = [int(s) for s in str(m_row["val_sample_ids"]).split(",") if s]

        if len(std_ids) < 3:
            raise ValueError(
                f"Fold {fold_id}: need at least 3 standards for leave-one-out SST, got {len(std_ids)}"
            )

        x_val_b = _index_spectra_by_sample(target_scanner_df, val_ids, channel_cols)
        val_ref_targets = target_scanner_df.set_index("sample_id").loc[val_ids, target_cols]

        for drop_rank, dropped_id in enumerate(std_ids, start=1):
            kept_ids = [sid for sid in std_ids if sid != dropped_id]
            x_std_a = _index_spectra_by_sample(ref_scanner_df, kept_ids, channel_cols)
            x_std_b = _index_spectra_by_sample(target_scanner_df, kept_ids, channel_cols)

            sst = SSTTransfer(n_components=sst_n_components).fit(x_std_a, x_std_b)
            x_val_b_corr = sst.transform(x_val_b)

            for target in target_cols:
                preproc = str(manifest["per_target"][target]["preprocessing"])
                estimator = estimators[(target, fold_id)]
                y_true = val_ref_targets[target].to_numpy(dtype=float)

                y_pred = predict_with_source_model(
                    estimator,
                    x_val_b_corr,
                    preprocessing=preproc,
                    absorbance_reference_scale=absorbance_scale,
                )
                metrics = compute_regression_metrics(y_true, y_pred)

                full_fold = full_s41.loc[
                    (full_s41["target"] == target) & (full_s41["fold"] == fold_id)
                ]
                full_metrics = compute_regression_metrics(
                    full_fold["y_true"].to_numpy(dtype=float),
                    full_fold["y_pred"].to_numpy(dtype=float),
                )

                drop_fold_rows.append(
                    {
                        "target": target,
                        "fold": fold_id,
                        "dropped_rank": drop_rank,
                        "dropped_standard_id": dropped_id,
                        "n_kept_standards": len(kept_ids),
                        "sst_effective_components": int(sst.effective_n_components_ or 0),
                        "rmsep_5std": metrics["rmsep"],
                        "mae_5std": metrics["mae"],
                        "rmsep_6std": full_metrics["rmsep"],
                        "mae_6std": full_metrics["mae"],
                        "delta_rmsep": metrics["rmsep"] - full_metrics["rmsep"],
                        "delta_mae": metrics["mae"] - full_metrics["mae"],
                    }
                )

                drop_pred_frames.append(
                    pd.DataFrame(
                        {
                            "target": target,
                            "fold": fold_id,
                            "dropped_rank": drop_rank,
                            "dropped_standard_id": dropped_id,
                            "sample_id": val_ids,
                            "y_true": y_true,
                            "y_pred": y_pred,
                            "error": y_pred - y_true,
                        }
                    )
                )

    drop_fold_df = pd.DataFrame(drop_fold_rows)
    drop_preds_df = pd.concat(drop_pred_frames, axis=0, ignore_index=True)

    # Summarize sensitivity per standard sample ID (across folds where it served as a standard).
    per_standard_rows: list[dict[str, Any]] = []
    for (target, dropped_id), grp in drop_fold_df.groupby(
        ["target", "dropped_standard_id"], sort=True
    ):
        per_standard_rows.append(
            {
                "target": target,
                "dropped_standard_id": int(dropped_id),
                "folds_selected_count": int(len(grp)),
                "mean_delta_rmsep": float(grp["delta_rmsep"].mean()),
                "max_delta_rmsep": float(grp["delta_rmsep"].max()),
                "mean_delta_mae": float(grp["delta_mae"].mean()),
                "max_delta_mae": float(grp["delta_mae"].max()),
            }
        )
    per_standard_df = (
        pd.DataFrame(per_standard_rows)
        .sort_values(["target", "max_delta_rmsep"], ascending=[True, False])
        .reset_index(drop=True)
    )

    # Overall 6-std vs 5-std (mean across drop ranks + worst-case drop per fold) vs unchanged.
    overall_rows: list[dict[str, Any]] = []
    for target in target_cols:
        t_unch = full_unchanged.loc[full_unchanged["target"] == target]
        t_full = full_s41.loc[full_s41["target"] == target]
        t_drop_preds = drop_preds_df.loc[drop_preds_df["target"] == target]
        t_drop_folds = drop_fold_df.loc[drop_fold_df["target"] == target]

        unch_m = compute_regression_metrics(
            t_unch["y_true"].to_numpy(dtype=float),
            t_unch["y_pred"].to_numpy(dtype=float),
        )
        full_m = compute_regression_metrics(
            t_full["y_true"].to_numpy(dtype=float),
            t_full["y_pred"].to_numpy(dtype=float),
        )
        all_5std_m = compute_regression_metrics(
            t_drop_preds["y_true"].to_numpy(dtype=float),
            t_drop_preds["y_pred"].to_numpy(dtype=float),
        )

        # Worst-case dropped standard per fold: pick the drop_rank with highest RMSEP in each fold.
        worst_idx = t_drop_folds.groupby("fold")["rmsep_5std"].idxmax()
        worst_folds = t_drop_folds.loc[worst_idx, ["fold", "dropped_standard_id"]]
        worst_preds = t_drop_preds.merge(
            worst_folds, on=["fold", "dropped_standard_id"], how="inner"
        )
        worst_m = compute_regression_metrics(
            worst_preds["y_true"].to_numpy(dtype=float),
            worst_preds["y_pred"].to_numpy(dtype=float),
        )

        for label, m in [
            ("scanner_41_unchanged", unch_m),
            ("scanner_41_sst_6std", full_m),
            ("scanner_41_sst_5std_pooled", all_5std_m),
            ("scanner_41_sst_5std_worst_drop", worst_m),
        ]:
            overall_rows.append(
                {
                    "target": target,
                    "scenario": label,
                    "rmsep": m["rmsep"],
                    "mae": m["mae"],
                    "mean_signed_error": m["mean_signed_error"],
                    "beats_unchanged_rmsep": bool(m["rmsep"] < unch_m["rmsep"]),
                    "beats_unchanged_mae": bool(m["mae"] < unch_m["mae"]),
                }
            )

    return {
        "drop_fold_results": drop_fold_df,
        "drop_predictions": drop_preds_df,
        "per_standard_sensitivity": per_standard_df,
        "sensitivity_summary": pd.DataFrame(overall_rows),
    }


def save_sensitivity_plot(
    output_dir: Path,
    per_standard_df: pd.DataFrame,
    target_cols: list[str],
) -> Path:
    """Plot max and mean fold RMSEP change when each standard sample ID is dropped."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(target_cols), figsize=(6.8 * len(target_cols), 4.5))
    if len(target_cols) == 1:
        axes = [axes]

    for ax, target in zip(axes, target_cols):
        sub = per_standard_df.loc[per_standard_df["target"] == target].sort_values(
            "dropped_standard_id"
        )
        x = np.arange(len(sub))
        width = 0.36
        ax.bar(x - width / 2, sub["mean_delta_rmsep"], width, label="Mean delta RMSEP")
        ax.bar(x + width / 2, sub["max_delta_rmsep"], width, label="Max delta RMSEP")
        ax.axhline(0.0, color="black", linewidth=0.9, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(s)) for s in sub["dropped_standard_id"]], rotation=30)
        ax.set_xlabel("Dropped Standard Sample ID")
        ax.set_ylabel("RMSEP Change vs 6 Standards")
        ax.set_title(f"{target}: Value of Each Standard (Leave-One-Out)")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    plot_path = output_dir / "standard_sensitivity_leave_one_out.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path
