"""Spectral Space Transformation (SST) and paired scanner transfer evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.step_2.baseline_and_change import (
    apply_absorbance_transform,
    compute_regression_metrics,
)
from src.step_3.select_standards import (
    build_source_sample_spectra,
    select_kennard_stone_standards,
)


class SSTTransfer:
    """Mean-centered Spectral Space Transformation (SST) using paired standards.

    Learns a shared SVD subspace on [X_source - mean_a, X_target - mean_b], then maps
    target spectra into the source spectral space while preserving target residuals
    orthogonal to the shared subspace.
    """

    def __init__(self, n_components: int = 2, rcond: float = 1e-10) -> None:
        if n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {n_components}")
        if rcond <= 0:
            raise ValueError(f"rcond must be positive, got {rcond}")
        self.n_components = int(n_components)
        self.rcond = float(rcond)
        self.mean_a_: np.ndarray | None = None
        self.mean_b_: np.ndarray | None = None
        self.p_a_: np.ndarray | None = None
        self.p_b_: np.ndarray | None = None
        self.pinv_pb_t_: np.ndarray | None = None
        self.effective_n_components_: int | None = None
        self.n_channels_: int | None = None

    def fit(self, x_source: np.ndarray, x_target: np.ndarray) -> "SSTTransfer":
        """Fit SST from paired standard spectra (x_source: A, x_target: B)."""
        xa = np.asarray(x_source, dtype=float)
        xb = np.asarray(x_target, dtype=float)

        if xa.ndim != 2 or xb.ndim != 2:
            raise ValueError(f"Expected 2D arrays, got {xa.shape} and {xb.shape}")
        if xa.shape != xb.shape:
            raise ValueError(
                f"Paired standard matrices must have identical shape, got {xa.shape} vs {xb.shape}"
            )
        if xa.shape[0] < 2:
            raise ValueError(
                f"Mean-centered SST requires at least 2 standards, got {xa.shape[0]}"
            )
        if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
            raise ValueError("Standard spectra contain non-finite values")

        n_samples, n_channels = xa.shape
        mean_a = np.mean(xa, axis=0, keepdims=True)
        mean_b = np.mean(xb, axis=0, keepdims=True)

        da = xa - mean_a
        db = xb - mean_b
        combined = np.hstack([da, db])

        # Centered combined matrix of m standards has rank at most m - 1.
        max_rank = min(n_samples - 1, n_channels)
        effective_k = min(self.n_components, max_rank)
        if effective_k < 1:
            raise ValueError("Insufficient rank to fit SST")

        _, _, vt = np.linalg.svd(combined, full_matrices=False)
        vt_k = vt[:effective_k, :]

        p_a = vt_k[:, :n_channels].T
        p_b = vt_k[:, n_channels:].T
        pinv_pb_t = np.linalg.pinv(p_b.T, rcond=self.rcond)

        self.mean_a_ = mean_a
        self.mean_b_ = mean_b
        self.p_a_ = p_a
        self.p_b_ = p_b
        self.pinv_pb_t_ = pinv_pb_t
        self.effective_n_components_ = effective_k
        self.n_channels_ = n_channels
        return self

    def transform(self, x_target: np.ndarray) -> np.ndarray:
        """Transform target-scanner spectra into the source-scanner spectral space."""
        if (
            self.mean_a_ is None
            or self.mean_b_ is None
            or self.p_a_ is None
            or self.p_b_ is None
            or self.pinv_pb_t_ is None
            or self.n_channels_ is None
        ):
            raise RuntimeError("SSTTransfer must be fitted before calling transform")

        xb = np.asarray(x_target, dtype=float)
        if xb.ndim != 2 or xb.shape[1] != self.n_channels_:
            raise ValueError(
                f"Expected shape (n, {self.n_channels_}), got {xb.shape}"
            )
        if not np.all(np.isfinite(xb)):
            raise ValueError("Target spectra contain non-finite values")

        dx_b = xb - self.mean_b_
        scores = dx_b @ self.pinv_pb_t_
        return self.mean_a_ + dx_b + scores @ (self.p_a_.T - self.p_b_.T)


def load_step2_selected_models(model_dir: Path) -> dict[str, Any]:
    """Load Step 2 selected model manifest and fitted per-fold PLS estimators."""
    manifest_path = model_dir / "selected_models_params.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Step 2 model manifest not found: {manifest_path}. Run scripts/step_2.py first."
        )

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    estimators: dict[tuple[str, int], Any] = {}
    for target, target_info in manifest["per_target"].items():
        for fold_entry in target_info["folds"]:
            fold_id = int(fold_entry["fold"])
            model_path = model_dir / fold_entry["model_file"]
            if not model_path.is_file():
                raise FileNotFoundError(f"Saved model file not found: {model_path}")
            estimators[(target, fold_id)] = joblib.load(model_path)

    return {"manifest": manifest, "estimators": estimators}


def predict_with_source_model(
    estimator: Any,
    spectra: np.ndarray,
    preprocessing: str,
    absorbance_reference_scale: float = 100.0,
) -> np.ndarray:
    """Apply fixed Step 2 preprocessing and PLS estimator without refitting."""
    arr = np.asarray(spectra, dtype=float)
    if preprocessing == "raw":
        x_in = arr
    elif preprocessing == "absorbance":
        x_in = apply_absorbance_transform(arr, reference_scale=absorbance_reference_scale)
    else:
        raise ValueError(f"Unsupported preprocessing '{preprocessing}'")
    return estimator.predict(x_in).ravel()


def get_scanner_averaged_samples(
    labeled_df: pd.DataFrame,
    scanner_id: int,
    channel_cols: list[str],
    target_cols: list[str],
) -> pd.DataFrame:
    """Average the 3 repeats per labeled sample on one specific scanner."""
    sub = labeled_df.loc[labeled_df["scanner_id"] == int(scanner_id)].copy()
    if sub.empty:
        raise ValueError(f"No labeled scans found for scanner_id={scanner_id}")

    for target in target_cols:
        nunique_per_sample = sub.groupby("sample_id")[target].nunique(dropna=False)
        bad = nunique_per_sample[nunique_per_sample != 1]
        if not bad.empty:
            raise ValueError(
                f"Scanner {scanner_id}: inconsistent '{target}' values for {bad.index.tolist()}"
            )

    grouped = sub.groupby("sample_id", sort=True)
    spectral_means = grouped[channel_cols].mean()
    target_meta = grouped[target_cols].first()
    repeat_counts = grouped["repeat"].count().rename("n_repeats")

    averaged = pd.concat([target_meta, repeat_counts, spectral_means], axis=1).reset_index()
    averaged["scanner_id"] = int(scanner_id)
    return averaged.sort_values("sample_id").reset_index(drop=True)


def _index_spectra_by_sample(
    scanner_avg_df: pd.DataFrame,
    sample_ids: list[int],
    channel_cols: list[str],
) -> np.ndarray:
    """Extract spectra matrix ordered to match sample_ids exactly."""
    indexed = scanner_avg_df.set_index("sample_id")
    missing = [sid for sid in sample_ids if sid not in indexed.index]
    if missing:
        raise KeyError(f"Missing sample_ids {missing} in scanner DataFrame")
    return indexed.loc[sample_ids, channel_cols].to_numpy(dtype=float)


def evaluate_scanner_transfer(
    source_avg_df: pd.DataFrame,
    comparison_scanner_df: pd.DataFrame,
    sst_ref_scanner_df: pd.DataFrame,
    target_scanner_df: pd.DataFrame,
    step2_bundle: dict[str, Any],
    channel_cols: list[str],
    target_cols: list[str],
    n_standards: int = 6,
    sst_n_components: int = 2,
    comparison_scanner_id: int = 3,
    target_scanner_id: int = 41,
) -> dict[str, Any]:
    """Compare comparison scanner unchanged, target unchanged, and target SST per fold."""
    manifest = step2_bundle["manifest"]
    estimators = step2_bundle["estimators"]
    absorbance_scale = float(manifest["absorbance_reference_scale"])
    splits = manifest["splits"]

    standards_manifest: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []

    for split in splits:
        fold_id = int(split["fold"])
        train_ids = [int(s) for s in split["train_sample_ids"]]
        val_ids = [int(s) for s in split["val_sample_ids"]]

        if not set(train_ids).isdisjoint(set(val_ids)):
            raise AssertionError(f"Fold {fold_id}: train/val overlap detected")

        # Select standards strictly from source calibration samples (zero target/val leakage).
        ordered_train_ids, train_source_spectra = build_source_sample_spectra(
            source_avg_df=source_avg_df,
            sample_ids=train_ids,
            channel_cols=channel_cols,
        )
        standard_ids = select_kennard_stone_standards(
            spectra=train_source_spectra,
            sample_ids=ordered_train_ids,
            n_standards=n_standards,
        )
        if not set(standard_ids).issubset(set(train_ids)):
            raise AssertionError(f"Fold {fold_id}: selected standards outside train set")

        x_std_a = _index_spectra_by_sample(sst_ref_scanner_df, standard_ids, channel_cols)
        x_std_b = _index_spectra_by_sample(target_scanner_df, standard_ids, channel_cols)

        sst = SSTTransfer(n_components=sst_n_components).fit(x_std_a, x_std_b)

        x_val_cmp = _index_spectra_by_sample(comparison_scanner_df, val_ids, channel_cols)
        x_val_b = _index_spectra_by_sample(target_scanner_df, val_ids, channel_cols)
        x_val_b_corr = sst.transform(x_val_b)

        val_ref_targets = target_scanner_df.set_index("sample_id").loc[val_ids, target_cols]

        standards_manifest.append(
            {
                "fold": fold_id,
                "n_standards": len(standard_ids),
                "sst_requested_components": int(sst_n_components),
                "sst_effective_components": int(sst.effective_n_components_ or 0),
                "standard_sample_ids": ",".join(str(s) for s in standard_ids),
                "val_sample_ids": ",".join(str(s) for s in val_ids),
            }
        )

        for target in target_cols:
            target_cfg = manifest["per_target"][target]
            preproc = str(target_cfg["preprocessing"])
            estimator = estimators[(target, fold_id)]
            y_true = val_ref_targets[target].to_numpy(dtype=float)

            pred_cmp = predict_with_source_model(
                estimator, x_val_cmp, preprocessing=preproc, absorbance_reference_scale=absorbance_scale
            )
            pred_s41_raw = predict_with_source_model(
                estimator, x_val_b, preprocessing=preproc, absorbance_reference_scale=absorbance_scale
            )
            pred_s41_sst = predict_with_source_model(
                estimator,
                x_val_b_corr,
                preprocessing=preproc,
                absorbance_reference_scale=absorbance_scale,
            )

            method_preds = [
                (int(comparison_scanner_id), "unchanged", pred_cmp),
                (int(target_scanner_id), "unchanged", pred_s41_raw),
                (int(target_scanner_id), "sst", pred_s41_sst),
            ]
            for sid, method, y_pred in method_preds:
                prediction_frames.append(
                    pd.DataFrame(
                        {
                            "target": target,
                            "fold": fold_id,
                            "sample_id": val_ids,
                            "scanner_id": sid,
                            "method": method,
                            "y_true": y_true,
                            "y_pred": y_pred,
                            "error": y_pred - y_true,
                            "pred_vs_ref_scanner": y_pred - pred_cmp,
                        }
                    )
                )

    oof_df = pd.concat(prediction_frames, axis=0, ignore_index=True)

    summary_rows: list[dict[str, Any]] = []
    for (target, scanner_id, method), grp in oof_df.groupby(
        ["target", "scanner_id", "method"], sort=False
    ):
        metrics = compute_regression_metrics(
            grp["y_true"].to_numpy(dtype=float),
            grp["y_pred"].to_numpy(dtype=float),
        )
        rmsd_vs_ref_scanner = float(
            np.sqrt(np.mean((grp["pred_vs_ref_scanner"].to_numpy(dtype=float)) ** 2))
        )
        mean_diff_vs_ref_scanner = float(
            np.mean(grp["pred_vs_ref_scanner"].to_numpy(dtype=float))
        )
        summary_rows.append(
            {
                "target": target,
                "scanner_id": int(scanner_id),
                "method": method,
                "n_samples": metrics["n_predictions"],
                "rmsep": metrics["rmsep"],
                "mae": metrics["mae"],
                "mean_signed_error": metrics["mean_signed_error"],
                "r2": metrics["r2"],
                f"rmsd_vs_scanner_{comparison_scanner_id}": rmsd_vs_ref_scanner,
                f"mean_diff_vs_scanner_{comparison_scanner_id}": mean_diff_vs_ref_scanner,
            }
        )

    return {
        "standards_manifest": pd.DataFrame(standards_manifest),
        "oof_transfer_predictions": oof_df,
        "transfer_summary": pd.DataFrame(summary_rows),
    }


def save_transfer_plots(
    output_dir: Path,
    oof_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    target_cols: list[str],
    ref_scanner_id: int = 3,
    target_scanner_id: int = 41,
) -> list[Path]:
    """Save paired prediction comparison plots for Scanner 3 vs Scanner 41."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # Plot 1: Predicted vs Reference (Scanner 3 unchanged, Scanner 41 unchanged, Scanner 41 SST)
    series_specs = [
        (ref_scanner_id, "unchanged", f"Scanner {ref_scanner_id} (Unchanged)", "tab:blue", "o"),
        (target_scanner_id, "unchanged", f"Scanner {target_scanner_id} (Unchanged)", "tab:red", "x"),
        (target_scanner_id, "sst", f"Scanner {target_scanner_id} (SST)", "tab:green", "^"),
    ]

    fig, axes = plt.subplots(1, len(target_cols), figsize=(6.2 * len(target_cols), 5.0))
    if len(target_cols) == 1:
        axes = [axes]

    for ax, target in zip(axes, target_cols):
        t_df = oof_df.loc[oof_df["target"] == target]
        ymin = float(min(t_df["y_true"].min(), t_df["y_pred"].min()))
        ymax = float(max(t_df["y_true"].max(), t_df["y_pred"].max()))
        pad = 0.04 * (ymax - ymin) if ymax > ymin else 1.0
        lims = [ymin - pad, ymax + pad]

        for sid, method, label, color, marker in series_specs:
            sub = t_df.loc[(t_df["scanner_id"] == sid) & (t_df["method"] == method)]
            m = compute_regression_metrics(
                sub["y_true"].to_numpy(dtype=float),
                sub["y_pred"].to_numpy(dtype=float),
            )
            ax.scatter(
                sub["y_true"],
                sub["y_pred"],
                c=color,
                marker=marker,
                s=42,
                alpha=0.82,
                label=f"{label} (RMSEP={m['rmsep']:.2f})",
            )

        ax.plot(lims, lims, "k--", linewidth=1.0, label="1:1")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("Reference (%)")
        ax.set_ylabel("Predicted (%)")
        ax.set_title(f"{target}: Paired Transfer Comparison")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    scatter_path = output_dir / "paired_predictions_scanner3_vs_41.png"
    fig.savefig(scatter_path, dpi=150)
    plt.close(fig)
    saved_paths.append(scatter_path)

    # Plot 2: Bar comparison of RMSEP and MAE
    fig, axes = plt.subplots(1, len(target_cols), figsize=(6.2 * len(target_cols), 4.5))
    if len(target_cols) == 1:
        axes = [axes]

    for ax, target in zip(axes, target_cols):
        sub = summary_df.loc[summary_df["target"] == target]
        ordered = []
        labels = []
        for sid, method, label, _, _ in series_specs:
            row = sub.loc[(sub["scanner_id"] == sid) & (sub["method"] == method)].iloc[0]
            ordered.append(row)
            labels.append(label)
        ordered_df = pd.DataFrame(ordered)

        x = np.arange(len(labels))
        width = 0.35
        ax.bar(x - width / 2, ordered_df["rmsep"], width, label="RMSEP")
        ax.bar(x + width / 2, ordered_df["mae"], width, label="MAE")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=12)
        ax.set_ylabel("Error (percentage points)")
        ax.set_title(f"{target}: Transfer Error Summary")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    bar_path = output_dir / "transfer_error_comparison.png"
    fig.savefig(bar_path, dpi=150)
    plt.close(fig)
    saved_paths.append(bar_path)

    return saved_paths
