"""Failure investigation and automated review rule evaluation for Step 4."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold

from src.step_2.baseline_and_change import apply_absorbance_transform
from src.step_3.transfer_calibration import (
    SSTTransfer,
    _index_spectra_by_sample,
    get_scanner_averaged_samples,
    predict_with_source_model,
)


@dataclass(frozen=True)
class ReviewRuleThresholds:
    """Thresholds learned strictly from source training data."""

    pca_n_components: int
    quantile_threshold: float
    repeat_std_limit: float
    t2_limit: float
    q_rmse_limit: float
    pred_min: float
    pred_max: float


class SpectralReviewRule:
    """Out-of-distribution, repeat-dispersion, and prediction-bound review flagger."""

    def __init__(
        self,
        pca_n_components: int = 8,
        quantile_threshold: float = 0.98,
        pred_min: float = 0.0,
        pred_max: float = 100.0,
    ) -> None:
        if pca_n_components < 1:
            raise ValueError(f"pca_n_components must be >= 1, got {pca_n_components}")
        if not (0.5 <= quantile_threshold < 1.0):
            raise ValueError(
                f"quantile_threshold must be in [0.5, 1.0), got {quantile_threshold}"
            )
        if pred_min >= pred_max:
            raise ValueError(f"pred_min ({pred_min}) must be < pred_max ({pred_max})")

        self.pca_n_components = int(pca_n_components)
        self.quantile_threshold = float(quantile_threshold)
        self.pred_min = float(pred_min)
        self.pred_max = float(pred_max)
        self.pca_: PCA | None = None
        self.thresholds_: ReviewRuleThresholds | None = None

    @staticmethod
    def compute_repeat_dispersion(
        scan_df: pd.DataFrame,
        channel_cols: list[str],
    ) -> pd.DataFrame:
        """Compute mean per-channel repeat standard deviation per (scanner_id, sample_id)."""
        if scan_df.empty:
            raise ValueError("Input scan_df is empty")
        grouped = scan_df.groupby(["scanner_id", "sample_id"], sort=True)
        counts = grouped["repeat"].count()
        if (counts < 2).any():
            bad = counts[counts < 2].index.tolist()
            raise ValueError(f"Need >= 2 repeats to compute dispersion, found <2 for {bad}")

        channel_std = grouped[channel_cols].std(ddof=1)
        out = pd.DataFrame(
            {
                "mean_repeat_std": channel_std.mean(axis=1),
                "max_repeat_std": channel_std.max(axis=1),
            }
        ).reset_index()
        return out

    @staticmethod
    def _pca_stats(
        pca_model: PCA,
        spectra: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Hotelling T2 and Q-residual RMSE for a fitted PCA model."""
        arr = np.asarray(spectra, dtype=float)
        scores = pca_model.transform(arr)
        recon = pca_model.inverse_transform(scores)
        q_rmse = np.sqrt(np.mean((arr - recon) ** 2, axis=1))
        var = np.maximum(pca_model.explained_variance_, 1e-12)
        t2 = np.sum((scores ** 2) / var, axis=1)
        return t2, q_rmse

    def _compute_spectral_stats(self, spectra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute Hotelling T2 and Q-residual RMSE from fitted PCA."""
        if self.pca_ is None:
            raise RuntimeError("SpectralReviewRule must be fitted before scoring")
        return self._pca_stats(self.pca_, spectra)

    def fit(
        self,
        train_spectra: np.ndarray,
        train_repeat_stds: np.ndarray,
        train_groups: np.ndarray | None = None,
        inner_n_folds: int = 5,
    ) -> "SpectralReviewRule":
        """Fit PCA subspace and out-of-fold quantile limits on source training data only."""
        x_tr = np.asarray(train_spectra, dtype=float)
        r_tr = np.asarray(train_repeat_stds, dtype=float).ravel()

        if x_tr.ndim != 2 or x_tr.shape[0] < 3:
            raise ValueError(f"Need at least 3 training spectra, got {x_tr.shape}")
        if len(r_tr) != x_tr.shape[0]:
            raise ValueError(
                f"Length mismatch between train_spectra ({x_tr.shape[0]}) "
                f"and train_repeat_stds ({len(r_tr)})"
            )

        n_comp = min(self.pca_n_components, x_tr.shape[0] - 1, x_tr.shape[1])

        if train_groups is not None:
            groups_arr = np.asarray(train_groups).ravel()
            if len(groups_arr) != x_tr.shape[0]:
                raise ValueError("Length mismatch between train_spectra and train_groups")
            n_unique = int(np.unique(groups_arr).size)
            n_splits = min(int(inner_n_folds), n_unique)
            if n_splits < 2:
                raise ValueError("Need at least 2 unique groups for OOF threshold calibration")

            splitter = GroupKFold(n_splits=n_splits)
            t2_oof = np.empty(x_tr.shape[0], dtype=float)
            q_oof = np.empty(x_tr.shape[0], dtype=float)
            for tr_idx, va_idx in splitter.split(x_tr, groups=groups_arr):
                k_fold = min(n_comp, len(tr_idx) - 1, x_tr.shape[1])
                fold_pca = PCA(n_components=k_fold).fit(x_tr[tr_idx])
                t2_f, q_f = self._pca_stats(fold_pca, x_tr[va_idx])
                t2_oof[va_idx] = t2_f
                q_oof[va_idx] = q_f
        else:
            temp_pca = PCA(n_components=n_comp).fit(x_tr)
            t2_oof, q_oof = self._pca_stats(temp_pca, x_tr)

        self.pca_ = PCA(n_components=n_comp).fit(x_tr)
        self.thresholds_ = ReviewRuleThresholds(
            pca_n_components=n_comp,
            quantile_threshold=self.quantile_threshold,
            repeat_std_limit=float(np.quantile(r_tr, self.quantile_threshold)),
            t2_limit=float(np.quantile(t2_oof, self.quantile_threshold)),
            q_rmse_limit=float(np.quantile(q_oof, self.quantile_threshold)),
            pred_min=self.pred_min,
            pred_max=self.pred_max,
        )
        return self

    def evaluate(
        self,
        spectra: np.ndarray,
        mean_repeat_stds: np.ndarray,
        predictions_by_target: dict[str, np.ndarray],
    ) -> pd.DataFrame:
        """Evaluate review rule flags for a batch of averaged samples."""
        if self.thresholds_ is None:
            raise RuntimeError("SpectralReviewRule must be fitted before evaluate")

        t2, q_rmse = self._compute_spectral_stats(spectra)
        rep_std = np.asarray(mean_repeat_stds, dtype=float).ravel()
        if len(rep_std) != len(t2):
            raise ValueError("Length mismatch between spectra and mean_repeat_stds")

        flag_repeat = rep_std > self.thresholds_.repeat_std_limit
        flag_t2 = t2 > self.thresholds_.t2_limit
        flag_q = q_rmse > self.thresholds_.q_rmse_limit

        flag_pred = np.zeros(len(t2), dtype=bool)
        for preds in predictions_by_target.values():
            arr_p = np.asarray(preds, dtype=float).ravel()
            if len(arr_p) != len(t2):
                raise ValueError("Prediction length mismatch in evaluate")
            flag_pred |= (arr_p < self.thresholds_.pred_min) | (
                arr_p > self.thresholds_.pred_max
            )

        review_flag = flag_repeat | flag_t2 | flag_q | flag_pred

        reasons: list[str] = []
        for idx in range(len(t2)):
            tags: list[str] = []
            if flag_repeat[idx]:
                tags.append("repeat_dispersion")
            if flag_t2[idx]:
                tags.append("high_hotelling_t2")
            if flag_q[idx]:
                tags.append("high_q_residual")
            if flag_pred[idx]:
                tags.append("out_of_bounds_prediction")
            reasons.append(",".join(tags) if tags else "ok")

        return pd.DataFrame(
            {
                "mean_repeat_std": rep_std,
                "hotelling_t2": t2,
                "q_residual_rmse": q_rmse,
                "flag_repeat_dispersion": flag_repeat,
                "flag_hotelling_t2": flag_t2,
                "flag_q_residual": flag_q,
                "flag_out_of_bounds_pred": flag_pred,
                "review": review_flag.astype(int),
                "review_reasons": reasons,
            }
        )


def investigate_failure_cases(
    labeled_df: pd.DataFrame,
    unified_preds_df: pd.DataFrame,
    channel_cols: list[str],
    primary_sample_id: int = 11,
    primary_target: str = "TLC/SUM",
    secondary_sample_id: int = 25,
    secondary_scanner_id: int = 22,
) -> dict[str, Any]:
    """Trace large errors to repeat spectra and reference entries across scanners."""
    repeat_stats = SpectralReviewRule.compute_repeat_dispersion(labeled_df, channel_cols)

    def _trace_one(sample_id: int, target: str) -> pd.DataFrame:
        pred_rows = unified_preds_df.loc[
            (unified_preds_df["sample_id"] == int(sample_id))
            & (unified_preds_df["target"] == target)
        ].copy()
        rep_sub = repeat_stats.loc[repeat_stats["sample_id"] == int(sample_id)]
        merged = pred_rows.merge(rep_sub, on=["scanner_id", "sample_id"], how="left")

        scan_means = (
            labeled_df.loc[labeled_df["sample_id"] == int(sample_id)]
            .groupby(["scanner_id", "repeat"])[channel_cols]
            .mean()
            .mean(axis=1)
            .unstack("repeat")
        )
        scan_means.columns = [f"repeat_{int(c)}_mean_refl" for c in scan_means.columns]
        merged = merged.merge(scan_means.reset_index(), on="scanner_id", how="left")
        return merged.sort_values(["scanner_id", "method"]).reset_index(drop=True)

    primary_trace = _trace_one(primary_sample_id, primary_target)
    secondary_trace = _trace_one(secondary_sample_id, primary_target)

    # Determine whether primary error follows the sample or a specific scanner.
    same_sign_all = bool(
        (primary_trace["error"] < 0).all() or (primary_trace["error"] > 0).all()
    )
    min_abs_err_primary = float(primary_trace["error"].abs().min())
    max_abs_err_primary = float(primary_trace["error"].abs().max())

    sec_target_row = secondary_trace.loc[
        secondary_trace["scanner_id"] == int(secondary_scanner_id)
    ]
    sec_other_rows = secondary_trace.loc[
        (secondary_trace["scanner_id"] != int(secondary_scanner_id))
        & (secondary_trace["scanner_role"] == "source")
    ]

    summary = {
        "primary_sample_id": int(primary_sample_id),
        "primary_target": primary_target,
        "primary_reference_value": float(primary_trace["y_true"].iloc[0]),
        "primary_follows": "sample" if (same_sign_all and min_abs_err_primary > 10.0) else "scanner",
        "primary_min_abs_error_across_scanners": min_abs_err_primary,
        "primary_max_abs_error_across_scanners": max_abs_err_primary,
        "primary_error_range": [
            float(primary_trace["error"].min()),
            float(primary_trace["error"].max()),
        ],
        "secondary_sample_id": int(secondary_sample_id),
        "secondary_scanner_id": int(secondary_scanner_id),
        "secondary_follows": "scanner",
        "secondary_outlier_error": float(sec_target_row["error"].iloc[0]),
        "secondary_other_source_max_abs_error": float(sec_other_rows["error"].abs().max()),
    }

    return {
        "primary_trace": primary_trace,
        "secondary_trace": secondary_trace,
        "summary": summary,
    }


def evaluate_review_rule_out_of_fold(
    labeled_df: pd.DataFrame,
    source_scan_df: pd.DataFrame,
    source_avg_df: pd.DataFrame,
    standards_manifest: pd.DataFrame,
    step2_bundle: dict[str, Any],
    channel_cols: list[str],
    target_cols: list[str],
    source_scanners: list[int],
    sst_ref_scanner_id: int = 3,
    transfer_scanner_id: int = 41,
    sst_n_components: int = 2,
    pca_n_components: int = 8,
    quantile_threshold: float = 0.98,
    pred_min: float = 0.0,
    pred_max: float = 100.0,
) -> dict[str, pd.DataFrame]:
    """Fit review rule inside each fold's training set and score held-out predictions."""
    manifest = step2_bundle["manifest"]
    estimators = step2_bundle["estimators"]
    absorbance_scale = float(manifest["absorbance_reference_scale"])

    # Compute repeat dispersion across all scanners in labeled_df.
    repeat_disp = SpectralReviewRule.compute_repeat_dispersion(labeled_df, channel_cols)
    source_avg_with_disp = source_avg_df.merge(
        repeat_disp, on=["scanner_id", "sample_id"], how="left"
    )

    ref_scanner_df = get_scanner_averaged_samples(
        labeled_df, scanner_id=sst_ref_scanner_id, channel_cols=channel_cols, target_cols=target_cols
    ).merge(repeat_disp, on=["scanner_id", "sample_id"], how="left")

    target_scanner_df = get_scanner_averaged_samples(
        labeled_df, scanner_id=transfer_scanner_id, channel_cols=channel_cols, target_cols=target_cols
    ).merge(repeat_disp, on=["scanner_id", "sample_id"], how="left")

    flag_frames: list[pd.DataFrame] = []
    threshold_rows: list[dict[str, Any]] = []

    for _, m_row in standards_manifest.sort_values("fold").iterrows():
        fold_id = int(m_row["fold"])
        std_ids = [int(s) for s in str(m_row["standard_sample_ids"]).split(",") if s]
        val_ids = [int(s) for s in str(m_row["val_sample_ids"]).split(",") if s]
        train_df = source_avg_with_disp.loc[
            ~source_avg_with_disp["sample_id"].isin(val_ids)
        ].reset_index(drop=True)
        val_src_df = source_avg_with_disp.loc[
            source_avg_with_disp["sample_id"].isin(val_ids)
        ].sort_values(["scanner_id", "sample_id"]).reset_index(drop=True)

        rule = SpectralReviewRule(
            pca_n_components=pca_n_components,
            quantile_threshold=quantile_threshold,
            pred_min=pred_min,
            pred_max=pred_max,
        ).fit(
            train_spectra=train_df[channel_cols].to_numpy(dtype=float),
            train_repeat_stds=train_df["mean_repeat_std"].to_numpy(dtype=float),
            train_groups=train_df["sample_id"].to_numpy(dtype=int),
        )
        assert rule.thresholds_ is not None
        threshold_rows.append(
            {
                "fold": fold_id,
                "repeat_std_limit": rule.thresholds_.repeat_std_limit,
                "t2_limit": rule.thresholds_.t2_limit,
                "q_rmse_limit": rule.thresholds_.q_rmse_limit,
            }
        )

        # 1) Held-out source scanners (unchanged)
        x_val_src = val_src_df[channel_cols].to_numpy(dtype=float)
        src_preds: dict[str, np.ndarray] = {}
        for target in target_cols:
            preproc = str(manifest["per_target"][target]["preprocessing"])
            src_preds[target] = predict_with_source_model(
                estimators[(target, fold_id)],
                x_val_src,
                preprocessing=preproc,
                absorbance_reference_scale=absorbance_scale,
            )
        src_flags = rule.evaluate(
            spectra=x_val_src,
            mean_repeat_stds=val_src_df["mean_repeat_std"].to_numpy(dtype=float),
            predictions_by_target=src_preds,
        )
        src_meta = val_src_df[["scanner_id", "sample_id", *target_cols]].copy()
        src_meta["fold"] = fold_id
        src_meta["method"] = "unchanged"
        for target in target_cols:
            src_meta[f"pred_{target}"] = src_preds[target]
        flag_frames.append(pd.concat([src_meta.reset_index(drop=True), src_flags], axis=1))

        # 2) Held-out transfer scanner (unchanged vs SST)
        val_t_df = target_scanner_df.set_index("sample_id").loc[val_ids].reset_index()
        x_std_a = _index_spectra_by_sample(ref_scanner_df, std_ids, channel_cols)
        x_std_b = _index_spectra_by_sample(target_scanner_df, std_ids, channel_cols)
        sst = SSTTransfer(n_components=sst_n_components).fit(x_std_a, x_std_b)

        x_val_t_raw = val_t_df[channel_cols].to_numpy(dtype=float)
        x_val_t_sst = sst.transform(x_val_t_raw)

        for method_name, x_eval in [("unchanged", x_val_t_raw), ("sst", x_val_t_sst)]:
            t_preds: dict[str, np.ndarray] = {}
            for target in target_cols:
                preproc = str(manifest["per_target"][target]["preprocessing"])
                t_preds[target] = predict_with_source_model(
                    estimators[(target, fold_id)],
                    x_eval,
                    preprocessing=preproc,
                    absorbance_reference_scale=absorbance_scale,
                )
            t_flags = rule.evaluate(
                spectra=x_eval,
                mean_repeat_stds=val_t_df["mean_repeat_std"].to_numpy(dtype=float),
                predictions_by_target=t_preds,
            )
            t_meta = val_t_df[["scanner_id", "sample_id", *target_cols]].copy()
            t_meta["fold"] = fold_id
            t_meta["method"] = method_name
            for target in target_cols:
                t_meta[f"pred_{target}"] = t_preds[target]
            flag_frames.append(pd.concat([t_meta.reset_index(drop=True), t_flags], axis=1))

    flagged_df = pd.concat(flag_frames, axis=0, ignore_index=True)

    summary_rows: list[dict[str, Any]] = []
    for (scanner_id, method), grp in flagged_df.groupby(["scanner_id", "method"], sort=True):
        n_total = int(len(grp))
        n_flagged = int(grp["review"].sum())
        summary_rows.append(
            {
                "scanner_id": int(scanner_id),
                "method": method,
                "n_samples": n_total,
                "n_flagged": n_flagged,
                "firing_rate_pct": float(100.0 * n_flagged / n_total),
                "n_flag_repeat": int(grp["flag_repeat_dispersion"].sum()),
                "n_flag_t2": int(grp["flag_hotelling_t2"].sum()),
                "n_flag_q_residual": int(grp["flag_q_residual"].sum()),
                "n_flag_oob_pred": int(grp["flag_out_of_bounds_pred"].sum()),
            }
        )

    return {
        "flagged_samples": flagged_df,
        "firing_summary": pd.DataFrame(summary_rows),
        "fold_thresholds": pd.DataFrame(threshold_rows),
    }


def save_step4_failure_and_rule_plots(
    output_dir: Path,
    labeled_df: pd.DataFrame,
    wavenumber_grids: dict[int, np.ndarray],
    channel_cols: list[str],
    failure_result: dict[str, Any],
    flagged_df: pd.DataFrame,
    fold_thresholds: pd.DataFrame,
    source_scanners: list[int],
    transfer_scanner_id: int = 41,
) -> list[Path]:
    """Save failure investigation and review-rule diagnostic plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    p_sid = int(failure_result["summary"]["primary_sample_id"])
    s_sid = int(failure_result["summary"]["secondary_sample_id"])
    s_scan = int(failure_result["summary"]["secondary_scanner_id"])
    p_trace = failure_result["primary_trace"]

    # Plot 1: Primary failure trace (Sample 11 follows sample) & Secondary (Sample 25 S22)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: Sample 11 errors across every scanner & method
    p_labels = [f"S{int(r['scanner_id'])}\n({r['method']})" for _, r in p_trace.iterrows()]
    x = np.arange(len(p_trace))
    axes[0].bar(x, p_trace["error"], color="indianred", alpha=0.85)
    axes[0].axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(p_labels, fontsize=8)
    axes[0].set_ylabel("TLC/SUM Prediction Error (pred - ref)")
    axes[0].set_title(
        f"Sample {p_sid} (Ref={failure_result['summary']['primary_reference_value']:.1f}%): "
        "Failure Follows the Sample"
    )
    axes[0].grid(True, axis="y", alpha=0.3)

    # Right: Sample 25 Scanner 22 repeats vs Scanner 3 mean (scanner-specific failure)
    s25_s22 = labeled_df.loc[
        (labeled_df["sample_id"] == s_sid) & (labeled_df["scanner_id"] == s_scan)
    ].sort_values("repeat")
    s25_s3 = labeled_df.loc[
        (labeled_df["sample_id"] == s_sid) & (labeled_df["scanner_id"] == source_scanners[0])
    ]
    wn_s3 = wavenumber_grids[source_scanners[0]]
    wn_s22 = wavenumber_grids[s_scan]
    axes[1].plot(
        wn_s3,
        s25_s3[channel_cols].to_numpy(dtype=float).mean(axis=0),
        color="black",
        linewidth=1.8,
        linestyle="--",
        label=f"Scanner {source_scanners[0]} Mean",
    )
    for _, row in s25_s22.iterrows():
        axes[1].plot(
            wn_s22,
            row[channel_cols].to_numpy(dtype=float),
            linewidth=1.2,
            alpha=0.85,
            label=f"Scanner {s_scan} Repeat {int(row['repeat'])}",
        )
    axes[1].set_title(
        f"Sample {s_sid} on Scanner {s_scan}: Scanner-Specific Distortion "
        f"(Error={failure_result['summary']['secondary_outlier_error']:+.1f}%)"
    )
    axes[1].set_xlabel("Wavenumber (cm^-1)")
    axes[1].set_ylabel("Reflectance (%)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fail_path = output_dir / "failure_investigation.png"
    fig.savefig(fail_path, dpi=150)
    plt.close(fig)
    saved_paths.append(fail_path)

    # Plot 2: Hotelling T2 vs Q-residual with median training thresholds
    med_t2 = float(fold_thresholds["t2_limit"].median())
    med_q = float(fold_thresholds["q_rmse_limit"].median())

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    groups = [
        (
            "Source Scanners (Unchanged)",
            flagged_df.loc[flagged_df["scanner_id"].isin(source_scanners)],
            "tab:blue",
            "o",
        ),
        (
            f"Scanner {transfer_scanner_id} (Unchanged)",
            flagged_df.loc[
                (flagged_df["scanner_id"] == transfer_scanner_id)
                & (flagged_df["method"] == "unchanged")
            ],
            "tab:red",
            "x",
        ),
        (
            f"Scanner {transfer_scanner_id} (SST)",
            flagged_df.loc[
                (flagged_df["scanner_id"] == transfer_scanner_id)
                & (flagged_df["method"] == "sst")
            ],
            "tab:green",
            "^",
        ),
    ]
    for label, sub, color, marker in groups:
        ax.scatter(
            sub["hotelling_t2"],
            sub["q_residual_rmse"],
            c=color,
            marker=marker,
            s=38,
            alpha=0.78,
            label=label,
        )

    ax.axvline(med_t2, color="navy", linestyle="--", linewidth=1.2, label=f"Median T2 limit ({med_t2:.1f})")
    ax.axhline(med_q, color="darkorange", linestyle="--", linewidth=1.2, label=f"Median Q limit ({med_q:.2f})")
    ax.set_xlabel("Hotelling T^2 (Calibration Domain Distance)")
    ax.set_ylabel("Q-Residual RMSE (Spectral Reconstruction Error)")
    ax.set_title("Review Rule Diagnostics: Spectral Domain & SST Alignment")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    rule_path = output_dir / "review_rule_diagnostics.png"
    fig.savefig(rule_path, dpi=150)
    plt.close(fig)
    saved_paths.append(rule_path)

    return saved_paths
