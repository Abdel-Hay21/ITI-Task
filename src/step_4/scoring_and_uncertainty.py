"""Independent sample scoring and paired bootstrap uncertainty for Step 4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from src.step_2.baseline_and_change import compute_regression_metrics


def build_unified_scoring_table(
    step2_oof_df: pd.DataFrame,
    step3_oof_df: pd.DataFrame,
    selected_models: dict[str, str],
    source_scanners: list[int],
    transfer_scanner_id: int = 41,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble equal-weight per-sample metrics across all source and transfer scanners.

    Returns (unified_predictions_df, scoring_summary_df).
    """
    frames: list[pd.DataFrame] = []

    for target, model_name in selected_models.items():
        s2_sub = step2_oof_df.loc[
            (step2_oof_df["target"] == target)
            & (step2_oof_df["model"] == model_name)
            & (step2_oof_df["scanner_id"].isin(source_scanners))
        ].copy()
        if s2_sub.empty:
            raise ValueError(
                f"No Step 2 OOF rows found for target={target}, model={model_name}"
            )
        s2_sub["method"] = "unchanged"
        s2_sub["source_model"] = model_name
        s2_sub["scanner_role"] = "source"
        frames.append(
            s2_sub[
                [
                    "target",
                    "fold",
                    "sample_id",
                    "scanner_id",
                    "scanner_role",
                    "method",
                    "source_model",
                    "y_true",
                    "y_pred",
                    "error",
                ]
            ]
        )

        s3_sub = step3_oof_df.loc[
            (step3_oof_df["target"] == target)
            & (step3_oof_df["scanner_id"] == int(transfer_scanner_id))
        ].copy()
        if s3_sub.empty:
            raise ValueError(
                f"No Step 3 OOF rows found for target={target}, scanner_id={transfer_scanner_id}"
            )
        s3_sub["source_model"] = model_name
        s3_sub["scanner_role"] = "transfer"
        frames.append(
            s3_sub[
                [
                    "target",
                    "fold",
                    "sample_id",
                    "scanner_id",
                    "scanner_role",
                    "method",
                    "source_model",
                    "y_true",
                    "y_pred",
                    "error",
                ]
            ]
        )

    unified_preds = pd.concat(frames, axis=0, ignore_index=True)

    # Enforce equal weight per held-out sample within each (target, scanner_id, method) group.
    summary_rows: list[dict[str, Any]] = []
    for (target, scanner_id, scanner_role, method, source_model), grp in unified_preds.groupby(
        ["target", "scanner_id", "scanner_role", "method", "source_model"], sort=True
    ):
        per_sample = (
            grp.groupby("sample_id", as_index=False)[["y_true", "y_pred"]]
            .mean()
            .sort_values("sample_id")
        )
        if len(per_sample) != len(grp):
            raise AssertionError(
                f"Expected 1 row per held-out sample in ({target}, S{scanner_id}, {method}), "
                f"found {len(grp)} rows for {len(per_sample)} samples"
            )

        metrics = compute_regression_metrics(
            per_sample["y_true"].to_numpy(dtype=float),
            per_sample["y_pred"].to_numpy(dtype=float),
        )
        summary_rows.append(
            {
                "target": target,
                "scanner_id": int(scanner_id),
                "scanner_role": scanner_role,
                "method": method,
                "source_model": source_model,
                "n_samples": metrics["n_predictions"],
                "rmsep": metrics["rmsep"],
                "mae": metrics["mae"],
                "mean_signed_error": metrics["mean_signed_error"],
                "r2": metrics["r2"],
            }
        )

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(["target", "scanner_role", "scanner_id", "method"])
        .reset_index(drop=True)
    )
    return unified_preds, summary_df


def compute_paired_bootstrap_uncertainty(
    step3_oof_df: pd.DataFrame,
    target_cols: list[str],
    transfer_scanner_id: int = 41,
    n_resamples: int = 5000,
    ci_level: float = 0.95,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Estimate paired bootstrap CI for (MAE_sst - MAE_unchanged) on transfer scanner."""
    if n_resamples < 100:
        raise ValueError(f"n_resamples should be >= 100, got {n_resamples}")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")

    rng = np.random.default_rng(random_state)
    alpha = (1.0 - ci_level) * 100.0 / 2.0
    rows: list[dict[str, Any]] = []
    distributions: dict[str, np.ndarray] = {}

    for target in target_cols:
        sub = step3_oof_df.loc[
            (step3_oof_df["target"] == target)
            & (step3_oof_df["scanner_id"] == int(transfer_scanner_id))
        ]
        unch = sub.loc[sub["method"] == "unchanged"].sort_values("sample_id")
        corr = sub.loc[sub["method"] == "sst"].sort_values("sample_id")

        if unch.empty or corr.empty:
            raise ValueError(
                f"Missing unchanged or sst predictions for {target} on scanner {transfer_scanner_id}"
            )
        if not np.array_equal(
            unch["sample_id"].to_numpy(dtype=int),
            corr["sample_id"].to_numpy(dtype=int),
        ):
            raise AssertionError(
                f"Sample ID alignment mismatch between unchanged and sst for {target}"
            )

        abs_err_unch = np.abs(unch["error"].to_numpy(dtype=float))
        abs_err_corr = np.abs(corr["error"].to_numpy(dtype=float))
        sq_err_unch = unch["error"].to_numpy(dtype=float) ** 2
        sq_err_corr = corr["error"].to_numpy(dtype=float) ** 2

        n_samples = len(abs_err_unch)
        obs_mae_unch = float(np.mean(abs_err_unch))
        obs_mae_corr = float(np.mean(abs_err_corr))
        obs_delta_mae = obs_mae_corr - obs_mae_unch

        obs_rmsep_unch = float(np.sqrt(np.mean(sq_err_unch)))
        obs_rmsep_corr = float(np.sqrt(np.mean(sq_err_corr)))
        obs_delta_rmsep = obs_rmsep_corr - obs_rmsep_unch

        boot_idx = rng.integers(0, n_samples, size=(n_resamples, n_samples))
        delta_mae_dist = (
            abs_err_corr[boot_idx].mean(axis=1) - abs_err_unch[boot_idx].mean(axis=1)
        )
        delta_rmsep_dist = (
            np.sqrt(sq_err_corr[boot_idx].mean(axis=1))
            - np.sqrt(sq_err_unch[boot_idx].mean(axis=1))
        )

        mae_ci_low, mae_ci_high = np.percentile(delta_mae_dist, [alpha, 100.0 - alpha])
        rmsep_ci_low, rmsep_ci_high = np.percentile(delta_rmsep_dist, [alpha, 100.0 - alpha])

        distributions[target] = delta_mae_dist
        rows.append(
            {
                "target": target,
                "scanner_id": int(transfer_scanner_id),
                "n_heldout_samples": n_samples,
                "n_resamples": int(n_resamples),
                "ci_level": float(ci_level),
                "mae_unchanged": obs_mae_unch,
                "mae_sst": obs_mae_corr,
                "observed_delta_mae": obs_delta_mae,
                "bootstrap_delta_mae_mean": float(np.mean(delta_mae_dist)),
                "bootstrap_delta_mae_std": float(np.std(delta_mae_dist, ddof=1)),
                "delta_mae_ci_low": float(mae_ci_low),
                "delta_mae_ci_high": float(mae_ci_high),
                "prob_sst_improves_mae": float(np.mean(delta_mae_dist < 0.0)),
                "ci_excludes_zero": bool(mae_ci_high < 0.0 or mae_ci_low > 0.0),
                "observed_delta_rmsep": obs_delta_rmsep,
                "delta_rmsep_ci_low": float(rmsep_ci_low),
                "delta_rmsep_ci_high": float(rmsep_ci_high),
                "prob_sst_improves_rmsep": float(np.mean(delta_rmsep_dist < 0.0)),
            }
        )

    return pd.DataFrame(rows), distributions


def save_step4_scoring_and_uncertainty_plots(
    output_dir: Path,
    scoring_df: pd.DataFrame,
    bootstrap_df: pd.DataFrame,
    bootstrap_dists: dict[str, np.ndarray],
    target_cols: list[str],
) -> list[Path]:
    """Save scanner comparison bar charts and paired bootstrap distribution curves."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # Plot 1: Bootstrap delta_MAE histogram + KDE curve with 95% CI
    fig, axes = plt.subplots(1, len(target_cols), figsize=(6.6 * len(target_cols), 4.8))
    if len(target_cols) == 1:
        axes = [axes]

    for ax, target in zip(axes, target_cols):
        dist = bootstrap_dists[target]
        row = bootstrap_df.loc[bootstrap_df["target"] == target].iloc[0]
        obs = float(row["observed_delta_mae"])
        ci_low = float(row["delta_mae_ci_low"])
        ci_high = float(row["delta_mae_ci_high"])
        prob_imp = float(row["prob_sst_improves_mae"])

        ax.hist(
            dist,
            bins=40,
            density=True,
            alpha=0.35,
            color="steelblue",
            edgecolor="white",
            label="Bootstrap resamples",
        )
        x_grid = np.linspace(float(dist.min()), float(dist.max()), 300)
        kde = gaussian_kde(dist)
        ax.plot(x_grid, kde(x_grid), color="navy", linewidth=2.0, label="Density curve (KDE)")

        ax.axvspan(ci_low, ci_high, color="gold", alpha=0.22, label="95% CI band")
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.3, label="Zero (no change)")
        ax.axvline(obs, color="crimson", linestyle="-", linewidth=1.8, label=f"Observed ({obs:+.2f})")
        ax.axvline(ci_low, color="darkorange", linestyle=":", linewidth=1.4)
        ax.axvline(ci_high, color="darkorange", linestyle=":", linewidth=1.4)

        ax.set_title(
            f"{target}: Scanner 41 Paired Bootstrap\n"
            f"95% CI [{ci_low:+.2f}, {ci_high:+.2f}] | P(SST improves) = {prob_imp:.1%}"
        )
        ax.set_xlabel("Corrected MAE minus Uncorrected MAE (percentage points)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    boot_path = output_dir / "bootstrap_delta_mae_distribution.png"
    fig.savefig(boot_path, dpi=150)
    plt.close(fig)
    saved_paths.append(boot_path)

    # Plot 2: Per-scanner RMSEP, MAE, and Mean Signed Error comparison
    fig, axes = plt.subplots(len(target_cols), 2, figsize=(13, 4.4 * len(target_cols)))
    if len(target_cols) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, target in enumerate(target_cols):
        sub = scoring_df.loc[scoring_df["target"] == target].copy()
        sub["label"] = sub.apply(
            lambda r: f"S{int(r['scanner_id'])}\n({r['method']})", axis=1
        )
        x = np.arange(len(sub))
        width = 0.36

        ax_err = axes[row_idx, 0]
        ax_err.bar(x - width / 2, sub["rmsep"], width, label="RMSEP")
        ax_err.bar(x + width / 2, sub["mae"], width, label="MAE")
        ax_err.set_xticks(x)
        ax_err.set_xticklabels(sub["label"], fontsize=8)
        ax_err.set_ylabel("Error (percentage points)")
        ax_err.set_title(f"{target}: Held-Out Error by Scanner & Method")
        ax_err.legend(fontsize=8)
        ax_err.grid(True, axis="y", alpha=0.3)

        ax_bias = axes[row_idx, 1]
        colors = ["tab:green" if m == "sst" else "tab:blue" for m in sub["method"]]
        ax_bias.bar(x, sub["mean_signed_error"], color=colors, alpha=0.85)
        ax_bias.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax_bias.set_xticks(x)
        ax_bias.set_xticklabels(sub["label"], fontsize=8)
        ax_bias.set_ylabel("Mean Signed Error (pred - ref)")
        ax_bias.set_title(f"{target}: Signed Bias by Scanner & Method")
        ax_bias.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    score_path = output_dir / "scanner_metrics_comparison.png"
    fig.savefig(score_path, dpi=150)
    plt.close(fig)
    saved_paths.append(score_path)

    return saved_paths
