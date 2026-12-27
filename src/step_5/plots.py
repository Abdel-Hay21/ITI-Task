"""Diagnostic plots for Step 5 blind predictions and review flags."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save_all_scanners_prediction_plot(
    output_dir: Path,
    details_df: pd.DataFrame,
    target_cols: list[str],
) -> Path:
    """Plot blind predictions across all 7 scanners per sample, highlighting review=1."""
    sample_ids = sorted(int(s) for s in details_df["sample_id"].unique())
    scanner_ids = sorted(int(s) for s in details_df["scanner_id"].unique())
    palette = plt.get_cmap("tab10").colors
    scanner_colors = {sid: palette[i % len(palette)] for i, sid in enumerate(scanner_ids)}

    fig, axes = plt.subplots(1, len(target_cols), figsize=(6.8 * len(target_cols), 5.0))
    if len(target_cols) == 1:
        axes = [axes]

    x_pos = {sid: idx for idx, sid in enumerate(sample_ids)}
    offsets = np.linspace(-0.24, 0.24, len(scanner_ids))

    for ax, target in zip(axes, target_cols):
        for s_idx, scanner_id in enumerate(scanner_ids):
            sub = details_df.loc[details_df["scanner_id"] == scanner_id].sort_values("sample_id")
            xs = [x_pos[int(sid)] + offsets[s_idx] for sid in sub["sample_id"]]
            ys = sub[target].to_numpy(dtype=float)
            rev = sub["review"].to_numpy(dtype=int)

            ok_mask = rev == 0
            flag_mask = rev == 1
            color = scanner_colors[scanner_id]
            marker = "^" if scanner_id in {41, 74} else "o"
            label = f"S{scanner_id} (SST)" if scanner_id in {41, 74} else f"S{scanner_id}"

            if np.any(ok_mask):
                ax.scatter(
                    np.asarray(xs)[ok_mask],
                    ys[ok_mask],
                    color=color,
                    marker=marker,
                    s=46,
                    alpha=0.85,
                    label=label,
                )
            if np.any(flag_mask):
                ax.scatter(
                    np.asarray(xs)[flag_mask],
                    ys[flag_mask],
                    color=color,
                    marker=marker,
                    s=70,
                    edgecolors="black",
                    linewidths=1.4,
                    label=label if not np.any(ok_mask) else None,
                )

        if np.any(details_df[target].to_numpy(dtype=float) < 0):
            ax.axhline(0.0, color="crimson", linestyle="--", linewidth=1.0, alpha=0.7)

        ax.set_xticks(range(len(sample_ids)))
        ax.set_xticklabels([f"Sample {s}" for s in sample_ids])
        ax.set_ylabel(f"Predicted {target} (%)")
        ax.set_title(f"{target}: Blind Predictions Across All 7 Scanners\n(Black border = review=1)")
        ax.legend(fontsize=7.5, ncol=2)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = output_dir / "blind_predictions_all_scanners.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _save_key_scanners_comparison_plot(
    output_dir: Path,
    details_df: pd.DataFrame,
    target_cols: list[str],
    key_scanners: tuple[int, int, int] = (3, 41, 74),
) -> Path:
    """Compare the 3 key scanners (Reference S3, Transfer S41 SST, Final S74 SST)."""
    sub_df = details_df.loc[details_df["scanner_id"].isin(key_scanners)].copy()
    sample_ids = sorted(int(s) for s in sub_df["sample_id"].unique())
    ref_sid = key_scanners[0]

    fig, axes = plt.subplots(2, len(target_cols), figsize=(6.6 * len(target_cols), 8.6))
    if len(target_cols) == 1:
        axes = np.expand_dims(axes, axis=1)

    scanner_styles = {
        key_scanners[0]: (f"Scanner {key_scanners[0]} (Source Ref)", "tab:blue"),
        key_scanners[1]: (f"Scanner {key_scanners[1]} (SST)", "tab:green"),
        key_scanners[2]: (f"Scanner {key_scanners[2]} (SST)", "tab:purple"),
    }

    x = np.arange(len(sample_ids))
    width = 0.25

    for col_idx, target in enumerate(target_cols):
        ax_bar = axes[0, col_idx]
        for idx, sid in enumerate(key_scanners):
            s_vals = (
                sub_df.loc[sub_df["scanner_id"] == sid]
                .set_index("sample_id")
                .reindex(sample_ids)[target]
                .to_numpy(dtype=float)
            )
            label, color = scanner_styles[sid]
            ax_bar.bar(x + (idx - 1) * width, s_vals, width, label=label, color=color, alpha=0.88)

        ax_bar.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels([f"Smp {s}" for s in sample_ids])
        ax_bar.set_ylabel(f"Predicted {target} (%)")
        ax_bar.set_title(f"{target}: Scanner {key_scanners[0]} vs {key_scanners[1]} vs {key_scanners[2]}")
        ax_bar.legend(fontsize=8)
        ax_bar.grid(True, axis="y", alpha=0.3)

        # Bottom row: Scatter against Reference Scanner
        ax_sc = axes[1, col_idx]
        ref_vals = (
            sub_df.loc[sub_df["scanner_id"] == ref_sid]
            .set_index("sample_id")
            .reindex(sample_ids)[target]
            .to_numpy(dtype=float)
        )
        all_vals = sub_df[target].to_numpy(dtype=float)
        lims = [float(all_vals.min()) - 2.0, float(all_vals.max()) + 2.0]

        for sid, marker in [(key_scanners[1], "^"), (key_scanners[2], "s")]:
            t_vals = (
                sub_df.loc[sub_df["scanner_id"] == sid]
                .set_index("sample_id")
                .reindex(sample_ids)[target]
                .to_numpy(dtype=float)
            )
            rmsd = float(np.sqrt(np.mean((t_vals - ref_vals) ** 2)))
            label, color = scanner_styles[sid]
            ax_sc.scatter(
                ref_vals,
                t_vals,
                color=color,
                marker=marker,
                s=65,
                alpha=0.88,
                label=f"{label} (RMSD vs S{ref_sid}={rmsd:.2f})",
            )
            for smp_id, xv, yv in zip(sample_ids, ref_vals, t_vals):
                ax_sc.annotate(str(smp_id), (xv, yv), xytext=(4, 4), textcoords="offset points", fontsize=8)

        ax_sc.plot(lims, lims, "k--", linewidth=1.0, label="1:1 Agreement")
        ax_sc.set_xlim(lims)
        ax_sc.set_ylim(lims)
        ax_sc.set_xlabel(f"Scanner {ref_sid} Prediction (%)")
        ax_sc.set_ylabel("Transfer Scanner Prediction (%)")
        ax_sc.set_title(f"{target}: Agreement with Scanner {ref_sid}")
        ax_sc.legend(fontsize=8)
        ax_sc.grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = output_dir / "blind_predictions_key_scanners_3_41_74.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _save_blind_review_diagnostics_plot(
    output_dir: Path,
    details_df: pd.DataFrame,
    manifest: dict[str, Any],
) -> Path:
    """Plot review-rule diagnostics (repeat dispersion, T2 vs Q, and review reasons)."""
    thresholds = manifest["review_thresholds"]
    rep_lim = float(thresholds["repeat_std_limit"])
    t2_lim = float(thresholds["t2_limit"])
    q_lim = float(thresholds["q_rmse_limit"])

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel 1: Repeat dispersion by scanner and sample
    ordered = details_df.sort_values(["scanner_id", "sample_id"]).reset_index(drop=True)
    x = np.arange(len(ordered))
    colors = ["crimson" if r == 1 else "steelblue" for r in ordered["review"]]
    axes[0].bar(x, ordered["mean_repeat_std"], color=colors, alpha=0.85)
    axes[0].axhline(rep_lim, color="darkorange", linestyle="--", linewidth=1.4, label=f"Limit ({rep_lim:.2f})")
    axes[0].set_title("Blind Repeat Dispersion (Red = review=1)")
    axes[0].set_xlabel("Blind (Scanner, Sample) Index")
    axes[0].set_ylabel("Mean Repeat Std (%)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)

    for idx, row in ordered.loc[ordered["mean_repeat_std"] > rep_lim].iterrows():
        axes[0].annotate(
            f"S{int(row['scanner_id'])}-{int(row['sample_id'])}",
            (idx, float(row["mean_repeat_std"])),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
        )

    # Panel 2: Hotelling T2 vs Q-residual RMSE
    groups = [
        ("Source Scanners", details_df.loc[details_df["transfer_applied"] == "unchanged"], "tab:blue", "o"),
        ("Scanner 41 (SST)", details_df.loc[details_df["scanner_id"] == 41], "tab:green", "^"),
        ("Scanner 74 (SST)", details_df.loc[details_df["scanner_id"] == 74], "tab:purple", "s"),
    ]
    for label, sub, color, marker in groups:
        if sub.empty:
            continue
        axes[1].scatter(
            sub["hotelling_t2"],
            sub["q_residual_rmse"],
            c=color,
            marker=marker,
            s=46,
            alpha=0.82,
            label=label,
        )
    axes[1].axvline(t2_lim, color="navy", linestyle="--", linewidth=1.2, label=f"T2 limit ({t2_lim:.1f})")
    axes[1].axhline(q_lim, color="darkorange", linestyle="--", linewidth=1.2, label=f"Q limit ({q_lim:.2f})")
    axes[1].set_title("Blind Spectral Domain (Hotelling T^2 vs Q)")
    axes[1].set_xlabel("Hotelling T^2")
    axes[1].set_ylabel("Q-Residual RMSE")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Review flag counts per scanner and reason
    scanners = sorted(int(s) for s in details_df["scanner_id"].unique())
    oob_counts = [
        int(
            details_df.loc[
                (details_df["scanner_id"] == sid)
                & details_df["review_reasons"].str.contains("out_of_bounds_prediction", na=False)
            ].shape[0]
        )
        for sid in scanners
    ]
    rep_counts = [
        int(
            details_df.loc[
                (details_df["scanner_id"] == sid)
                & details_df["review_reasons"].str.contains("repeat_dispersion", na=False)
            ].shape[0]
        )
        for sid in scanners
    ]
    other_counts = [
        int(
            details_df.loc[
                (details_df["scanner_id"] == sid)
                & (details_df["review"] == 1)
                & ~details_df["review_reasons"].str.contains("out_of_bounds_prediction", na=False)
                & ~details_df["review_reasons"].str.contains("repeat_dispersion", na=False)
            ].shape[0]
        )
        for sid in scanners
    ]

    sx = np.arange(len(scanners))
    axes[2].bar(sx, oob_counts, label="Out-of-bounds prediction", color="crimson", alpha=0.85)
    axes[2].bar(sx, rep_counts, bottom=oob_counts, label="Repeat dispersion", color="darkorange", alpha=0.85)
    bottom_other = np.array(oob_counts) + np.array(rep_counts)
    axes[2].bar(sx, other_counts, bottom=bottom_other, label="T2 / Q-residual", color="purple", alpha=0.85)
    axes[2].set_xticks(sx)
    axes[2].set_xticklabels([f"S{s}" for s in scanners])
    axes[2].set_yticks(range(0, 7))
    axes[2].set_ylabel("Flagged Blind Samples (out of 6)")
    axes[2].set_title("Review Flags by Scanner & Reason")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    plot_path = output_dir / "blind_review_diagnostics.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def save_step5_plots(
    output_dir: Path,
    details_df: pd.DataFrame,
    manifest: dict[str, Any],
    target_cols: list[str],
    key_scanners: tuple[int, int, int] = (3, 41, 74),
) -> list[Path]:
    """Generate and save all Step 5 blind prediction and review diagnostic plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        _save_all_scanners_prediction_plot(output_dir, details_df, target_cols),
        _save_key_scanners_comparison_plot(output_dir, details_df, target_cols, key_scanners),
        _save_blind_review_diagnostics_plot(output_dir, details_df, manifest),
    ]
