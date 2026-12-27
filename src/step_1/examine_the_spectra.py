"""Examine spectra quality, wavenumber grids, and repeat consistency."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from scipy.signal import savgol_filter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def audit_wavenumber_grids(
    grids: dict[int, np.ndarray],
    reference_scanner_id: int = 3,
) -> pd.DataFrame:
    """Compare each scanner's wavenumber grid against the reference scanner grid."""
    if reference_scanner_id not in grids:
        raise KeyError(
            f"Reference scanner_id={reference_scanner_id} not found in grids: {sorted(grids)}"
        )

    ref_grid = grids[reference_scanner_id]
    rows: list[dict[str, Any]] = []

    for scanner_id, grid in sorted(grids.items()):
        same_length = len(grid) == len(ref_grid)
        if same_length:
            diff         = grid - ref_grid
            max_abs_diff = float(np.max(np.abs(diff)))
            mean_diff    = float(np.mean(diff))
        else:
            max_abs_diff = float("nan")
            mean_diff    = float("nan")

        is_monotonic_inc = bool(np.all(np.diff(grid) > 0))
        rows.append(
            {
                "scanner_id":             int(scanner_id),
                "n_wavenumbers":          int(len(grid)),
                "wn_min":                 float(np.min(grid)),
                "wn_max":                 float(np.max(grid)),
                "is_strictly_increasing": is_monotonic_inc,
                "max_abs_diff_vs_ref":    max_abs_diff,
                "mean_diff_vs_ref":       mean_diff,
            }
        )

    return pd.DataFrame(rows)


def audit_reflectance_values(
    decoded_df: pd.DataFrame,
    channel_cols: list[str],
    low_thresh: float = 0.0,
    high_thresh: float = 100.0,
) -> pd.DataFrame:
    """Summarize reflectance ranges and out-of-range counts per scanner."""
    rows: list[dict[str, Any]] = []

    for scanner_id, group in decoded_df.groupby("scanner_id", sort=True):
        vals = group[channel_cols].to_numpy(dtype=float)
        nan_count = int(np.isnan(vals).sum())
        inf_count = int(np.isinf(vals).sum())
        below_low = int((vals < low_thresh).sum())
        above_high = int((vals > high_thresh).sum())
        rows_above_high = int((vals > high_thresh).any(axis=1).sum())

        rows.append(
            {
                "scanner_id": int(scanner_id),
                "n_scans": int(len(group)),
                "min_reflectance": float(np.nanmin(vals)),
                "max_reflectance": float(np.nanmax(vals)),
                "mean_reflectance": float(np.nanmean(vals)),
                "nan_count": nan_count,
                "inf_count": inf_count,
                "values_below_low": below_low,
                "values_above_high": above_high,
                "scans_above_high": rows_above_high,
            }
        )

    return pd.DataFrame(rows)


def compare_sample_repeats(
    labeled_df: pd.DataFrame,
    channel_cols: list[str],
    sample_id: int,
    source_scanners: list[int],
) -> dict[str, Any]:
    """Compare repeats of one labeled sample within and across source scanners."""
    subset = labeled_df.loc[
        (labeled_df["sample_id"] == sample_id)
        & (labeled_df["scanner_id"].isin(source_scanners))
    ].sort_values(["scanner_id", "repeat"])

    if subset.empty:
        raise ValueError(
            f"No labeled spectra found for sample_id={sample_id} in source scanners {source_scanners}"
        )

    within_rows: list[dict[str, Any]] = []
    scanner_means: dict[int, np.ndarray] = {}

    for scanner_id, group in subset.groupby("scanner_id", sort=True):
        spectra = group[channel_cols].to_numpy(dtype=float)
        within_std = np.std(spectra, axis=0, ddof=1) if len(spectra) > 1 else np.zeros(spectra.shape[1])
        within_range = np.ptp(spectra, axis=0)
        scanner_means[int(scanner_id)] = np.mean(spectra, axis=0)

        within_rows.append(
            {
                "scanner_id": int(scanner_id),
                "n_repeats": int(len(spectra)),
                "mean_within_repeat_std": float(np.mean(within_std)),
                "max_within_repeat_std": float(np.max(within_std)),
                "max_within_repeat_range": float(np.max(within_range)),
            }
        )

    mean_matrix = np.vstack([scanner_means[sid] for sid in sorted(scanner_means)])
    across_std = np.std(mean_matrix, axis=0, ddof=1) if len(mean_matrix) > 1 else np.zeros(mean_matrix.shape[1])
    across_range = np.ptp(mean_matrix, axis=0)

    return {
        "sample_id": int(sample_id),
        "subset_df": subset,
        "within_scanner_stats": pd.DataFrame(within_rows),
        "scanner_means": scanner_means,
        "across_scanner_mean_std": float(np.mean(across_std)),
        "across_scanner_max_std": float(np.max(across_std)),
        "across_scanner_max_range": float(np.max(across_range)),
    }




def _save_mean_spectrum_plot(
    plot_path: Path,
    grids: dict[int, np.ndarray],
    means_by_scanner: dict[int, np.ndarray],
    source_scanners: list[int],
    title: str,
    ylabel: str,
) -> Path:
    """Save mean spectrum across source scanners for a single sample."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for scanner_id in sorted(source_scanners):
        ax.plot(
            grids[scanner_id],
            means_by_scanner[scanner_id],
            linewidth=1.5,
            label=f"Scanner {scanner_id}",
        )
    ax.set_title(title)
    ax.set_xlabel("Wavenumber (cm^-1)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def _save_repeat_spectra_plot(
    plot_path: Path,
    wavenumbers: np.ndarray,
    spectra: np.ndarray,
    repeats: list[int],
    title: str,
    ylabel: str,
) -> Path:
    """Save individual repeat spectra for one sample on one scanner."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, repeat in enumerate(repeats):
        ax.plot(
            wavenumbers,
            spectra[idx],
            linewidth=1.2,
            label=f"Repeat {int(repeat)}",
        )
    ax.set_title(title)
    ax.set_xlabel("Wavenumber (cm^-1)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def save_step1_plots(
    output_dir: Path,
    labeled_df: pd.DataFrame,
    grids: dict[int, np.ndarray],
    channel_cols: list[str],
    source_scanners: list[int],
    random_state: int = 42,
    window_length: int = 9,
    polyorder: int = 2,
    absorbance_reference_scale: float = 100.0,
) -> list[Path]:
    """Generate Original, First Derivative, SNV, and Absorbance plots for 3 random samples."""
    if absorbance_reference_scale <= 0:
        raise ValueError(
            f"absorbance_reference_scale must be positive, got {absorbance_reference_scale}"
        )

    plots_dir = output_dir / "plots"
    derivative_dir = output_dir / "plots_first_div"
    snv_dir = output_dir / "plots_snv"
    absorbance_dir = output_dir / "plots_absorbance"

    for folder in [plots_dir, derivative_dir, snv_dir, absorbance_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []

    available_df = labeled_df.loc[
        labeled_df["scanner_id"].isin(source_scanners)
        & labeled_df["repeat"].isin([1, 2, 3])
    ]

    eligible_samples: list[int] = []
    for sample_id, sample_group in available_df.groupby("sample_id"):
        complete = True
        for scanner_id in source_scanners:
            scanner_group = sample_group.loc[sample_group["scanner_id"] == scanner_id]
            repeat_counts = scanner_group["repeat"].value_counts()
            if not all(repeat_counts.get(r, 0) == 1 for r in [1, 2, 3]):
                complete = False
                break
        if complete:
            eligible_samples.append(int(sample_id))

    if len(eligible_samples) < 3:
        raise ValueError(
            f"Only {len(eligible_samples)} eligible samples found. At least 3 are required."
        )

    rng = np.random.default_rng(random_state)
    selected_samples = rng.choice(eligible_samples, size=3, replace=False)

    for sample_id in selected_samples:
        sample_df = available_df.loc[available_df["sample_id"] == sample_id].sort_values(
            ["scanner_id", "repeat"]
        )

        raw_sample_dir = plots_dir / f"sample_{sample_id}"
        der_sample_dir = derivative_dir / f"sample_{sample_id}"
        snv_sample_dir = snv_dir / f"sample_{sample_id}"
        abs_sample_dir = absorbance_dir / f"sample_{sample_id}"

        for folder in [raw_sample_dir, der_sample_dir, snv_sample_dir, abs_sample_dir]:
            folder.mkdir(parents=True, exist_ok=True)

        raw_spectra_dict: dict[int, np.ndarray] = {}
        raw_means: dict[int, np.ndarray] = {}
        derivative_spectra: dict[int, np.ndarray] = {}
        derivative_means: dict[int, np.ndarray] = {}
        snv_spectra_dict: dict[int, np.ndarray] = {}
        snv_means: dict[int, np.ndarray] = {}
        absorbance_spectra_dict: dict[int, np.ndarray] = {}
        absorbance_means: dict[int, np.ndarray] = {}
        repeats_by_scanner: dict[int, list[int]] = {}

        for scanner_id in sorted(source_scanners):
            grp = sample_df.loc[sample_df["scanner_id"] == scanner_id].sort_values("repeat")
            spectra = grp[channel_cols].to_numpy(dtype=float)
            wn = grids[scanner_id]
            repeats_by_scanner[scanner_id] = [int(r) for r in grp["repeat"].tolist()]

            spacing = np.diff(wn)
            if len(spacing) == 0 or not np.allclose(spacing, spacing[0]):
                raise ValueError(
                    f"Scanner {scanner_id} has an invalid or non-uniform wavenumber grid."
                )
            if len(channel_cols) != len(wn):
                raise ValueError(
                    f"Scanner {scanner_id}: number of channels does not match wavenumber grid length."
                )
            if window_length > len(channel_cols) or window_length % 2 == 0:
                raise ValueError("window_length must be odd and <= number of channels.")
            if polyorder >= window_length:
                raise ValueError("polyorder must be smaller than window_length.")
            if not np.all(np.isfinite(spectra)) or np.any(spectra <= 0):
                raise ValueError(
                    f"Scanner {scanner_id}, Sample {sample_id}: reflectance must be finite and > 0 for absorbance."
                )

            raw_spectra_dict[scanner_id] = spectra
            raw_means[scanner_id] = np.mean(spectra, axis=0)

            derivative_spectra[scanner_id] = savgol_filter(
                spectra,
                window_length=window_length,
                polyorder=polyorder,
                deriv=1,
                delta=float(spacing[0]),
                axis=1,
            )
            derivative_means[scanner_id] = np.mean(derivative_spectra[scanner_id], axis=0)

            spectra_mean = np.mean(spectra, axis=1, keepdims=True)
            spectra_std = np.std(spectra, axis=1, ddof=1, keepdims=True)
            if np.any(spectra_std == 0) or np.any(~np.isfinite(spectra_std)):
                raise ValueError(
                    f"Scanner {scanner_id}, Sample {sample_id}: cannot apply SNV because a spectrum has invalid or zero std."
                )
            snv_spectra = (spectra - spectra_mean) / spectra_std
            snv_spectra_dict[scanner_id] = snv_spectra
            snv_means[scanner_id] = np.mean(snv_spectra, axis=0)

            absorbance_spectra = np.log10(absorbance_reference_scale / spectra)
            absorbance_spectra_dict[scanner_id] = absorbance_spectra
            absorbance_means[scanner_id] = np.mean(absorbance_spectra, axis=0)

        mean_specs = [
            (
                raw_sample_dir / "mean_spectrum_per_source_scanner.png",
                raw_means,
                f"Sample {sample_id}: Mean Spectrum per Source Scanner",
                "Reflectance (%)",
            ),
            (
                der_sample_dir / "mean_spectrum_per_source_scanner.png",
                derivative_means,
                f"Sample {sample_id}: First Derivative Mean Spectrum",
                "First Derivative (% / cm^-1)",
            ),
            (
                snv_sample_dir / "mean_spectrum_per_source_scanner.png",
                snv_means,
                f"Sample {sample_id}: SNV Mean Spectrum per Source Scanner",
                "SNV Reflectance",
            ),
            (
                abs_sample_dir / "mean_spectrum_per_source_scanner.png",
                absorbance_means,
                f"Sample {sample_id}: Absorbance Mean Spectrum per Source Scanner",
                "Absorbance (log10(100 / R))",
            ),
        ]
        for plot_path, means_dict, title, ylabel in mean_specs:
            saved_paths.append(
                _save_mean_spectrum_plot(
                    plot_path=plot_path,
                    grids=grids,
                    means_by_scanner=means_dict,
                    source_scanners=source_scanners,
                    title=title,
                    ylabel=ylabel,
                )
            )

        for scanner_id in sorted(source_scanners):
            wn = grids[scanner_id]
            reps = repeats_by_scanner[scanner_id]
            repeat_specs = [
                (
                    raw_sample_dir / f"scanner_{scanner_id}_repeats.png",
                    raw_spectra_dict[scanner_id],
                    f"Sample {sample_id}: Scanner {scanner_id} - Original Repeats",
                    "Reflectance (%)",
                ),
                (
                    der_sample_dir / f"scanner_{scanner_id}_repeats.png",
                    derivative_spectra[scanner_id],
                    f"Sample {sample_id}: Scanner {scanner_id} - First Derivative Repeats",
                    "First Derivative (% / cm^-1)",
                ),
                (
                    snv_sample_dir / f"scanner_{scanner_id}_repeats.png",
                    snv_spectra_dict[scanner_id],
                    f"Sample {sample_id}: Scanner {scanner_id} - SNV Repeats",
                    "SNV Reflectance",
                ),
                (
                    abs_sample_dir / f"scanner_{scanner_id}_repeats.png",
                    absorbance_spectra_dict[scanner_id],
                    f"Sample {sample_id}: Scanner {scanner_id} - Absorbance Repeats",
                    "Absorbance (log10(100 / R))",
                ),
            ]
            for plot_path, spec_mat, title, ylabel in repeat_specs:
                saved_paths.append(
                    _save_repeat_spectra_plot(
                        plot_path=plot_path,
                        wavenumbers=wn,
                        spectra=spec_mat,
                        repeats=reps,
                        title=title,
                        ylabel=ylabel,
                    )
                )

    return saved_paths
