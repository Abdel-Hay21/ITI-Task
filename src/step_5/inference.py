"""Single-sample blind inference using frozen models and transformations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.step_3.transfer_calibration import predict_with_source_model


def _extract_scan_matrix(
    scans: pd.DataFrame | np.ndarray,
    channel_cols: list[str],
    expected_scans: int,
) -> np.ndarray:
    """Validate scan shape, channel completeness, and numeric finiteness."""
    n_channels = len(channel_cols)

    if isinstance(scans, pd.DataFrame):
        missing_channels = [col for col in channel_cols if col not in scans.columns]
        if missing_channels:
            preview = missing_channels[:5]
            raise ValueError(
                f"Missing spectral channels ({len(missing_channels)} of {n_channels}): {preview}"
            )
        selected = scans[channel_cols]
        try:
            arr = selected.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Non-numeric spectral values encountered during inference") from exc
    else:
        arr = np.asarray(scans, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D scan array (n_scans, {n_channels}), got shape {arr.shape}")
        if arr.shape[1] != n_channels:
            raise ValueError(
                f"Channel count mismatch: expected {n_channels} channels, got {arr.shape[1]}"
            )

    if arr.shape[0] != expected_scans:
        raise ValueError(
            f"Expected exactly {expected_scans} repeat scans per sample, got {arr.shape[0]}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Spectral scans contain NaN or Inf values")

    return arr


def predict_single_sample(
    scans: pd.DataFrame | np.ndarray,
    scanner_id: int,
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """Predict both targets and review flag from 3 scans of one sample on one scanner.

    Never fits any model or spectral transformation on the input scans.
    """
    manifest = bundle["manifest"]
    channel_cols: list[str] = list(manifest["channel_cols"])
    target_cols: list[str] = list(manifest["target_cols"])
    expected_scans = int(manifest["expected_scans_per_sample"])
    absorbance_scale = float(manifest["absorbance_reference_scale"])
    source_scanners = {int(s) for s in manifest["source_scanners"]}
    sst_models: dict[int, Any] = bundle["sst_models"]

    sid = int(scanner_id)
    if sid not in source_scanners and sid not in sst_models:
        supported = sorted(source_scanners | set(sst_models.keys()))
        raise ValueError(f"Unsupported scanner_id={sid}; supported scanners: {supported}")

    scan_matrix = _extract_scan_matrix(
        scans=scans,
        channel_cols=channel_cols,
        expected_scans=expected_scans,
    )

    # Symmetric aggregations across the 3 scans preserve predictions under scan shuffling.
    mean_spectrum = np.mean(scan_matrix, axis=0, keepdims=True)
    mean_repeat_std = float(np.mean(np.std(scan_matrix, axis=0, ddof=1)))

    if sid in sst_models:
        eval_spectrum = sst_models[sid].transform(mean_spectrum)
        transfer_applied = "sst"
    else:
        eval_spectrum = mean_spectrum
        transfer_applied = "unchanged"

    predictions: dict[str, float] = {}
    pred_arrays: dict[str, np.ndarray] = {}
    for target in target_cols:
        preproc = str(manifest["targets"][target]["preprocessing"])
        estimator = bundle["target_models"][target]
        pred_arr = predict_with_source_model(
            estimator=estimator,
            spectra=eval_spectrum,
            preprocessing=preproc,
            absorbance_reference_scale=absorbance_scale,
        )
        pred_arrays[target] = pred_arr
        predictions[target] = float(pred_arr[0])

    review_df = bundle["review_rule"].evaluate(
        spectra=eval_spectrum,
        mean_repeat_stds=np.array([mean_repeat_std], dtype=float),
        predictions_by_target=pred_arrays,
    )
    review_row = review_df.iloc[0]

    return {
        "scanner_id": sid,
        "transfer_applied": transfer_applied,
        "predictions": predictions,
        "review": int(review_row["review"]),
        "review_reasons": str(review_row["review_reasons"]),
        "mean_repeat_std": float(review_row["mean_repeat_std"]),
        "hotelling_t2": float(review_row["hotelling_t2"]),
        "q_residual_rmse": float(review_row["q_residual_rmse"]),
    }


def run_blind_inference(
    blind_df: pd.DataFrame,
    bundle: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predict all blind samples one (scanner_id, sample_id) group at a time."""
    if blind_df.empty:
        raise ValueError("blind_df is empty")

    target_cols: list[str] = list(bundle["manifest"]["target_cols"])
    pred_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []

    for (scanner_id, sample_id), group in blind_df.groupby(
        ["scanner_id", "sample_id"], sort=True
    ):
        res = predict_single_sample(
            scans=group,
            scanner_id=int(scanner_id),
            bundle=bundle,
        )
        row: dict[str, Any] = {
            "scanner_id": int(scanner_id),
            "sample_id": int(sample_id),
        }
        for target in target_cols:
            row[target] = float(res["predictions"][target])
        row["review"] = int(res["review"])
        pred_rows.append(row)

        detail_rows.append(
            {
                **row,
                "transfer_applied": res["transfer_applied"],
                "review_reasons": res["review_reasons"],
                "mean_repeat_std": res["mean_repeat_std"],
                "hotelling_t2": res["hotelling_t2"],
                "q_residual_rmse": res["q_residual_rmse"],
            }
        )

    predictions_df = pd.DataFrame(pred_rows)[
        ["scanner_id", "sample_id", *target_cols, "review"]
    ]
    details_df = pd.DataFrame(detail_rows)
    return predictions_df, details_df
