"""Freeze final calibration models, SST transfers, and review rule for Step 5."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression

from src.step_2.baseline_and_change import (
    _select_best_pls_params,
    apply_absorbance_transform,
)
from src.step_3.select_standards import (
    build_source_sample_spectra,
    select_kennard_stone_standards,
)
from src.step_3.transfer_calibration import (
    SSTTransfer,
    _index_spectra_by_sample,
    get_scanner_averaged_samples,
)
from src.step_4.failure_and_review_rule import SpectralReviewRule


def freeze_and_save_bundle(
    labeled_df: pd.DataFrame,
    source_avg_df: pd.DataFrame,
    channel_cols: list[str],
    target_cols: list[str],
    selected_models: dict[str, str],
    source_scanners: list[int],
    transfer_scanners: list[int],
    sst_ref_scanner_id: int,
    output_dir: Path,
    n_standards: int = 6,
    sst_n_components: int = 2,
    inner_n_folds: int = 5,
    max_pls_components: int = 15,
    pls_scale: bool = False,
    absorbance_reference_scale: float = 100.0,
    pca_n_components: int = 8,
    quantile_threshold: float = 0.98,
    pred_min: float = 0.0,
    pred_max: float = 100.0,
    expected_scans_per_sample: int = 3,
) -> dict[str, Any]:
    """Fit final models on all 24 source samples and fit SST separately per target scanner.

    Strictly ignores all non-standard labeled spectra on target_scanners (including
    scanner 74) and never tunes on target_scanners.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    all_source_ids = sorted(int(s) for s in source_avg_df["sample_id"].unique())
    if len(all_source_ids) < n_standards:
        raise ValueError(
            f"Only {len(all_source_ids)} labeled source samples available for {n_standards} standards"
        )

    # 1. Choose up to 6 labeled standards using source data alone.
    ordered_ids, source_mean_spectra = build_source_sample_spectra(
        source_avg_df=source_avg_df,
        sample_ids=all_source_ids,
        channel_cols=channel_cols,
    )
    standard_ids = select_kennard_stone_standards(
        spectra=source_mean_spectra,
        sample_ids=ordered_ids,
        n_standards=n_standards,
    )

    # 2. Refit each target's selected model on all 24 labeled samples from the 5 source scanners.
    x_source = source_avg_df[channel_cols].to_numpy(dtype=float)
    groups_source = source_avg_df["sample_id"].to_numpy(dtype=int)

    target_models: dict[str, Any] = {}
    target_manifest: dict[str, Any] = {}

    for target in target_cols:
        model_name = str(selected_models[target])
        if model_name not in {"pls_raw", "pls_absorbance"}:
            raise ValueError(f"Unsupported model '{model_name}' for '{target}'")
        preprocessing = "absorbance" if model_name == "pls_absorbance" else "raw"

        x_in = (
            apply_absorbance_transform(x_source, reference_scale=absorbance_reference_scale)
            if preprocessing == "absorbance"
            else x_source
        )
        y_source = source_avg_df[target].to_numpy(dtype=float)

        tuning = _select_best_pls_params(
            x_train=x_in,
            y_train=y_source,
            groups_train=groups_source,
            inner_n_folds=inner_n_folds,
            max_pls_components=max_pls_components,
            pls_scale=pls_scale,
            savgol_cfg=None,
        )
        n_comp = int(tuning["best_params"]["n_components"])
        inner_cv_rmse = float(tuning["best_params"]["inner_cv_rmse"])

        estimator = PLSRegression(n_components=n_comp, scale=pls_scale)
        estimator.fit(x_in, y_source)

        safe_target = target.replace("/", "_")
        model_filename = f"{safe_target}_{model_name}.joblib"
        joblib.dump(estimator, output_dir / model_filename)

        target_models[target] = estimator
        target_manifest[target] = {
            "model_name": model_name,
            "preprocessing": preprocessing,
            "n_components": n_comp,
            "inner_cv_rmse": inner_cv_rmse,
            "pls_scale": bool(pls_scale),
            "absorbance_reference_scale": (
                float(absorbance_reference_scale) if preprocessing == "absorbance" else None
            ),
            "model_file": model_filename,
        }

    # 3. Fit SST separately for each transfer/new scanner using ONLY the 6 standards.
    ref_scanner_df = get_scanner_averaged_samples(
        labeled_df=labeled_df,
        scanner_id=int(sst_ref_scanner_id),
        channel_cols=channel_cols,
        target_cols=target_cols,
    )
    x_std_a = _index_spectra_by_sample(ref_scanner_df, standard_ids, channel_cols)

    sst_models: dict[int, SSTTransfer] = {}
    sst_manifest: dict[str, str] = {}
    for target_sid in sorted(int(s) for s in transfer_scanners):
        # Filter strictly to standard_ids; ignore all other labeled spectra on this scanner.
        std_only_labeled = labeled_df.loc[
            (labeled_df["scanner_id"] == target_sid)
            & (labeled_df["sample_id"].isin(standard_ids))
        ]
        target_std_df = get_scanner_averaged_samples(
            labeled_df=std_only_labeled,
            scanner_id=target_sid,
            channel_cols=channel_cols,
            target_cols=target_cols,
        )
        x_std_b = _index_spectra_by_sample(target_std_df, standard_ids, channel_cols)
        sst = SSTTransfer(n_components=sst_n_components).fit(x_std_a, x_std_b)

        sst_filename = f"sst_scanner_{target_sid}.joblib"
        joblib.dump(sst, output_dir / sst_filename)
        sst_models[target_sid] = sst
        sst_manifest[str(target_sid)] = sst_filename

    # 4. Fit review rule once on all 24 labeled source samples (GroupKFold OOF thresholds).
    source_labeled_scans = labeled_df.loc[labeled_df["scanner_id"].isin(source_scanners)]
    repeat_disp = SpectralReviewRule.compute_repeat_dispersion(source_labeled_scans, channel_cols)
    source_with_disp = source_avg_df.merge(repeat_disp, on=["scanner_id", "sample_id"], how="left")

    review_rule = SpectralReviewRule(
        pca_n_components=pca_n_components,
        quantile_threshold=quantile_threshold,
        pred_min=pred_min,
        pred_max=pred_max,
    ).fit(
        train_spectra=source_with_disp[channel_cols].to_numpy(dtype=float),
        train_repeat_stds=source_with_disp["mean_repeat_std"].to_numpy(dtype=float),
        train_groups=source_with_disp["sample_id"].to_numpy(dtype=int),
        inner_n_folds=inner_n_folds,
    )
    review_filename = "review_rule.joblib"
    joblib.dump(review_rule, output_dir / review_filename)

    assert review_rule.thresholds_ is not None
    manifest = {
        "source_scanners": sorted(int(s) for s in source_scanners),
        "transfer_scanners": sorted(int(s) for s in transfer_scanners),
        "sst_reference_scanner": int(sst_ref_scanner_id),
        "sst_n_components": int(sst_n_components),
        "standard_sample_ids": standard_ids,
        "n_source_samples": len(all_source_ids),
        "n_source_averaged_rows": int(len(source_avg_df)),
        "expected_scans_per_sample": int(expected_scans_per_sample),
        "n_channels": len(channel_cols),
        "channel_cols": channel_cols,
        "target_cols": list(target_cols),
        "absorbance_reference_scale": float(absorbance_reference_scale),
        "targets": target_manifest,
        "sst_models": sst_manifest,
        "review_rule_file": review_filename,
        "review_thresholds": {
            "pca_n_components": review_rule.thresholds_.pca_n_components,
            "quantile_threshold": review_rule.thresholds_.quantile_threshold,
            "repeat_std_limit": review_rule.thresholds_.repeat_std_limit,
            "t2_limit": review_rule.thresholds_.t2_limit,
            "q_rmse_limit": review_rule.thresholds_.q_rmse_limit,
            "pred_min": review_rule.thresholds_.pred_min,
            "pred_max": review_rule.thresholds_.pred_max,
        },
    }
    with (output_dir / "frozen_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    return {
        "manifest": manifest,
        "target_models": target_models,
        "sst_models": sst_models,
        "review_rule": review_rule,
    }


def load_frozen_bundle(frozen_dir: Path) -> dict[str, Any]:
    """Load frozen models, SST transformers, and review rule from disk."""
    manifest_path = frozen_dir / "frozen_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Frozen manifest not found: {manifest_path}. Run scripts/step_5.py first."
        )

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    target_models: dict[str, Any] = {}
    for target, t_info in manifest["targets"].items():
        m_path = frozen_dir / t_info["model_file"]
        if not m_path.is_file():
            raise FileNotFoundError(f"Frozen target model not found: {m_path}")
        target_models[target] = joblib.load(m_path)

    sst_models: dict[int, SSTTransfer] = {}
    for sid_str, sst_file in manifest["sst_models"].items():
        s_path = frozen_dir / sst_file
        if not s_path.is_file():
            raise FileNotFoundError(f"Frozen SST model not found: {s_path}")
        sst_models[int(sid_str)] = joblib.load(s_path)

    rule_path = frozen_dir / manifest["review_rule_file"]
    if not rule_path.is_file():
        raise FileNotFoundError(f"Frozen review rule not found: {rule_path}")
    review_rule = joblib.load(rule_path)

    return {
        "manifest": manifest,
        "target_models": target_models,
        "sst_models": sst_models,
        "review_rule": review_rule,
    }
