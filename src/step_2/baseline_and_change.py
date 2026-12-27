"""Baseline models and Savitzky-Golay 1st-derivative comparison for Step 2."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.spatial.distance import cdist
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


@dataclass(frozen=True)
class SavgolConfig:
    """Configuration for Savitzky-Golay spectral differentiation."""

    deriv: int = 1
    polyorder: int = 2
    window_lengths: tuple[int, ...] = (5, 7, 9, 11, 15, 21)
    delta: float = 1.0
    mode: str = "interp"


@dataclass(frozen=True)
class SVRConfig:
    """Hyperparameter grid for RBF-kernel Support Vector Regression."""

    c_grid: tuple[float, ...] = (1.0, 10.0, 50.0, 100.0)
    gamma_grid: tuple[str | float, ...] = ("scale", 0.01, 0.001)
    epsilon_grid: tuple[float, ...] = (0.1, 0.5, 1.0)


@dataclass(frozen=True)
class LWRPLSConfig:
    """Hyperparameter grid for Locally Weighted Regression on PLS scores."""

    n_components_grid: tuple[int, ...] = (3, 5, 7, 10)
    n_neighbors_grid: tuple[int, ...] = (15, 25, 40, 60)
    ridge_alpha: float = 1.0


def apply_absorbance_transform(
    spectra: np.ndarray,
    reference_scale: float = 100.0,
) -> np.ndarray:
    """Convert reflectance percentage spectra to pseudo-absorbance log10(scale / R)."""
    arr = np.asarray(spectra, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D spectral array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Spectral matrix contains non-finite values")
    if reference_scale <= 0:
        raise ValueError(f"reference_scale must be positive, got {reference_scale}")
    if np.any(arr <= 0):
        raise ValueError(
            "Reflectance values must be strictly positive (> 0) for log10 absorbance transform"
        )
    return np.log10(reference_scale / arr)


def apply_savgol_derivative(
    spectra: np.ndarray,
    window_length: int,
    polyorder: int = 2,
    deriv: int = 1,
    delta: float = 1.0,
    mode: str = "interp",
) -> np.ndarray:
    """Apply row-wise Savitzky-Golay filtering to a 2D spectral matrix."""
    arr = np.asarray(spectra, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D spectral array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Spectral matrix contains non-finite values")
    if deriv < 0 or polyorder < 0 or deriv > polyorder:
        raise ValueError(
            f"Invalid Savitzky-Golay order: deriv={deriv}, polyorder={polyorder}"
        )
    if window_length % 2 == 0 or window_length <= polyorder:
        raise ValueError(
            f"window_length must be odd and > polyorder ({polyorder}), got {window_length}"
        )
    if window_length > arr.shape[1]:
        raise ValueError(
            f"window_length={window_length} exceeds channel count ({arr.shape[1]})"
        )
    if delta <= 0:
        raise ValueError(f"delta must be positive, got {delta}")

    return savgol_filter(
        arr,
        window_length=window_length,
        polyorder=polyorder,
        deriv=deriv,
        delta=delta,
        axis=1,
        mode=mode,
    )


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute RMSEP, MAE, mean signed error (pred - ref), and R2."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError(f"Shape mismatch or empty arrays: {yt.shape} vs {yp.shape}")

    errors = yp - yt
    return {
        "n_predictions": int(yt.size),
        "rmsep": float(np.sqrt(np.mean(errors ** 2))),
        "mae": float(np.mean(np.abs(errors))),
        "mean_signed_error": float(np.mean(errors)),
        "r2": float(r2_score(yt, yp)) if yt.size >= 2 and np.std(yt) > 0 else float("nan"),
    }


def _fit_predict_pls(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    n_components: int,
    pls_scale: bool,
) -> tuple[np.ndarray, PLSRegression]:
    """Fit PLSRegression on training data and return (1D predictions, fitted model)."""
    model = PLSRegression(n_components=n_components, scale=pls_scale)
    model.fit(x_train, y_train)
    return model.predict(x_eval).ravel(), model


def _fit_predict_svr(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    c_val: float,
    gamma_val: str | float,
    epsilon_val: float,
) -> np.ndarray:
    """Fit StandardScaler + RBF SVR inside training data and return 1D predictions."""
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel="rbf", C=float(c_val), gamma=gamma_val, epsilon=float(epsilon_val))),
        ]
    )
    pipeline.fit(x_train, y_train)
    return pipeline.predict(x_eval).ravel()


def _fit_predict_lwr_pls(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    n_components: int,
    n_neighbors: int,
    pls_scale: bool,
    ridge_alpha: float = 1.0,
) -> np.ndarray:
    """Fit PLS projection + scaled-score Locally Weighted Ridge Regression."""
    if n_neighbors < 2:
        raise ValueError(f"n_neighbors must be >= 2, got {n_neighbors}")
    if ridge_alpha <= 0:
        raise ValueError(f"ridge_alpha must be positive, got {ridge_alpha}")

    pls = PLSRegression(n_components=n_components, scale=pls_scale)
    pls.fit(x_train, y_train)

    scores_train = pls.transform(x_train)
    scores_eval = pls.transform(x_eval)

    scaler = StandardScaler()
    z_train = scaler.fit_transform(scores_train)
    z_eval = scaler.transform(scores_eval)

    k_nn = min(int(n_neighbors), len(z_train))
    dists = cdist(z_eval, z_train, metric="euclidean")
    preds = np.empty(len(z_eval), dtype=float)

    for idx in range(len(z_eval)):
        row_dists = dists[idx]
        nbr_idx = np.argpartition(row_dists, kth=k_nn - 1)[:k_nn]
        nbr_dists = row_dists[nbr_idx]
        d_max = float(np.max(nbr_dists))

        if d_max <= 0.0:
            weights = np.ones(k_nn, dtype=float)
        else:
            # Slight margin on d_max guarantees positive weights even when neighbors tie at d_max.
            u = nbr_dists / (d_max * (1.0 + 1e-6))
            weights = (1.0 - np.clip(u, 0.0, 1.0) ** 3) ** 3

        local_model = Ridge(alpha=float(ridge_alpha))
        local_model.fit(z_train[nbr_idx], y_train[nbr_idx], sample_weight=weights)
        preds[idx] = float(local_model.predict(z_eval[idx : idx + 1])[0])

    return preds


def _get_inner_group_splits(
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    inner_n_folds: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    """Build GroupKFold splits inside a training fold and return min train row count."""
    unique_groups = np.unique(groups_train)
    n_splits = min(int(inner_n_folds), len(unique_groups))
    if n_splits < 2:
        raise ValueError(
            f"Need at least 2 unique sample groups for inner CV, got {len(unique_groups)}"
        )

    splitter = GroupKFold(n_splits=n_splits)
    inner_splits = list(splitter.split(x_train, y_train, groups_train))
    min_inner_train_rows = min(len(tr_idx) for tr_idx, _ in inner_splits)
    return inner_splits, min_inner_train_rows


def _select_best_pls_params(
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    inner_n_folds: int,
    max_pls_components: int,
    pls_scale: bool,
    savgol_cfg: SavgolConfig | None = None,
) -> dict[str, Any]:
    """Tune PLS component count (and optional Savitzky-Golay window) inside training data."""
    inner_splits, min_inner_train_rows = _get_inner_group_splits(
        x_train, y_train, groups_train, inner_n_folds
    )
    max_allowed_comp = min(
        int(max_pls_components),
        min_inner_train_rows - 1,
        x_train.shape[1],
    )
    if max_allowed_comp < 1:
        raise ValueError("Insufficient training rows/features to fit at least 1 PLS component")

    if savgol_cfg is None:
        window_candidates: list[int | None] = [None]
    else:
        window_candidates = [int(w) for w in savgol_cfg.window_lengths]

    best_score = float("inf")
    best_params: dict[str, Any] = {}
    tuning_records: list[dict[str, Any]] = []

    for window_len in window_candidates:
        if window_len is None:
            x_transformed = x_train
        else:
            assert savgol_cfg is not None
            x_transformed = apply_savgol_derivative(
                x_train,
                window_length=window_len,
                polyorder=savgol_cfg.polyorder,
                deriv=savgol_cfg.deriv,
                delta=savgol_cfg.delta,
                mode=savgol_cfg.mode,
            )

        for n_comp in range(1, max_allowed_comp + 1):
            oof_pred = np.empty_like(y_train, dtype=float)
            for tr_idx, va_idx in inner_splits:
                pred_va, _ = _fit_predict_pls(
                    x_transformed[tr_idx],
                    y_train[tr_idx],
                    x_transformed[va_idx],
                    n_components=n_comp,
                    pls_scale=pls_scale,
                )
                oof_pred[va_idx] = pred_va

            inner_rmse = float(np.sqrt(np.mean((oof_pred - y_train) ** 2)))
            tuning_records.append(
                {
                    "window_length": window_len,
                    "n_components": int(n_comp),
                    "inner_cv_rmse": inner_rmse,
                }
            )
            if inner_rmse < best_score:
                best_score = inner_rmse
                best_params = {
                    "window_length": window_len,
                    "n_components": int(n_comp),
                    "inner_cv_rmse": inner_rmse,
                }

    return {
        "best_params": best_params,
        "tuning_records": tuning_records,
    }


def _select_best_svr_params(
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    inner_n_folds: int,
    svr_cfg: SVRConfig,
) -> dict[str, Any]:
    """Tune RBF SVR hyperparameters inside training data using inner GroupKFold."""
    inner_splits, _ = _get_inner_group_splits(
        x_train, y_train, groups_train, inner_n_folds
    )
    best_score = float("inf")
    best_params: dict[str, Any] = {}
    tuning_records: list[dict[str, Any]] = []

    for c_val in svr_cfg.c_grid:
        for gamma_val in svr_cfg.gamma_grid:
            for eps_val in svr_cfg.epsilon_grid:
                oof_pred = np.empty_like(y_train, dtype=float)
                for tr_idx, va_idx in inner_splits:
                    oof_pred[va_idx] = _fit_predict_svr(
                        x_train[tr_idx],
                        y_train[tr_idx],
                        x_train[va_idx],
                        c_val=float(c_val),
                        gamma_val=gamma_val,
                        epsilon_val=float(eps_val),
                    )
                inner_rmse = float(np.sqrt(np.mean((oof_pred - y_train) ** 2)))
                rec = {
                    "svr_c": float(c_val),
                    "svr_gamma": str(gamma_val),
                    "svr_epsilon": float(eps_val),
                    "inner_cv_rmse": inner_rmse,
                }
                tuning_records.append(rec)
                if inner_rmse < best_score:
                    best_score = inner_rmse
                    best_params = {
                        "c_val": float(c_val),
                        "gamma_val": gamma_val,
                        "epsilon_val": float(eps_val),
                        "inner_cv_rmse": inner_rmse,
                    }

    return {"best_params": best_params, "tuning_records": tuning_records}


def _select_best_lwr_pls_params(
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    inner_n_folds: int,
    pls_scale: bool,
    lwr_cfg: LWRPLSConfig,
) -> dict[str, Any]:
    """Tune (n_components, n_neighbors) for LWR on PLS scores inside training data."""
    inner_splits, min_inner_train_rows = _get_inner_group_splits(
        x_train, y_train, groups_train, inner_n_folds
    )
    max_comp = min(min_inner_train_rows - 1, x_train.shape[1])
    feasible_comps = [int(k) for k in lwr_cfg.n_components_grid if 1 <= int(k) <= max_comp]
    feasible_neighbors = [
        int(k) for k in lwr_cfg.n_neighbors_grid if 2 <= int(k) <= min_inner_train_rows
    ]
    if not feasible_comps or not feasible_neighbors:
        raise ValueError(
            f"No feasible LWR-PLS grid for min_inner_train_rows={min_inner_train_rows}: "
            f"comps={lwr_cfg.n_components_grid}, neighbors={lwr_cfg.n_neighbors_grid}"
        )

    best_score = float("inf")
    best_params: dict[str, Any] = {}
    tuning_records: list[dict[str, Any]] = []

    for n_comp in feasible_comps:
        for n_nbrs in feasible_neighbors:
            oof_pred = np.empty_like(y_train, dtype=float)
            for tr_idx, va_idx in inner_splits:
                oof_pred[va_idx] = _fit_predict_lwr_pls(
                    x_train[tr_idx],
                    y_train[tr_idx],
                    x_train[va_idx],
                    n_components=n_comp,
                    n_neighbors=n_nbrs,
                    pls_scale=pls_scale,
                    ridge_alpha=lwr_cfg.ridge_alpha,
                )
            inner_rmse = float(np.sqrt(np.mean((oof_pred - y_train) ** 2)))
            tuning_records.append(
                {
                    "n_components": n_comp,
                    "lwr_neighbors": n_nbrs,
                    "inner_cv_rmse": inner_rmse,
                }
            )
            if inner_rmse < best_score:
                best_score = inner_rmse
                best_params = {
                    "n_components": n_comp,
                    "n_neighbors": n_nbrs,
                    "inner_cv_rmse": inner_rmse,
                }

    return {"best_params": best_params, "tuning_records": tuning_records}


def _run_single_model_fold(
    model_name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    x_val: np.ndarray,
    inner_n_folds: int,
    max_pls_components: int,
    pls_scale: bool,
    savgol_cfg: SavgolConfig,
    absorbance_reference_scale: float,
    svr_cfg: SVRConfig,
    lwr_cfg: LWRPLSConfig,
) -> dict[str, Any]:
    """Fit, tune inside training data, and predict one model on a single outer fold."""
    if model_name == "training_mean":
        return {
            "y_pred": np.full(len(x_val), float(np.mean(y_train)), dtype=float),
            "selected_n_components": None,
            "selected_window_length": None,
            "selected_params": None,
            "inner_cv_rmse": None,
            "tuning_records": [],
        }

    if model_name in {"pls_raw", "pls_savgol_d1", "pls_absorbance"}:
        use_abs = model_name == "pls_absorbance"
        model_sg = savgol_cfg if model_name == "pls_savgol_d1" else None

        if use_abs:
            x_tr_base = apply_absorbance_transform(
                x_train, reference_scale=absorbance_reference_scale
            )
            x_va_base = apply_absorbance_transform(
                x_val, reference_scale=absorbance_reference_scale
            )
        else:
            x_tr_base, x_va_base = x_train, x_val

        tuning = _select_best_pls_params(
            x_train=x_tr_base,
            y_train=y_train,
            groups_train=groups_train,
            inner_n_folds=inner_n_folds,
            max_pls_components=max_pls_components,
            pls_scale=pls_scale,
            savgol_cfg=model_sg,
        )
        best = tuning["best_params"]
        n_comp = int(best["n_components"])
        win_len = best["window_length"]

        if model_sg is None:
            x_tr_fit, x_va_eval = x_tr_base, x_va_base
        else:
            assert win_len is not None
            x_tr_fit = apply_savgol_derivative(
                x_tr_base,
                window_length=win_len,
                polyorder=model_sg.polyorder,
                deriv=model_sg.deriv,
                delta=model_sg.delta,
                mode=model_sg.mode,
            )
            x_va_eval = apply_savgol_derivative(
                x_va_base,
                window_length=win_len,
                polyorder=model_sg.polyorder,
                deriv=model_sg.deriv,
                delta=model_sg.delta,
                mode=model_sg.mode,
            )

        y_pred, fitted_model = _fit_predict_pls(
            x_tr_fit,
            y_train,
            x_va_eval,
            n_components=n_comp,
            pls_scale=pls_scale,
        )
        selected = {"n_components": n_comp}
        if win_len is not None:
            selected["window_length"] = int(win_len)
        return {
            "y_pred": y_pred,
            "fitted_model": fitted_model,
            "selected_n_components": n_comp,
            "selected_window_length": win_len,
            "selected_params": json.dumps(selected),
            "inner_cv_rmse": float(best["inner_cv_rmse"]),
            "tuning_records": tuning["tuning_records"],
        }

    if model_name == "svr_rbf":
        tuning = _select_best_svr_params(
            x_train=x_train,
            y_train=y_train,
            groups_train=groups_train,
            inner_n_folds=inner_n_folds,
            svr_cfg=svr_cfg,
        )
        best = tuning["best_params"]
        y_pred = _fit_predict_svr(
            x_train=x_train,
            y_train=y_train,
            x_eval=x_val,
            c_val=float(best["c_val"]),
            gamma_val=best["gamma_val"],
            epsilon_val=float(best["epsilon_val"]),
        )
        selected = {
            "C": float(best["c_val"]),
            "gamma": best["gamma_val"],
            "epsilon": float(best["epsilon_val"]),
        }
        return {
            "y_pred": y_pred,
            "selected_n_components": None,
            "selected_window_length": None,
            "selected_params": json.dumps(selected),
            "inner_cv_rmse": float(best["inner_cv_rmse"]),
            "tuning_records": tuning["tuning_records"],
        }

    if model_name == "lwr_pls":
        tuning = _select_best_lwr_pls_params(
            x_train=x_train,
            y_train=y_train,
            groups_train=groups_train,
            inner_n_folds=inner_n_folds,
            pls_scale=pls_scale,
            lwr_cfg=lwr_cfg,
        )
        best = tuning["best_params"]
        n_comp = int(best["n_components"])
        n_nbrs = int(best["n_neighbors"])
        y_pred = _fit_predict_lwr_pls(
            x_train=x_train,
            y_train=y_train,
            x_eval=x_val,
            n_components=n_comp,
            n_neighbors=n_nbrs,
            pls_scale=pls_scale,
            ridge_alpha=lwr_cfg.ridge_alpha,
        )
        selected = {"n_components": n_comp, "n_neighbors": n_nbrs}
        return {
            "y_pred": y_pred,
            "selected_n_components": n_comp,
            "selected_window_length": None,
            "selected_params": json.dumps(selected),
            "inner_cv_rmse": float(best["inner_cv_rmse"]),
            "tuning_records": tuning["tuning_records"],
        }

    raise ValueError(f"Unknown model_name: {model_name}")


def evaluate_models_on_splits(
    averaged_df: pd.DataFrame,
    splits: list[dict[str, Any]],
    channel_cols: list[str],
    target_cols: list[str],
    inner_n_folds: int = 5,
    max_pls_components: int = 15,
    pls_scale: bool = False,
    savgol_cfg: SavgolConfig | None = None,
    absorbance_reference_scale: float = 100.0,
    svr_cfg: SVRConfig | None = None,
    lwr_cfg: LWRPLSConfig | None = None,
) -> dict[str, pd.DataFrame]:
    """Compare baseline, preprocessed PLS, and nonlinear models on identical splits."""
    sg_cfg = savgol_cfg or SavgolConfig()
    rbf_svr_cfg = svr_cfg or SVRConfig()
    lwr_pls_cfg = lwr_cfg or LWRPLSConfig()

    model_names = [
        "training_mean",
        "pls_raw",
        "pls_savgol_d1",
        "pls_absorbance",
        "svr_rbf",
        "lwr_pls",
    ]

    prediction_frames: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = []
    fitted_models: dict[tuple[str, str, int], Any] = {}

    for target in target_cols:
        for split in splits:
            fold_id = int(split["fold"])
            train_mask = averaged_df["sample_id"].isin(split["train_sample_ids"])
            val_mask = averaged_df["sample_id"].isin(split["val_sample_ids"])

            train_df = averaged_df.loc[train_mask].reset_index(drop=True)
            val_df = averaged_df.loc[val_mask].reset_index(drop=True)

            # Assert zero sample-ID overlap on the actual model inputs.
            if not set(train_df["sample_id"]).isdisjoint(set(val_df["sample_id"])):
                raise AssertionError(f"Sample ID overlap detected in fold {fold_id}")

            x_train = train_df[channel_cols].to_numpy(dtype=float)
            y_train = train_df[target].to_numpy(dtype=float)
            groups_train = train_df["sample_id"].to_numpy(dtype=int)

            x_val = val_df[channel_cols].to_numpy(dtype=float)
            y_val = val_df[target].to_numpy(dtype=float)

            for model_name in model_names:
                outcome = _run_single_model_fold(
                    model_name=model_name,
                    x_train=x_train,
                    y_train=y_train,
                    groups_train=groups_train,
                    x_val=x_val,
                    inner_n_folds=inner_n_folds,
                    max_pls_components=max_pls_components,
                    pls_scale=pls_scale,
                    savgol_cfg=sg_cfg,
                    absorbance_reference_scale=absorbance_reference_scale,
                    svr_cfg=rbf_svr_cfg,
                    lwr_cfg=lwr_pls_cfg,
                )
                y_pred = outcome["y_pred"]
                n_comp_used = outcome["selected_n_components"]
                win_used = outcome["selected_window_length"]
                if "fitted_model" in outcome and outcome["fitted_model"] is not None:
                    fitted_models[(target, model_name, fold_id)] = outcome["fitted_model"]

                for rec in outcome["tuning_records"]:
                    tuning_rows.append(
                        {
                            "target": target,
                            "model": model_name,
                            "fold": fold_id,
                            **rec,
                        }
                    )

                fold_metrics = compute_regression_metrics(y_val, y_pred)
                fold_rows.append(
                    {
                        "target": target,
                        "model": model_name,
                        "fold": fold_id,
                        "selected_n_components": n_comp_used,
                        "selected_window_length": win_used,
                        "selected_params": outcome["selected_params"],
                        "inner_cv_rmse": outcome["inner_cv_rmse"],
                        **fold_metrics,
                    }
                )

                pred_frame = val_df[["scanner_id", "sample_id"]].copy()
                pred_frame["target"] = target
                pred_frame["model"] = model_name
                pred_frame["fold"] = fold_id
                pred_frame["y_true"] = y_val
                pred_frame["y_pred"] = y_pred
                pred_frame["error"] = y_pred - y_val
                pred_frame["selected_n_components"] = n_comp_used
                pred_frame["selected_window_length"] = win_used
                pred_frame["selected_params"] = outcome["selected_params"]
                prediction_frames.append(pred_frame)

    oof_df = pd.concat(prediction_frames, axis=0, ignore_index=True)
    fold_results_df = pd.DataFrame(fold_rows)
    tuning_df = pd.DataFrame(tuning_rows)

    summary_rows: list[dict[str, Any]] = []
    for (target, model_name), grp in oof_df.groupby(["target", "model"], sort=False):
        overall = compute_regression_metrics(
            grp["y_true"].to_numpy(dtype=float),
            grp["y_pred"].to_numpy(dtype=float),
        )
        # Also compute per-sample equal-weight metrics (averaging predictions across scanners per sample).
        sample_avg = grp.groupby("sample_id", as_index=False)[["y_true", "y_pred"]].mean()
        sample_metrics = compute_regression_metrics(
            sample_avg["y_true"].to_numpy(dtype=float),
            sample_avg["y_pred"].to_numpy(dtype=float),
        )
        model_folds = fold_results_df.loc[
            (fold_results_df["target"] == target) & (fold_results_df["model"] == model_name)
        ]
        summary_rows.append(
            {
                "target": target,
                "model": model_name,
                "n_oof_rows": overall["n_predictions"],
                "rmsep": overall["rmsep"],
                "mae": overall["mae"],
                "mean_signed_error": overall["mean_signed_error"],
                "r2": overall["r2"],
                "sample_avg_rmsep": sample_metrics["rmsep"],
                "sample_avg_mae": sample_metrics["mae"],
                "fold_rmsep_mean": float(model_folds["rmsep"].mean()),
                "fold_rmsep_std": float(model_folds["rmsep"].std(ddof=1)),
                "median_n_components": (
                    float(model_folds["selected_n_components"].median())
                    if model_folds["selected_n_components"].notna().any()
                    else None
                ),
                "median_window_length": (
                    float(model_folds["selected_window_length"].median())
                    if model_folds["selected_window_length"].notna().any()
                    else None
                ),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    return {
        "oof_predictions": oof_df,
        "fold_results": fold_results_df,
        "model_comparison": summary_df,
        "tuning_curves": tuning_df,
        "fitted_models": fitted_models,
    }


def save_selected_models(
    model_dir: Path,
    selected_models: dict[str, str],
    splits: list[dict[str, Any]],
    eval_results: dict[str, Any],
    target_cols: list[str],
    channel_cols: list[str],
    pls_scale: bool,
    absorbance_reference_scale: float,
) -> Path:
    """Persist per-fold selected source models and parameters for downstream Step 3."""
    model_dir.mkdir(parents=True, exist_ok=True)
    fold_results_df = eval_results["fold_results"]
    fitted_models = eval_results["fitted_models"]

    per_target_payload: dict[str, Any] = {}
    for target in target_cols:
        if target not in selected_models:
            raise KeyError(f"Target '{target}' missing from step_2.selected_models")
        model_name = str(selected_models[target])
        if model_name not in {"pls_raw", "pls_absorbance"}:
            raise ValueError(
                f"Selected model '{model_name}' for '{target}' is not a supported PLS model "
                "('pls_raw' or 'pls_absorbance')"
            )

        safe_target = target.replace("/", "_")
        preprocessing = "absorbance" if model_name == "pls_absorbance" else "raw"

        target_folds = fold_results_df.loc[
            (fold_results_df["target"] == target) & (fold_results_df["model"] == model_name)
        ].sort_values("fold")
        if len(target_folds) != len(splits):
            raise ValueError(
                f"Expected {len(splits)} fold rows for ({target}, {model_name}), "
                f"found {len(target_folds)}"
            )

        fold_entries: list[dict[str, Any]] = []
        split_by_fold = {int(s["fold"]): s for s in splits}

        for _, row in target_folds.iterrows():
            fold_id = int(row["fold"])
            key = (target, model_name, fold_id)
            if key not in fitted_models:
                raise KeyError(f"Missing fitted estimator for {key}")

            estimator: PLSRegression = fitted_models[key]
            artifact_name = f"{safe_target}_{model_name}_fold_{fold_id}.joblib"
            joblib.dump(estimator, model_dir / artifact_name)

            split_info = split_by_fold[fold_id]
            fold_entries.append(
                {
                    "fold": fold_id,
                    "model_file": artifact_name,
                    "n_components": int(row["selected_n_components"]),
                    "inner_cv_rmse": float(row["inner_cv_rmse"]),
                    "outer_val_rmsep": float(row["rmsep"]),
                    "outer_val_mae": float(row["mae"]),
                    "train_sample_ids": split_info["train_sample_ids"],
                    "val_sample_ids": split_info["val_sample_ids"],
                    "intercept": float(np.asarray(estimator.intercept_, dtype=float).ravel()[0]),
                    "coef": np.asarray(estimator.coef_, dtype=float).ravel().tolist(),
                }
            )

        per_target_payload[target] = {
            "model_name": model_name,
            "preprocessing": preprocessing,
            "pls_scale": bool(pls_scale),
            "absorbance_reference_scale": (
                float(absorbance_reference_scale) if preprocessing == "absorbance" else None
            ),
            "median_n_components": float(target_folds["selected_n_components"].median()),
            "folds": fold_entries,
        }

    manifest_path = model_dir / "selected_models_params.json"
    manifest = {
        "selected_models": {t: str(selected_models[t]) for t in target_cols},
        "pls_scale": bool(pls_scale),
        "absorbance_reference_scale": float(absorbance_reference_scale),
        "n_channels": len(channel_cols),
        "channel_cols": channel_cols,
        "splits": splits,
        "per_target": per_target_payload,
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    return manifest_path


def _save_oof_scatter_grid(
    oof_df: pd.DataFrame,
    target_cols: list[str],
    model_labels: dict[str, str],
    output_path: Path,
    scanner_colors: dict[int, Any],
    scanner_id: int | None = None,
) -> Path:
    """Save a Predicted-vs-Reference scatter grid for all scanners or one scanner."""
    plot_models = ["pls_raw", "pls_savgol_d1", "pls_absorbance", "svr_rbf", "lwr_pls"]
    plot_df = (
        oof_df
        if scanner_id is None
        else oof_df.loc[oof_df["scanner_id"] == scanner_id]
    )
    if plot_df.empty:
        raise ValueError(f"No OOF predictions found for scanner_id={scanner_id}")

    fig, axes = plt.subplots(
        len(target_cols),
        len(plot_models),
        figsize=(4.6 * len(plot_models), 4.4 * len(target_cols)),
    )
    if len(target_cols) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, target in enumerate(target_cols):
        target_all = oof_df.loc[
            (oof_df["target"] == target) & (oof_df["model"].isin(plot_models))
        ]
        global_min = float(min(target_all["y_true"].min(), target_all["y_pred"].min()))
        global_max = float(max(target_all["y_true"].max(), target_all["y_pred"].max()))
        pad = 0.04 * (global_max - global_min) if global_max > global_min else 1.0
        lims = [global_min - pad, global_max + pad]

        for col_idx, model_name in enumerate(plot_models):
            ax = axes[row_idx, col_idx]
            sub = plot_df.loc[
                (plot_df["target"] == target) & (plot_df["model"] == model_name)
            ]
            yt = sub["y_true"].to_numpy(dtype=float)
            yp = sub["y_pred"].to_numpy(dtype=float)

            for sid, sgrp in sub.groupby("scanner_id", sort=True):
                sid_int = int(sid)
                ax.scatter(
                    sgrp["y_true"],
                    sgrp["y_pred"],
                    s=24 if scanner_id is None else 32,
                    alpha=0.78 if scanner_id is None else 0.85,
                    color=scanner_colors.get(sid_int),
                    label=f"S{sid_int}",
                )
            ax.plot(lims, lims, "k--", linewidth=1.0, label="1:1")
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            metrics = compute_regression_metrics(yt, yp)
            scope = "All Scanners" if scanner_id is None else f"Scanner {scanner_id}"
            ax.set_title(
                f"{target} | {model_labels[model_name]} | {scope}\n(RMSEP={metrics['rmsep']:.2f})"
            )
            ax.set_xlabel("Reference (%)")
            ax.set_ylabel("Predicted (%)")
            ax.grid(True, alpha=0.3)
            if row_idx == 0 and col_idx == len(plot_models) - 1:
                ax.legend(fontsize=7, ncol=2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_step2_plots(
    output_dir: Path,
    oof_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    target_cols: list[str],
) -> list[Path]:
    """Save model comparison and out-of-fold predicted-vs-reference plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    model_order = [
        "training_mean",
        "pls_raw",
        "pls_savgol_d1",
        "pls_absorbance",
        "svr_rbf",
        "lwr_pls",
    ]
    model_labels = {
        "training_mean": "Training Mean",
        "pls_raw": "PLS (Raw)",
        "pls_savgol_d1": "PLS (SavGol d1)",
        "pls_absorbance": "PLS (Absorbance)",
        "svr_rbf": "SVR (RBF)",
        "lwr_pls": "LWR (PLS Scores)",
    }

    # Plot 1: Bar comparison of RMSEP and MAE per target
    fig, axes = plt.subplots(1, len(target_cols), figsize=(9.0 * len(target_cols), 4.8))
    if len(target_cols) == 1:
        axes = [axes]

    for ax, target in zip(axes, target_cols):
        sub = summary_df.loc[summary_df["target"] == target].set_index("model").loc[model_order]
        x = np.arange(len(model_order))
        width = 0.35
        ax.bar(x - width / 2, sub["rmsep"], width, label="RMSEP")
        ax.bar(x + width / 2, sub["mae"], width, label="MAE")
        ax.set_xticks(x)
        ax.set_xticklabels([model_labels[m] for m in model_order], rotation=18)
        ax.set_ylabel("Error (percentage points)")
        ax.set_title(f"{target}: Grouped CV Comparison")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    bar_path = output_dir / "model_comparison_metrics.png"
    fig.savefig(bar_path, dpi=150)
    plt.close(fig)
    saved_paths.append(bar_path)

    # Plot 2 (combined + 5 per-scanner versions): Predicted vs Reference scatter
    sorted_scanners = sorted(int(s) for s in oof_df["scanner_id"].unique())
    palette = plt.get_cmap("tab10").colors
    scanner_colors = {
        sid: palette[idx % len(palette)] for idx, sid in enumerate(sorted_scanners)
    }

    saved_paths.append(
        _save_oof_scatter_grid(
            oof_df=oof_df,
            target_cols=target_cols,
            model_labels=model_labels,
            output_path=output_dir / "oof_predicted_vs_reference.png",
            scanner_colors=scanner_colors,
            scanner_id=None,
        )
    )
    for sid in sorted_scanners:
        saved_paths.append(
            _save_oof_scatter_grid(
                oof_df=oof_df,
                target_cols=target_cols,
                model_labels=model_labels,
                output_path=output_dir / f"oof_predicted_vs_reference_scanner_{sid}.png",
                scanner_colors=scanner_colors,
                scanner_id=sid,
            )
        )

    return saved_paths
