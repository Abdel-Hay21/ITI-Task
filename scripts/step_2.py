"""Run Step 2: Build a calibration that generalizes to new samples."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow direct execution via `python scripts/step_2.py` from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_all_scanners, load_config, load_reference_values
from src.step_1.decode_the_readings import decode_all_scanners
from src.step_1.verify_the_join import verify_join_and_completeness
from src.step_2.baseline_and_change import (
    LWRPLSConfig,
    SVRConfig,
    SavgolConfig,
    evaluate_models_on_splits,
    save_selected_models,
    save_step2_plots,
)
from src.step_2.expose_leakage import run_leakage_diagnostic, save_leakage_plot
from src.step_2.validation_split import (
    average_repeats_per_sample_scanner,
    create_grouped_sample_splits,
    filter_source_labeled_scans,
    verify_split_disjointness,
)


def main() -> None:
    """Execute Step 2 validation, calibration comparison, and leakage diagnostic."""
    config = load_config(PROJECT_ROOT / "config.yaml")

    paths_cfg = config["paths"]
    scanners_cfg = config["scanners"]
    data_cfg = config["data"]
    step2_cfg = config["step_2"]

    data_dir = PROJECT_ROOT / paths_cfg["data_dir"]
    ref_path = PROJECT_ROOT / paths_cfg["reference_file"]
    out_dir = PROJECT_ROOT / paths_cfg["step_2_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    num_wavenumbers = int(data_cfg["num_wavenumbers"])
    sample_id_col = str(data_cfg["reference_sample_id_col"])
    target_cols = list(data_cfg["target_columns"])
    source_scanners = [int(s) for s in scanners_cfg["source"]]

    scanners = load_all_scanners(data_dir, num_wavenumbers=num_wavenumbers)
    ref_df = load_reference_values(
        ref_path, sample_id_col=sample_id_col, target_cols=target_cols
    )
    decoded_df, _, channel_cols = decode_all_scanners(scanners)
    join_result = verify_join_and_completeness(
        decoded_df=decoded_df,
        ref_df=ref_df,
        sample_id_col=sample_id_col,
        target_cols=target_cols,
    )

    # Strictly restrict calibration work to labeled scans on source scanners.
    source_scan_df = filter_source_labeled_scans(
        labeled_df=join_result["labeled_df"],
        source_scanners=source_scanners,
    )
    source_avg_df = average_repeats_per_sample_scanner(
        scan_df=source_scan_df,
        channel_cols=channel_cols,
        target_cols=target_cols,
    )

    n_folds = int(step2_cfg["n_folds"])
    random_state = int(step2_cfg["random_state"])
    splits = create_grouped_sample_splits(
        sample_ids=source_avg_df["sample_id"].unique().tolist(),
        n_splits=n_folds,
        random_state=random_state,
    )
    split_manifest_df = verify_split_disjointness(source_avg_df, splits)
    verify_split_disjointness(source_scan_df, splits)

    sg_raw_cfg = step2_cfg["savgol"]
    savgol_cfg = SavgolConfig(
        deriv=int(sg_raw_cfg["deriv"]),
        polyorder=int(sg_raw_cfg["polyorder"]),
        window_lengths=tuple(int(w) for w in sg_raw_cfg["window_lengths"]),
        delta=float(sg_raw_cfg["delta"]),
        mode=str(sg_raw_cfg["mode"]),
    )

    svr_raw_cfg = step2_cfg["svr_rbf"]
    svr_cfg = SVRConfig(
        c_grid=tuple(float(c) for c in svr_raw_cfg["c_grid"]),
        gamma_grid=tuple(
            g if isinstance(g, str) else float(g) for g in svr_raw_cfg["gamma_grid"]
        ),
        epsilon_grid=tuple(float(e) for e in svr_raw_cfg["epsilon_grid"]),
    )

    lwr_raw_cfg = step2_cfg["lwr_pls"]
    lwr_cfg = LWRPLSConfig(
        n_components_grid=tuple(int(k) for k in lwr_raw_cfg["n_components_grid"]),
        n_neighbors_grid=tuple(int(k) for k in lwr_raw_cfg["n_neighbors_grid"]),
        ridge_alpha=float(lwr_raw_cfg["ridge_alpha"]),
    )

    eval_results = evaluate_models_on_splits(
        averaged_df=source_avg_df,
        splits=splits,
        channel_cols=channel_cols,
        target_cols=target_cols,
        inner_n_folds=int(step2_cfg["inner_n_folds"]),
        max_pls_components=int(step2_cfg["max_pls_components"]),
        pls_scale=bool(step2_cfg["pls_scale"]),
        savgol_cfg=savgol_cfg,
        absorbance_reference_scale=float(step2_cfg["absorbance_reference_scale"]),
        svr_cfg=svr_cfg,
        lwr_cfg=lwr_cfg,
    )

    leakage_results = run_leakage_diagnostic(
        scan_df=source_scan_df,
        grouped_splits=splits,
        channel_cols=channel_cols,
        target_cols=target_cols,
        n_components=int(step2_cfg["leakage_n_components"]),
        pls_scale=bool(step2_cfg["pls_scale"]),
        random_state=random_state,
    )

    plots_dir = out_dir / "plots"
    saved_plots = save_step2_plots(
        output_dir=plots_dir,
        oof_df=eval_results["oof_predictions"],
        summary_df=eval_results["model_comparison"],
        target_cols=target_cols,
    )
    leakage_plot = save_leakage_plot(
        output_dir=plots_dir,
        leakage_summary=leakage_results["leakage_summary"],
        target_cols=target_cols,
    )
    saved_plots.append(leakage_plot)

    split_manifest_df.to_csv(out_dir / "split_manifest.csv", index=False)
    eval_results["oof_predictions"].to_csv(out_dir / "oof_predictions.csv", index=False)
    eval_results["fold_results"].to_csv(out_dir / "fold_results.csv", index=False)
    eval_results["model_comparison"].to_csv(out_dir / "model_comparison.csv", index=False)
    eval_results["tuning_curves"].to_csv(out_dir / "tuning_curves.csv", index=False)
    leakage_results["leakage_fold_results"].to_csv(
        out_dir / "leakage_fold_results.csv", index=False
    )
    leakage_results["leakage_summary"].to_csv(
        out_dir / "leakage_summary.csv", index=False
    )

    model_dir = out_dir / "model"
    model_manifest_path = save_selected_models(
        model_dir=model_dir,
        selected_models=dict(step2_cfg["selected_models"]),
        splits=splits,
        eval_results=eval_results,
        target_cols=target_cols,
        channel_cols=channel_cols,
        pls_scale=bool(step2_cfg["pls_scale"]),
        absorbance_reference_scale=float(step2_cfg["absorbance_reference_scale"]),
    )

    summary_payload = {
        "source_scanners": source_scanners,
        "n_labeled_samples": int(source_avg_df["sample_id"].nunique()),
        "n_source_scans": int(len(source_scan_df)),
        "n_source_averaged_rows": int(len(source_avg_df)),
        "n_folds": n_folds,
        "random_state": random_state,
        "pls_scale": bool(step2_cfg["pls_scale"]),
        "savgol_config": {
            "deriv": savgol_cfg.deriv,
            "polyorder": savgol_cfg.polyorder,
            "window_lengths": list(savgol_cfg.window_lengths),
            "delta": savgol_cfg.delta,
            "mode": savgol_cfg.mode,
        },
        "splits": splits,
        "model_manifest": str(model_manifest_path.relative_to(PROJECT_ROOT)),
        "saved_plots": [str(p.relative_to(PROJECT_ROOT)) for p in saved_plots],
    }
    with (out_dir / "step2_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    print("=== STEP 2: CALIBRATION & VALIDATION ===")
    print(
        f"Source scanners: {source_scanners} | "
        f"Labeled samples: {source_avg_df['sample_id'].nunique()} | "
        f"Averaged rows: {len(source_avg_df)} | Individual scans: {len(source_scan_df)}"
    )
    print("\n--- Validation Split Manifest (Zero Overlap Verified) ---")
    print(split_manifest_df.to_string(index=False))
    print("\n--- Model Comparison (Grouped 6-Fold CV on Averaged Source Scans) ---")
    print(eval_results["model_comparison"].to_string(index=False))
    print("\n--- Leakage Diagnostic (Scan-Level PLS, Out of Model Selection) ---")
    print(leakage_results["leakage_summary"].to_string(index=False))
    print(f"\nSaved Step 2 outputs to: {out_dir}")


if __name__ == "__main__":
    main()
