"""Run Step 5: Freeze models and run blind inference on reserved samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow direct execution via `python scripts/step_5.py` from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_all_scanners, load_config, load_reference_values
from src.step_1.decode_the_readings import decode_all_scanners
from src.step_1.verify_the_join import verify_join_and_completeness
from src.step_2.validation_split import (
    average_repeats_per_sample_scanner,
    filter_source_labeled_scans,
)
from src.step_5.freeze_and_package import freeze_and_save_bundle, load_frozen_bundle
from src.step_5.inference import run_blind_inference
from src.step_5.plots import save_step5_plots
from src.step_5.report_generator import generate_offline_report


def parse_args() -> argparse.Namespace:
    """Parse CLI options for Step 5 freezing vs inference-only execution."""
    parser = argparse.ArgumentParser(description="Run Step 5 model freezing and blind inference.")
    parser.add_argument(
        "--inference-only",
        action="store_true",
        help="Skip refitting and run blind inference directly from saved frozen models.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute Step 5 model packaging and blind sample prediction."""
    args = parse_args()
    config = load_config(PROJECT_ROOT / "config.yaml")

    paths_cfg = config["paths"]
    scanners_cfg = config["scanners"]
    data_cfg = config["data"]
    step2_cfg = config["step_2"]
    step3_cfg = config["step_3"]
    step4_cfg = config["step_4"]
    step5_cfg = config["step_5"]

    data_dir = PROJECT_ROOT / paths_cfg["data_dir"]
    ref_path = PROJECT_ROOT / paths_cfg["reference_file"]
    out_dir = PROJECT_ROOT / paths_cfg["step_5_dir"]
    frozen_dir = out_dir / str(step5_cfg["frozen_models_subdir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    num_wavenumbers = int(data_cfg["num_wavenumbers"])
    sample_id_col = str(data_cfg["reference_sample_id_col"])
    target_cols = list(data_cfg["target_columns"])
    source_scanners = [int(s) for s in scanners_cfg["source"]]
    transfer_scanners = [int(scanners_cfg["transfer"]), int(scanners_cfg["final"])]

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
    labeled_df = join_result["labeled_df"]
    blind_df = join_result["blind_df"]

    if args.inference_only:
        bundle = load_frozen_bundle(frozen_dir)
    else:
        source_scan_df = filter_source_labeled_scans(labeled_df, source_scanners)
        source_avg_df = average_repeats_per_sample_scanner(
            source_scan_df, channel_cols=channel_cols, target_cols=target_cols
        )
        rule_cfg = step4_cfg["review_rule"]
        bundle = freeze_and_save_bundle(
            labeled_df=labeled_df,
            source_avg_df=source_avg_df,
            channel_cols=channel_cols,
            target_cols=target_cols,
            selected_models=dict(step2_cfg["selected_models"]),
            source_scanners=source_scanners,
            transfer_scanners=transfer_scanners,
            sst_ref_scanner_id=int(step3_cfg["sst_reference_scanner"]),
            output_dir=frozen_dir,
            n_standards=int(step3_cfg["n_standards"]),
            sst_n_components=int(step3_cfg["sst_n_components"]),
            inner_n_folds=int(step2_cfg["inner_n_folds"]),
            max_pls_components=int(step2_cfg["max_pls_components"]),
            pls_scale=bool(step2_cfg["pls_scale"]),
            absorbance_reference_scale=float(step2_cfg["absorbance_reference_scale"]),
            pca_n_components=int(rule_cfg["pca_n_components"]),
            quantile_threshold=float(rule_cfg["quantile_threshold"]),
            pred_min=float(rule_cfg["pred_min"]),
            pred_max=float(rule_cfg["pred_max"]),
            expected_scans_per_sample=int(step5_cfg["expected_scans_per_sample"]),
        )

    predictions_df, details_df = run_blind_inference(blind_df=blind_df, bundle=bundle)

    predictions_path = out_dir / str(step5_cfg["predictions_filename"])
    predictions_df.to_csv(predictions_path, index=False)
    details_df.to_csv(out_dir / "blind_predictions_detailed.csv", index=False)

    plots_dir = out_dir / "plots"
    key_scanners = (
        int(step3_cfg["comparison_source_scanner"]),
        int(scanners_cfg["transfer"]),
        int(scanners_cfg["final"]),
    )
    saved_plots = save_step5_plots(
        output_dir=plots_dir,
        details_df=details_df,
        manifest=bundle["manifest"],
        target_cols=target_cols,
        key_scanners=key_scanners,
    )

    summary_payload = {
        "mode": "inference_only" if args.inference_only else "freeze_and_predict",
        "blind_sample_ids": join_result["blind_sample_ids"],
        "n_prediction_rows": int(len(predictions_df)),
        "flagged_count": int(predictions_df["review"].sum()),
        "predictions_file": str(predictions_path.relative_to(PROJECT_ROOT)),
        "saved_plots": [str(p.relative_to(PROJECT_ROOT)) for p in saved_plots],
        "frozen_manifest": bundle["manifest"],
    }
    with (out_dir / "step5_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    if not args.inference_only and "report_path" in step5_cfg:
        report_path = PROJECT_ROOT / str(step5_cfg["report_path"])
        generate_offline_report(
            results_dir=PROJECT_ROOT / paths_cfg["results_dir"],
            report_path=report_path,
        )
        print(f"Generated offline HTML report: {report_path}")

    print("=== STEP 5: FROZEN PACKAGING & BLIND INFERENCE ===")
    print(f"Mode: {summary_payload['mode']}")
    print(f"Selected standards (source data alone): {bundle['manifest']['standard_sample_ids']}")
    for target, t_info in bundle["manifest"]["targets"].items():
        print(
            f"  {target}: model={t_info['model_name']}, "
            f"n_components={t_info['n_components']}, "
            f"inner_cv_rmse={t_info['inner_cv_rmse']:.4f}"
        )
    print(
        f"Predictions: {len(predictions_df)} rows | "
        f"Flagged for review (review=1): {int(predictions_df['review'].sum())}"
    )
    print("\n--- Blind Predictions Preview ---")
    print(predictions_df.to_string(index=False))
    print(f"\nSaved Step 5 outputs to: {out_dir}")


if __name__ == "__main__":
    main()
