"""Run Step 3: Transfer calibration to Scanner 41 and test standard sensitivity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow direct execution via `python scripts/step_3.py` from the project root.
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
from src.step_3.standard_sensitivity import (
    evaluate_leave_one_standard_out,
    save_sensitivity_plot,
)
from src.step_3.transfer_calibration import (
    evaluate_scanner_transfer,
    get_scanner_averaged_samples,
    load_step2_selected_models,
    save_transfer_plots,
)


def parse_args() -> argparse.Namespace:
    """Parse optional CLI overrides for Step 3."""
    parser = argparse.ArgumentParser(description="Run Step 3 calibration transfer.")
    parser.add_argument(
        "--sst-components",
        type=int,
        default=None,
        help="Optional override for step_3.sst_n_components from config.yaml.",
    )
    parser.add_argument(
        "--sst-ref-scanner",
        type=int,
        default=None,
        help="Optional override for step_3.sst_reference_scanner from config.yaml.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute Step 3 transfer comparison and leave-one-standard-out analysis."""
    args = parse_args()
    config = load_config(PROJECT_ROOT / "config.yaml")

    paths_cfg = config["paths"]
    scanners_cfg = config["scanners"]
    data_cfg = config["data"]
    step3_cfg = config["step_3"]

    data_dir = PROJECT_ROOT / paths_cfg["data_dir"]
    ref_path = PROJECT_ROOT / paths_cfg["reference_file"]
    model_dir = PROJECT_ROOT / paths_cfg["step_2_dir"] / "model"
    out_dir = PROJECT_ROOT / paths_cfg["step_3_dir"]
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    num_wavenumbers = int(data_cfg["num_wavenumbers"])
    sample_id_col = str(data_cfg["reference_sample_id_col"])
    target_cols = list(data_cfg["target_columns"])
    source_scanners = [int(s) for s in scanners_cfg["source"]]
    comparison_scanner_id = int(step3_cfg["comparison_source_scanner"])
    sst_ref_scanner_id = (
        int(args.sst_ref_scanner)
        if args.sst_ref_scanner is not None
        else int(step3_cfg["sst_reference_scanner"])
    )
    target_scanner_id = int(scanners_cfg["transfer"])
    n_standards = int(step3_cfg["n_standards"])
    sst_n_components = (
        int(args.sst_components)
        if args.sst_components is not None
        else int(step3_cfg["sst_n_components"])
    )

    step2_bundle = load_step2_selected_models(model_dir)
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

    source_scan_df = filter_source_labeled_scans(labeled_df, source_scanners)
    source_avg_df = average_repeats_per_sample_scanner(
        source_scan_df, channel_cols=channel_cols, target_cols=target_cols
    )
    comparison_scanner_df = get_scanner_averaged_samples(
        labeled_df,
        scanner_id=comparison_scanner_id,
        channel_cols=channel_cols,
        target_cols=target_cols,
    )
    sst_ref_scanner_df = get_scanner_averaged_samples(
        labeled_df,
        scanner_id=sst_ref_scanner_id,
        channel_cols=channel_cols,
        target_cols=target_cols,
    )
    target_scanner_df = get_scanner_averaged_samples(
        labeled_df, scanner_id=target_scanner_id, channel_cols=channel_cols, target_cols=target_cols
    )

    transfer_res = evaluate_scanner_transfer(
        source_avg_df=source_avg_df,
        comparison_scanner_df=comparison_scanner_df,
        sst_ref_scanner_df=sst_ref_scanner_df,
        target_scanner_df=target_scanner_df,
        step2_bundle=step2_bundle,
        channel_cols=channel_cols,
        target_cols=target_cols,
        n_standards=n_standards,
        sst_n_components=sst_n_components,
        comparison_scanner_id=comparison_scanner_id,
        target_scanner_id=target_scanner_id,
    )

    sensitivity_res = evaluate_leave_one_standard_out(
        ref_scanner_df=sst_ref_scanner_df,
        target_scanner_df=target_scanner_df,
        step2_bundle=step2_bundle,
        standards_manifest=transfer_res["standards_manifest"],
        full_oof_df=transfer_res["oof_transfer_predictions"],
        channel_cols=channel_cols,
        target_cols=target_cols,
        sst_n_components=sst_n_components,
        target_scanner_id=target_scanner_id,
    )

    saved_plots = save_transfer_plots(
        output_dir=plots_dir,
        oof_df=transfer_res["oof_transfer_predictions"],
        summary_df=transfer_res["transfer_summary"],
        target_cols=target_cols,
        ref_scanner_id=comparison_scanner_id,
        target_scanner_id=target_scanner_id,
    )
    saved_plots.append(
        save_sensitivity_plot(
            output_dir=plots_dir,
            per_standard_df=sensitivity_res["per_standard_sensitivity"],
            target_cols=target_cols,
        )
    )

    transfer_res["standards_manifest"].to_csv(out_dir / "standards_manifest.csv", index=False)
    transfer_res["oof_transfer_predictions"].to_csv(
        out_dir / "oof_transfer_predictions.csv", index=False
    )
    transfer_res["transfer_summary"].to_csv(out_dir / "transfer_summary.csv", index=False)
    sensitivity_res["drop_fold_results"].to_csv(
        out_dir / "leave_one_standard_out_folds.csv", index=False
    )
    sensitivity_res["per_standard_sensitivity"].to_csv(
        out_dir / "per_standard_sensitivity.csv", index=False
    )
    sensitivity_res["sensitivity_summary"].to_csv(
        out_dir / "sensitivity_summary.csv", index=False
    )

    summary_payload = {
        "comparison_source_scanner": comparison_scanner_id,
        "sst_reference_scanner": sst_ref_scanner_id,
        "target_scanner": target_scanner_id,
        "n_standards": n_standards,
        "sst_n_components": sst_n_components,
        "selected_models": step2_bundle["manifest"]["selected_models"],
        "saved_plots": [str(p.relative_to(PROJECT_ROOT)) for p in saved_plots],
    }
    with (out_dir / "step3_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    print("=== STEP 3: CALIBRATION TRANSFER TO SCANNER 41 ===")
    print(
        f"Paired SST: Scanner {target_scanner_id} -> Scanner {sst_ref_scanner_id} | "
        f"Comparison vs Scanner {comparison_scanner_id} | "
        f"n_standards={n_standards} | sst_n_components={sst_n_components}"
    )
    print("\n--- Selected Paired Standards per Fold (Kennard-Stone on Source) ---")
    print(transfer_res["standards_manifest"].to_string(index=False))
    print("\n--- Paired Transfer Summary (24 OOF Held-Out Samples) ---")
    print(transfer_res["transfer_summary"].to_string(index=False))
    print("\n--- Sensitivity Summary (6 Standards vs Leave-One-Out 5 Standards) ---")
    print(sensitivity_res["sensitivity_summary"].to_string(index=False))
    print(f"\nSaved Step 3 outputs to: {out_dir}")


if __name__ == "__main__":
    main()
