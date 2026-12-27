"""Run Step 4: Score errors, quantify uncertainty, investigate failures, and decide."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

# Allow direct execution via `python scripts/step_4.py` from the project root.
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
from src.step_3.transfer_calibration import load_step2_selected_models
from src.step_4.decision_and_report import evaluate_deployment_decisions
from src.step_4.failure_and_review_rule import (
    evaluate_review_rule_out_of_fold,
    investigate_failure_cases,
    save_step4_failure_and_rule_plots,
)
from src.step_4.scoring_and_uncertainty import (
    build_unified_scoring_table,
    compute_paired_bootstrap_uncertainty,
    save_step4_scoring_and_uncertainty_plots,
)


def main() -> None:
    """Execute Step 4 scoring, uncertainty, failure investigation, and decision."""
    config = load_config(PROJECT_ROOT / "config.yaml")

    paths_cfg = config["paths"]
    scanners_cfg = config["scanners"]
    data_cfg = config["data"]
    step2_cfg = config["step_2"]
    step3_cfg = config["step_3"]
    step4_cfg = config["step_4"]

    data_dir = PROJECT_ROOT / paths_cfg["data_dir"]
    ref_path = PROJECT_ROOT / paths_cfg["reference_file"]
    step2_dir = PROJECT_ROOT / paths_cfg["step_2_dir"]
    step3_dir = PROJECT_ROOT / paths_cfg["step_3_dir"]
    out_dir = PROJECT_ROOT / paths_cfg["step_4_dir"]
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    step2_oof_path = step2_dir / "oof_predictions.csv"
    step3_oof_path = step3_dir / "oof_transfer_predictions.csv"
    standards_path = step3_dir / "standards_manifest.csv"
    sensitivity_path = step3_dir / "sensitivity_summary.csv"
    for req in [step2_oof_path, step3_oof_path, standards_path, sensitivity_path]:
        if not req.is_file():
            raise FileNotFoundError(
                f"Required upstream artifact missing: {req}. Run Steps 2 and 3 first."
            )

    step2_oof_df = pd.read_csv(step2_oof_path)
    step3_oof_df = pd.read_csv(step3_oof_path)
    standards_manifest = pd.read_csv(standards_path)
    sensitivity_summary = pd.read_csv(sensitivity_path)
    step2_bundle = load_step2_selected_models(step2_dir / "model")

    num_wavenumbers = int(data_cfg["num_wavenumbers"])
    sample_id_col = str(data_cfg["reference_sample_id_col"])
    target_cols = list(data_cfg["target_columns"])
    source_scanners = [int(s) for s in scanners_cfg["source"]]
    transfer_scanner_id = int(scanners_cfg["transfer"])
    selected_models = dict(step2_cfg["selected_models"])

    scanners = load_all_scanners(data_dir, num_wavenumbers=num_wavenumbers)
    ref_df = load_reference_values(
        ref_path, sample_id_col=sample_id_col, target_cols=target_cols
    )
    decoded_df, grids, channel_cols = decode_all_scanners(scanners)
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

    # 1. Score independent samples across all scanners and methods (equal weight per sample).
    unified_preds_df, scoring_summary_df = build_unified_scoring_table(
        step2_oof_df=step2_oof_df,
        step3_oof_df=step3_oof_df,
        selected_models=selected_models,
        source_scanners=source_scanners,
        transfer_scanner_id=transfer_scanner_id,
    )

    # 2. Quantify uncertainty via paired bootstrap on Scanner 41.
    bootstrap_df, bootstrap_dists = compute_paired_bootstrap_uncertainty(
        step3_oof_df=step3_oof_df,
        target_cols=target_cols,
        transfer_scanner_id=transfer_scanner_id,
        n_resamples=int(step4_cfg["bootstrap_resamples"]),
        ci_level=float(step4_cfg["bootstrap_ci_level"]),
        random_state=int(step4_cfg["random_state"]),
    )

    # 3. Investigate large failure and evaluate automated review rule (flagged cases kept in metrics).
    fail_cfg = step4_cfg["failure_case"]
    failure_res = investigate_failure_cases(
        labeled_df=labeled_df,
        unified_preds_df=unified_preds_df,
        channel_cols=channel_cols,
        primary_sample_id=int(fail_cfg["primary_sample_id"]),
        primary_target=str(fail_cfg["primary_target"]),
        secondary_sample_id=int(fail_cfg["secondary_sample_id"]),
        secondary_scanner_id=int(fail_cfg["secondary_scanner_id"]),
    )

    rule_cfg = step4_cfg["review_rule"]
    rule_res = evaluate_review_rule_out_of_fold(
        labeled_df=labeled_df,
        source_scan_df=source_scan_df,
        source_avg_df=source_avg_df,
        standards_manifest=standards_manifest,
        step2_bundle=step2_bundle,
        channel_cols=channel_cols,
        target_cols=target_cols,
        source_scanners=source_scanners,
        sst_ref_scanner_id=int(step3_cfg["sst_reference_scanner"]),
        transfer_scanner_id=transfer_scanner_id,
        sst_n_components=int(step3_cfg["sst_n_components"]),
        pca_n_components=int(rule_cfg["pca_n_components"]),
        quantile_threshold=float(rule_cfg["quantile_threshold"]),
        pred_min=float(rule_cfg["pred_min"]),
        pred_max=float(rule_cfg["pred_max"]),
    )

    # 4. Deployment decision per target + SFM criteria.
    crit_cfg = step4_cfg["deployment_criteria"]
    decision_res = evaluate_deployment_decisions(
        scoring_df=scoring_summary_df,
        bootstrap_df=bootstrap_df,
        sensitivity_summary_df=sensitivity_summary,
        target_cols=target_cols,
        transfer_scanner_id=transfer_scanner_id,
        max_rmsep=float(crit_cfg["max_rmsep"]),
        min_r2=float(crit_cfg["min_r2"]),
        max_abs_bias=float(crit_cfg["max_abs_bias"]),
        require_6_standards=bool(crit_cfg["require_6_standards"]),
    )

    saved_plots = save_step4_scoring_and_uncertainty_plots(
        output_dir=plots_dir,
        scoring_df=scoring_summary_df,
        bootstrap_df=bootstrap_df,
        bootstrap_dists=bootstrap_dists,
        target_cols=target_cols,
    )
    saved_plots.extend(
        save_step4_failure_and_rule_plots(
            output_dir=plots_dir,
            labeled_df=labeled_df,
            wavenumber_grids=grids,
            channel_cols=channel_cols,
            failure_result=failure_res,
            flagged_df=rule_res["flagged_samples"],
            fold_thresholds=rule_res["fold_thresholds"],
            source_scanners=source_scanners,
            transfer_scanner_id=transfer_scanner_id,
        )
    )

    scoring_summary_df.to_csv(out_dir / "independent_sample_scores.csv", index=False)
    bootstrap_df.to_csv(out_dir / "paired_bootstrap_uncertainty.csv", index=False)
    failure_res["primary_trace"].to_csv(
        out_dir / f"failure_trace_sample_{fail_cfg['primary_sample_id']}.csv", index=False
    )
    failure_res["secondary_trace"].to_csv(
        out_dir / f"failure_trace_sample_{fail_cfg['secondary_sample_id']}.csv", index=False
    )
    rule_res["flagged_samples"].to_csv(out_dir / "review_rule_flagged_samples.csv", index=False)
    rule_res["firing_summary"].to_csv(out_dir / "review_rule_firing_summary.csv", index=False)
    rule_res["fold_thresholds"].to_csv(out_dir / "review_rule_fold_thresholds.csv", index=False)
    decision_res["decisions_df"].to_csv(out_dir / "deployment_decision.csv", index=False)

    summary_payload = {
        "failure_investigation": failure_res["summary"],
        "deployment_criteria": decision_res["criteria"],
        "deployment_decisions": decision_res["decisions_df"].to_dict(orient="records"),
        "sfm_justification_criteria": decision_res["sfm_justification_criteria"],
        "saved_plots": [str(p.relative_to(PROJECT_ROOT)) for p in saved_plots],
    }
    with (out_dir / "step4_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    print("=== STEP 4: ERROR EXPLANATION, UNCERTAINTY & DECISION ===")
    print("\n--- Independent Sample Scores (Equal Weight per Held-Out Sample) ---")
    print(scoring_summary_df.to_string(index=False))
    print("\n--- Scanner 41 Paired Bootstrap Uncertainty (Corrected - Uncorrected MAE) ---")
    print(bootstrap_df.to_string(index=False))
    print("\n--- Failure Investigation Summary ---")
    print(json.dumps(failure_res["summary"], indent=2))
    print("\n--- Review Rule Firing Summary (Flagged Cases Included in All Metrics) ---")
    print(rule_res["firing_summary"].to_string(index=False))
    print("\n--- Pre-Deployment Decision per Target ---")
    print(
        decision_res["decisions_df"][
            [
                "target",
                "source_model",
                "decision",
                "unchanged_rmsep",
                "sst_rmsep",
                "sst_mae",
                "sst_bias",
                "sst_r2",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved Step 4 outputs to: {out_dir}")


if __name__ == "__main__":
    main()
