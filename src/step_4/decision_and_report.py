"""Deployment criteria evaluation and recommendation logic for Step 4."""

from __future__ import annotations

from typing import Any

import pandas as pd


def evaluate_deployment_decisions(
    scoring_df: pd.DataFrame,
    bootstrap_df: pd.DataFrame,
    sensitivity_summary_df: pd.DataFrame,
    target_cols: list[str],
    transfer_scanner_id: int = 41,
    max_rmsep: float = 6.5,
    min_r2: float = 0.80,
    max_abs_bias: float = 2.0,
    require_6_standards: bool = True,
) -> dict[str, Any]:
    """Evaluate pre-specified deployment criteria for each target before blind prediction."""
    target_decisions: list[dict[str, Any]] = []

    for target in target_cols:
        t_score = scoring_df.loc[
            (scoring_df["target"] == target)
            & (scoring_df["scanner_id"] == int(transfer_scanner_id))
        ]
        unch = t_score.loc[t_score["method"] == "unchanged"].iloc[0]
        sst = t_score.loc[t_score["method"] == "sst"].iloc[0]
        boot = bootstrap_df.loc[bootstrap_df["target"] == target].iloc[0]

        t_sens = sensitivity_summary_df.loc[sensitivity_summary_df["target"] == target]
        worst_5std = t_sens.loc[t_sens["scenario"] == "scanner_41_sst_5std_worst_drop"].iloc[0]

        sst_meets_accuracy = bool(
            float(sst["rmsep"]) <= max_rmsep
            and float(sst["r2"]) >= min_r2
            and abs(float(sst["mean_signed_error"])) <= max_abs_bias
        )
        unch_meets_accuracy = bool(
            float(unch["rmsep"]) <= max_rmsep
            and float(unch["r2"]) >= min_r2
            and abs(float(unch["mean_signed_error"])) <= max_abs_bias
        )
        sst_improves_all = bool(
            float(sst["rmsep"]) < float(unch["rmsep"])
            and float(sst["mae"]) < float(unch["mae"])
            and abs(float(sst["mean_signed_error"])) < abs(float(unch["mean_signed_error"]))
        )

        if sst_meets_accuracy and sst_improves_all:
            decision = "deploy_with_sst_6_standards"
            rationale = (
                f"SST meets deployment criteria (RMSEP={sst['rmsep']:.2f} <= {max_rmsep}, "
                f"R2={sst['r2']:.3f} >= {min_r2}, |Bias|={abs(sst['mean_signed_error']):.2f} <= {max_abs_bias}) "
                f"and improves RMSEP, MAE, and bias over unchanged on Scanner {transfer_scanner_id}."
            )
        elif unch_meets_accuracy and not sst_improves_all:
            decision = "deploy_unchanged"
            rationale = (
                f"Unchanged model meets criteria and SST does not consistently improve all metrics."
            )
        else:
            decision = "collect_more_samples"
            rationale = (
                f"Neither unchanged nor SST satisfies accuracy/bias criteria on Scanner {transfer_scanner_id}."
            )

        if require_6_standards and not bool(worst_5std["beats_unchanged_rmsep"]):
            caveat = (
                f"Requires all 6 paired standards; worst 5-standard drop increases RMSEP to "
                f"{worst_5std['rmsep']:.2f} (above unchanged {unch['rmsep']:.2f})."
            )
        else:
            caveat = "Transfer remains stable even under worst single-standard drop."

        target_decisions.append(
            {
                "target": target,
                "source_model": str(sst["source_model"]),
                "decision": decision,
                "unchanged_rmsep": float(unch["rmsep"]),
                "unchanged_mae": float(unch["mae"]),
                "unchanged_bias": float(unch["mean_signed_error"]),
                "unchanged_r2": float(unch["r2"]),
                "sst_rmsep": float(sst["rmsep"]),
                "sst_mae": float(sst["mae"]),
                "sst_bias": float(sst["mean_signed_error"]),
                "sst_r2": float(sst["r2"]),
                "bootstrap_delta_mae": float(boot["observed_delta_mae"]),
                "bootstrap_ci_low": float(boot["delta_mae_ci_low"]),
                "bootstrap_ci_high": float(boot["delta_mae_ci_high"]),
                "prob_sst_improves_mae": float(boot["prob_sst_improves_mae"]),
                "sst_meets_accuracy": sst_meets_accuracy,
                "sst_improves_all_metrics": sst_improves_all,
                "worst_5std_rmsep": float(worst_5std["rmsep"]),
                "rationale": rationale,
                "standard_requirement_caveat": caveat,
            }
        )

    sfm_justification_criteria = [
        "1. Cross-scanner / multi-batch shift exceeds what 6 paired standards and linear SST can correct (e.g., high Q-residuals or residual bias persisting across held-out instruments).",
        "2. Severe label scarcity on new products or batches where pretrained spectral embeddings (fixed encoder + simple head) outperform PLS trained from scratch on identical grouped splits.",
        "3. Persistent nonlinear curvature or long-range band interactions across wavelengths (e.g., residual curvature at high/low concentrations that PLS cannot linearize even in absorbance space).",
        "4. Prerequisite validation evidence: an SFM must beat PLS on the exact same held-out samples, wavelength range/units, and grouped split design (not solely on spectral reconstruction).",
    ]

    return {
        "decisions_df": pd.DataFrame(target_decisions),
        "criteria": {
            "max_rmsep": float(max_rmsep),
            "min_r2": float(min_r2),
            "max_abs_bias": float(max_abs_bias),
            "require_6_standards": bool(require_6_standards),
        },
        "sfm_justification_criteria": sfm_justification_criteria,
    }
