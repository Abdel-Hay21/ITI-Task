"""Offline interactive HTML report generator following the Step 1 -> Step 5 pipeline flow."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.offline as pyo
from plotly.subplots import make_subplots


def _encode_png_base64(image_path: Path) -> str:
    """Read a PNG file and return a base64 data URI for offline HTML embedding."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Expected plot image not found: {image_path}")
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _fig_to_div(fig: go.Figure, div_id: str) -> str:
    """Serialize a Plotly figure to a div sharing one embedded Plotly.js bundle."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#161b22",
        plot_bgcolor="#0d1117",
        font=dict(
            family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
            color="#e6edf3",
        ),
        margin=dict(l=55, r=24, t=54, b=52),
    )
    return pyo.plot(
        fig,
        include_plotlyjs=False,
        output_type="div",
        config={"responsive": True, "displaylogo": False},
    ).replace("<div>", f'<div id="{html.escape(div_id)}">', 1)


def _build_hover_prediction_figure(eval_preds: pd.DataFrame) -> go.Figure:
    """Interactive Predicted vs Reference scatter plot with Sample IDs on hover."""
    targets = ["TLC/SUM", "Starch/SUM"]
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[f"{t}: OOF Predicted vs Reference" for t in targets],
        horizontal_spacing=0.09,
    )

    series_specs = [
        ("Source Scanners (Unchanged)", "source", "unchanged", "#58a6ff", "circle"),
        ("Scanner 41 (Unchanged)", "transfer", "unchanged", "#f85149", "x"),
        ("Scanner 41 (SST)", "transfer", "sst", "#3fb950", "triangle-up"),
    ]

    for col_idx, target in enumerate(targets, start=1):
        t_df = eval_preds.loc[eval_preds["target"] == target]
        ymin = float(min(t_df["y_true"].min(), t_df["y_pred"].min()))
        ymax = float(max(t_df["y_true"].max(), t_df["y_pred"].max()))
        pad = 0.05 * (ymax - ymin)
        lims = [ymin - pad, ymax + pad]

        fig.add_trace(
            go.Scatter(
                x=lims,
                y=lims,
                mode="lines",
                line=dict(color="#8b949e", dash="dash", width=1.3),
                name="1:1 Ideal",
                showlegend=(col_idx == 1),
                hoverinfo="skip",
            ),
            row=1,
            col=col_idx,
        )

        for label, role, method, color, symbol in series_specs:
            sub = t_df.loc[
                (t_df["scanner_role"] == role) & (t_df["method"] == method)
            ].copy()
            custom = np.stack(
                [
                    sub["sample_id"].to_numpy(dtype=int),
                    sub["scanner_id"].to_numpy(dtype=int),
                    sub["method"].astype(str).to_numpy(),
                    sub["error"].to_numpy(dtype=float),
                ],
                axis=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=sub["y_true"],
                    y=sub["y_pred"],
                    mode="markers",
                    name=label,
                    legendgroup=label,
                    showlegend=(col_idx == 1),
                    marker=dict(color=color, symbol=symbol, size=8, opacity=0.84),
                    customdata=custom,
                    hovertemplate=(
                        "<b>Sample ID: %{customdata[0]}</b><br>"
                        "Scanner: %{customdata[1]} (%{customdata[2]})<br>"
                        "Reference: %{x:.2f}% | Predicted: %{y:.2f}%<br>"
                        "Error (pred - ref): %{customdata[3]:+.2f} pp"
                        "<extra></extra>"
                    ),
                ),
                row=1,
                col=col_idx,
            )

        fig.update_xaxes(title_text="Reference (%)", range=lims, row=1, col=col_idx)
        fig.update_yaxes(title_text="Predicted (%)", range=lims, row=1, col=col_idx)

    fig.update_layout(height=450, legend=dict(orientation="h", y=-0.20, x=0.5, xanchor="center"))
    return fig


def _build_paired_transfer_figure(step3_preds: pd.DataFrame) -> go.Figure:
    """Interactive paired transfer comparison: Scanner 3 vs Scanner 41 unchanged vs SST."""
    targets = ["TLC/SUM", "Starch/SUM"]
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[f"{t}: Paired Transfer (S3 vs S41)" for t in targets],
        horizontal_spacing=0.09,
    )

    series = [
        (3, "unchanged", "Scanner 3 (Unchanged)", "#58a6ff", "circle"),
        (41, "unchanged", "Scanner 41 (Unchanged)", "#f85149", "x"),
        (41, "sst", "Scanner 41 (SST)", "#3fb950", "triangle-up"),
    ]

    for col_idx, target in enumerate(targets, start=1):
        t_df = step3_preds.loc[step3_preds["target"] == target]
        ymin = float(min(t_df["y_true"].min(), t_df["y_pred"].min()))
        ymax = float(max(t_df["y_true"].max(), t_df["y_pred"].max()))
        pad = 0.05 * (ymax - ymin)
        lims = [ymin - pad, ymax + pad]

        fig.add_trace(
            go.Scatter(
                x=lims,
                y=lims,
                mode="lines",
                line=dict(color="#8b949e", dash="dash", width=1.3),
                name="1:1",
                showlegend=(col_idx == 1),
                hoverinfo="skip",
            ),
            row=1,
            col=col_idx,
        )

        for sid, method, label, color, symbol in series:
            sub = t_df.loc[(t_df["scanner_id"] == sid) & (t_df["method"] == method)]
            rmsep = float(np.sqrt(np.mean(sub["error"].to_numpy(dtype=float) ** 2)))
            custom = np.stack(
                [
                    sub["sample_id"].to_numpy(dtype=int),
                    sub["error"].to_numpy(dtype=float),
                    sub["pred_vs_ref_scanner"].to_numpy(dtype=float),
                ],
                axis=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=sub["y_true"],
                    y=sub["y_pred"],
                    mode="markers",
                    name=f"{label} (RMSEP={rmsep:.2f})",
                    marker=dict(color=color, symbol=symbol, size=9, opacity=0.88),
                    customdata=custom,
                    hovertemplate=(
                        f"<b>{label}</b><br>"
                        "Sample ID: %{customdata[0]}<br>"
                        "Ref: %{x:.2f}% | Pred: %{y:.2f}%<br>"
                        "Error vs Ref: %{customdata[1]:+.2f} pp<br>"
                        "Diff vs Scanner 3: %{customdata[2]:+.2f} pp"
                        "<extra></extra>"
                    ),
                ),
                row=1,
                col=col_idx,
            )

        fig.update_xaxes(title_text="Reference (%)", range=lims, row=1, col=col_idx)
        fig.update_yaxes(title_text="Predicted (%)", range=lims, row=1, col=col_idx)

    fig.update_layout(height=450, legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"))
    return fig


def _build_residuals_by_scanner_figure(eval_preds: pd.DataFrame) -> go.Figure:
    """Interactive residuals (pred - ref) by scanner and method with Sample IDs on hover."""
    targets = ["TLC/SUM", "Starch/SUM"]
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[f"{t}: Residuals by Scanner (pred - ref)" for t in targets],
        horizontal_spacing=0.08,
    )

    order = [
        (3, "unchanged", "S3"),
        (4, "unchanged", "S4"),
        (11, "unchanged", "S11"),
        (22, "unchanged", "S22"),
        (52, "unchanged", "S52"),
        (41, "unchanged", "S41 (Raw)"),
        (41, "sst", "S41 (SST)"),
    ]

    for col_idx, target in enumerate(targets, start=1):
        t_df = eval_preds.loc[eval_preds["target"] == target]
        fig.add_hline(y=0.0, line_dash="dash", line_color="#8b949e", row=1, col=col_idx)

        for sid, method, label in order:
            sub = t_df.loc[(t_df["scanner_id"] == sid) & (t_df["method"] == method)]
            color = "#3fb950" if method == "sst" else ("#f85149" if sid == 41 else "#58a6ff")
            custom = np.stack(
                [
                    sub["sample_id"].to_numpy(dtype=int),
                    sub["y_true"].to_numpy(dtype=float),
                    sub["y_pred"].to_numpy(dtype=float),
                ],
                axis=1,
            )
            fig.add_trace(
                go.Box(
                    y=sub["error"],
                    name=label,
                    boxpoints="all",
                    jitter=0.35,
                    pointpos=0,
                    marker=dict(color=color, size=6, opacity=0.8),
                    line=dict(color=color),
                    showlegend=False,
                    customdata=custom,
                    hovertemplate=(
                        f"<b>{label}</b> | Sample ID: %{{customdata[0]}}<br>"
                        "Residual: %{y:+.2f} pp<br>"
                        "Ref: %{customdata[1]:.2f}% | Pred: %{customdata[2]:.2f}%"
                        "<extra></extra>"
                    ),
                ),
                row=1,
                col=col_idx,
            )

        fig.update_yaxes(title_text="Residual (pred - ref, pp)", row=1, col=col_idx)

    fig.update_layout(height=430)
    return fig


def _build_blind_predictions_figure(blind_details: pd.DataFrame) -> go.Figure:
    """Interactive blind predictions across all 7 scanners showing review flags on hover."""
    targets = ["TLC/SUM", "Starch/SUM"]
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[f"Blind Samples: Predicted {t} Across 7 Scanners" for t in targets],
        horizontal_spacing=0.09,
    )

    scanners = sorted(int(s) for s in blind_details["scanner_id"].unique())
    palette = ["#58a6ff", "#d29922", "#3fb950", "#f85149", "#a371f7", "#39d353", "#bc8cff"]
    color_map = {sid: palette[i % len(palette)] for i, sid in enumerate(scanners)}

    for col_idx, target in enumerate(targets, start=1):
        for sid in scanners:
            sub = blind_details.loc[blind_details["scanner_id"] == sid].sort_values("sample_id")
            symbol = "triangle-up" if sid in {41, 74} else "circle"
            label = f"S{sid} (SST)" if sid in {41, 74} else f"S{sid}"
            line_colors = ["#ffffff" if r == 1 else color_map[sid] for r in sub["review"]]
            line_widths = [2.2 if r == 1 else 0.5 for r in sub["review"]]
            custom = np.stack(
                [
                    sub["sample_id"].to_numpy(dtype=int),
                    sub["review"].to_numpy(dtype=int),
                    sub["review_reasons"].astype(str).to_numpy(),
                ],
                axis=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=[f"Sample {int(s)}" for s in sub["sample_id"]],
                    y=sub[target],
                    mode="markers",
                    name=label,
                    legendgroup=label,
                    showlegend=(col_idx == 1),
                    marker=dict(
                        color=color_map[sid],
                        symbol=symbol,
                        size=10,
                        line=dict(color=line_colors, width=line_widths),
                    ),
                    customdata=custom,
                    hovertemplate=(
                        f"<b>{label}</b> | Sample %{{customdata[0]}}<br>"
                        f"{target}: %{{y:.2f}}%<br>"
                        "review=%{customdata[1]} (%{customdata[2]})"
                        "<extra></extra>"
                    ),
                ),
                row=1,
                col=col_idx,
            )
        fig.update_yaxes(title_text=f"Predicted {target} (%)", row=1, col=col_idx)

    fig.update_layout(height=440, legend=dict(orientation="h", y=-0.20, x=0.5, xanchor="center"))
    return fig


def _render_html_table(
    df: pd.DataFrame,
    columns: list[tuple[str, str]],
    float_cols: dict[str, str] | None = None,
) -> str:
    """Render an HTML table with escaped values and compact status badges."""
    fmt = float_cols or {}
    head_cells = "".join(f"<th>{html.escape(title)}</th>" for _, title in columns)
    body_rows: list[str] = []

    for _, row in df.iterrows():
        cells: list[str] = []
        for col_key, _ in columns:
            val = row[col_key]
            if col_key in fmt and pd.notna(val):
                text = format(float(val), fmt[col_key])
            elif col_key == "review":
                badge_cls = "bad" if int(val) == 1 else "good"
                text = f'<span class="badge {badge_cls}">{int(val)}</span>'
                cells.append(f"<td>{text}</td>")
                continue
            elif col_key == "method":
                badge_cls = "good" if str(val) == "sst" else "info"
                text = f'<span class="badge {badge_cls}">{html.escape(str(val))}</span>'
                cells.append(f"<td>{text}</td>")
                continue
            elif col_key == "model":
                badge_cls = (
                    "good"
                    if str(val) in {"pls_raw", "pls_absorbance"}
                    else "info"
                )
                text = f'<span class="badge {badge_cls}">{html.escape(str(val))}</span>'
                cells.append(f"<td>{text}</td>")
                continue
            else:
                text = html.escape(str(val))
            cells.append(f"<td>{text}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    return (
        '<div class="tbl-wrap"><table>'
        f"<thead><tr>{head_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def _render_tabs(group_id: str, tabs: list[tuple[str, str, str]]) -> str:
    """Build a reusable tab switcher component matching the dark report style."""
    buttons = []
    panels = []
    for idx, (title, subtitle, content_html) in enumerate(tabs):
        active_cls = " active" if idx == 0 else ""
        disp = "" if idx == 0 else ' style="display:none;"'
        buttons.append(
            f'<button class="tab-btn{active_cls}" data-group="{html.escape(group_id)}" '
            f'data-idx="{idx}">{html.escape(title)}'
            f'<span>{html.escape(subtitle)}</span></button>'
        )
        panels.append(
            f'<div class="tab-panel" data-group="{html.escape(group_id)}" '
            f'data-idx="{idx}"{disp}>{content_html}</div>'
        )
    return (
        f'<div class="tab-bar" style="grid-template-columns:repeat({len(tabs)}, minmax(0, 1fr));">'
        f"{''.join(buttons)}</div>"
        f'<div class="tab-body">{"".join(panels)}</div>'
    )


def generate_offline_report(
    results_dir: Path,
    report_path: Path,
) -> Path:
    """Build a chronological Step 1 -> Step 5 offline interactive HTML report."""
    # Step 1 inputs
    step1_summary = json.loads((results_dir / "step_1" / "audit_summary.json").read_text("utf-8"))
    step1_join = pd.read_csv(results_dir / "step_1" / "scanner_join_summary.csv")
    step1_grid = pd.read_csv(results_dir / "step_1" / "wavenumber_grid_audit.csv")
    step1_refl = pd.read_csv(results_dir / "step_1" / "reflectance_audit.csv")

    # Pick a sample directory that exists in results/step_1/plots (prefer sample_20)
    step1_sample_dirs = sorted((results_dir / "step_1" / "plots").glob("sample_*"))
    if not step1_sample_dirs:
        raise FileNotFoundError("No sample plot folders found in results/step_1/plots")
    s1_sample_name = (
        "sample_20"
        if (results_dir / "step_1" / "plots" / "sample_20").is_dir()
        else step1_sample_dirs[0].name
    )

    # Step 2 inputs
    step2_comp = pd.read_csv(results_dir / "step_2" / "model_comparison.csv")
    step2_oof = pd.read_csv(results_dir / "step_2" / "oof_predictions.csv")
    split_manifest = pd.read_csv(results_dir / "step_2" / "split_manifest.csv")
    leakage_summary = pd.read_csv(results_dir / "step_2" / "leakage_summary.csv")

    # Step 3 inputs
    step3_preds = pd.read_csv(results_dir / "step_3" / "oof_transfer_predictions.csv")
    step3_summary = pd.read_csv(results_dir / "step_3" / "transfer_summary.csv")
    standards_manifest = pd.read_csv(results_dir / "step_3" / "standards_manifest.csv")
    sensitivity_summary = pd.read_csv(results_dir / "step_3" / "sensitivity_summary.csv")

    # Step 4 inputs
    step4_summary = json.loads((results_dir / "step_4" / "step4_summary.json").read_text("utf-8"))
    step4_scores = pd.read_csv(results_dir / "step_4" / "independent_sample_scores.csv")
    step4_boot = pd.read_csv(results_dir / "step_4" / "paired_bootstrap_uncertainty.csv")
    step4_firing = pd.read_csv(results_dir / "step_4" / "review_rule_firing_summary.csv")

    # Step 5 inputs
    step5_summary = json.loads((results_dir / "step_5" / "step5_summary.json").read_text("utf-8"))
    blind_preds = pd.read_csv(results_dir / "step_5" / "predictions.csv")
    blind_details = pd.read_csv(results_dir / "step_5" / "blind_predictions_detailed.csv")

    # Combine Step 2 selected OOF predictions + Step 3 S41 predictions for Step 4 interactive plots
    selected_models = step5_summary["frozen_manifest"]["targets"]
    s2_selected_parts = []
    for target, t_info in selected_models.items():
        part = step2_oof.loc[
            (step2_oof["target"] == target) & (step2_oof["model"] == t_info["model_name"])
        ].copy()
        part["scanner_role"] = "source"
        part["method"] = "unchanged"
        s2_selected_parts.append(
            part[["target", "sample_id", "scanner_id", "scanner_role", "method", "y_true", "y_pred", "error"]]
        )
    s3_s41 = step3_preds.loc[step3_preds["scanner_id"] == 41].copy()
    s3_s41["scanner_role"] = "transfer"
    combined_eval_preds = pd.concat(
        [*s2_selected_parts, s3_s41[["target", "sample_id", "scanner_id", "scanner_role", "method", "y_true", "y_pred", "error"]]],
        axis=0,
        ignore_index=True,
    )

    # Interactive Plotly divs
    hover_pred_div = _fig_to_div(_build_hover_prediction_figure(combined_eval_preds), "plot-hover-preds")
    transfer_div = _fig_to_div(_build_paired_transfer_figure(step3_preds), "plot-transfer")
    residuals_div = _fig_to_div(_build_residuals_by_scanner_figure(combined_eval_preds), "plot-residuals")
    blind_div = _fig_to_div(_build_blind_predictions_figure(blind_details), "plot-blind")

    # Embedded Step 1 images
    img_s1_raw = _encode_png_base64(results_dir / "step_1" / "plots" / s1_sample_name / "mean_spectrum_per_source_scanner.png")
    img_s1_abs = _encode_png_base64(results_dir / "step_1" / "plots_absorbance" / s1_sample_name / "mean_spectrum_per_source_scanner.png")
    img_s1_d1 = _encode_png_base64(results_dir / "step_1" / "plots_first_div" / s1_sample_name / "mean_spectrum_per_source_scanner.png")
    img_s1_snv = _encode_png_base64(results_dir / "step_1" / "plots_snv" / s1_sample_name / "mean_spectrum_per_source_scanner.png")
    img_s1_rep = _encode_png_base64(results_dir / "step_1" / "plots" / s1_sample_name / "scanner_22_repeats.png")

    # Embedded Step 2 images
    img_s2_comp = _encode_png_base64(results_dir / "step_2" / "plots" / "model_comparison_metrics.png")
    img_s2_all = _encode_png_base64(results_dir / "step_2" / "plots" / "oof_predicted_vs_reference.png")
    img_s2_leak = _encode_png_base64(results_dir / "step_2" / "plots" / "leakage_diagnostic.png")
    s2_scanner_imgs = {
        sid: _encode_png_base64(results_dir / "step_2" / "plots" / f"oof_predicted_vs_reference_scanner_{sid}.png")
        for sid in [3, 4, 11, 22, 52]
    }

    # Embedded Step 3 images
    img_s3_bar = _encode_png_base64(results_dir / "step_3" / "plots" / "transfer_error_comparison.png")
    img_s3_sens = _encode_png_base64(results_dir / "step_3" / "plots" / "standard_sensitivity_leave_one_out.png")

    # Embedded Step 4 images
    img_s4_scores = _encode_png_base64(results_dir / "step_4" / "plots" / "scanner_metrics_comparison.png")
    img_s4_boot = _encode_png_base64(results_dir / "step_4" / "plots" / "bootstrap_delta_mae_distribution.png")
    img_s4_fail = _encode_png_base64(results_dir / "step_4" / "plots" / "failure_investigation.png")
    img_s4_rule = _encode_png_base64(results_dir / "step_4" / "plots" / "review_rule_diagnostics.png")

    # Embedded Step 5 images
    img_s5_all = _encode_png_base64(results_dir / "step_5" / "plots" / "blind_predictions_all_scanners.png")
    img_s5_key = _encode_png_base64(results_dir / "step_5" / "plots" / "blind_predictions_key_scanners_3_41_74.png")
    img_s5_rev = _encode_png_base64(results_dir / "step_5" / "plots" / "blind_review_diagnostics.png")

    # Tables
    t_s1_join = _render_html_table(
        step1_join,
        [
            ("scanner_id", "Scanner"),
            ("total_scans", "Total"),
            ("labeled_scans", "Labeled"),
            ("blind_scans", "Blind"),
            ("unique_samples", "Samples"),
            ("missing_expected_readings", "Missing"),
            ("duplicate_readings", "Duplicates"),
        ],
    )
    t_s1_grid = _render_html_table(
        step1_grid,
        [
            ("scanner_id", "Scanner"),
            ("n_wavenumbers", "Channels"),
            ("wn_min", "Min (cm-1)"),
            ("wn_max", "Max (cm-1)"),
            ("max_abs_diff_vs_ref", "Max Diff vs S3"),
        ],
        float_cols={"wn_min": ".3f", "wn_max": ".3f", "max_abs_diff_vs_ref": ".4f"},
    )
    t_s1_refl = _render_html_table(
        step1_refl,
        [
            ("scanner_id", "Scanner"),
            ("min_reflectance", "Min %"),
            ("max_reflectance", "Max %"),
            ("mean_reflectance", "Mean %"),
            ("nan_count", "NaN"),
            ("scans_above_high", "Scans > 100%"),
        ],
        float_cols={"min_reflectance": ".2f", "max_reflectance": ".2f", "mean_reflectance": ".2f"},
    )

    t_s2_splits = _render_html_table(
        split_manifest,
        [
            ("fold", "Fold"),
            ("n_train_samples", "Train Samples"),
            ("n_val_samples", "Val Samples"),
            ("overlap_sample_count", "Overlap IDs"),
            ("val_sample_ids", "Held-Out Sample IDs"),
        ],
    )
    t_s2_comp = _render_html_table(
        step2_comp,
        [
            ("target", "Target"),
            ("model", "Candidate"),
            ("rmsep", "RMSEP"),
            ("mae", "MAE"),
            ("mean_signed_error", "Bias (pred-ref)"),
            ("r2", "R2"),
            ("fold_rmsep_std", "Fold Std"),
        ],
        float_cols={"rmsep": ".2f", "mae": ".2f", "mean_signed_error": "+.2f", "r2": ".3f", "fold_rmsep_std": ".2f"},
    )
    t_s2_leak = _render_html_table(
        leakage_summary,
        [
            ("target", "Target"),
            ("split_strategy", "Split Strategy"),
            ("mean_shared_sample_ids", "Shared Sample IDs"),
            ("rmsep", "Scan RMSEP"),
            ("mae", "Scan MAE"),
            ("r2", "R2"),
        ],
        float_cols={"mean_shared_sample_ids": ".2f", "rmsep": ".2f", "mae": ".2f", "r2": ".3f"},
    )

    t_s3_std = _render_html_table(
        standards_manifest,
        [
            ("fold", "Fold"),
            ("sst_effective_components", "SST Comp"),
            ("standard_sample_ids", "6 Kennard-Stone Standards"),
            ("val_sample_ids", "Held-Out Sample IDs"),
        ],
    )
    t_s3_sum = _render_html_table(
        step3_summary,
        [
            ("target", "Target"),
            ("scanner_id", "Scanner"),
            ("method", "Method"),
            ("rmsep", "RMSEP"),
            ("mae", "MAE"),
            ("mean_signed_error", "Bias"),
            ("r2", "R2"),
            ("rmsd_vs_scanner_3", "RMSD vs S3"),
        ],
        float_cols={"rmsep": ".2f", "mae": ".2f", "mean_signed_error": "+.2f", "r2": ".3f", "rmsd_vs_scanner_3": ".2f"},
    )
    t_s3_sens = _render_html_table(
        sensitivity_summary,
        [
            ("target", "Target"),
            ("scenario", "Scenario"),
            ("rmsep", "RMSEP"),
            ("mae", "MAE"),
            ("mean_signed_error", "Bias"),
            ("beats_unchanged_rmsep", "Beats Unchanged RMSEP"),
        ],
        float_cols={"rmsep": ".2f", "mae": ".2f", "mean_signed_error": "+.2f"},
    )

    t_s4_scores = _render_html_table(
        step4_scores,
        [
            ("target", "Target"),
            ("scanner_id", "Scanner"),
            ("scanner_role", "Role"),
            ("method", "Method"),
            ("n_samples", "N"),
            ("rmsep", "RMSEP"),
            ("mae", "MAE"),
            ("mean_signed_error", "Bias (pred-ref)"),
            ("r2", "R2"),
        ],
        float_cols={"rmsep": ".2f", "mae": ".2f", "mean_signed_error": "+.2f", "r2": ".3f"},
    )
    t_s4_boot = _render_html_table(
        step4_boot,
        [
            ("target", "Target"),
            ("mae_unchanged", "MAE Unchanged"),
            ("mae_sst", "MAE SST"),
            ("observed_delta_mae", "Delta MAE"),
            ("delta_mae_ci_low", "95% CI Low"),
            ("delta_mae_ci_high", "95% CI High"),
            ("prob_sst_improves_mae", "P(SST Improves)"),
        ],
        float_cols={
            "mae_unchanged": ".2f",
            "mae_sst": ".2f",
            "observed_delta_mae": "+.2f",
            "delta_mae_ci_low": "+.2f",
            "delta_mae_ci_high": "+.2f",
            "prob_sst_improves_mae": ".1%",
        },
    )
    t_s4_firing = _render_html_table(
        step4_firing,
        [
            ("scanner_id", "Scanner"),
            ("method", "Method"),
            ("n_samples", "Samples"),
            ("n_flagged", "Flagged"),
            ("firing_rate_pct", "Rate (%)"),
            ("n_flag_repeat", "Repeat"),
            ("n_flag_t2", "T2"),
            ("n_flag_q_residual", "Q-Res"),
            ("n_flag_oob_pred", "OOB"),
        ],
        float_cols={"firing_rate_pct": ".1f"},
    )
    t_s5_blind = _render_html_table(
        blind_preds,
        [
            ("scanner_id", "scanner_id"),
            ("sample_id", "sample_id"),
            ("TLC/SUM", "TLC/SUM"),
            ("Starch/SUM", "Starch/SUM"),
            ("review", "review"),
        ],
        float_cols={"TLC/SUM": ".2f", "Starch/SUM": ".2f"},
    )

    # Tabs per step
    s1_tabs_html = _render_tabs(
        "s1-plots",
        [
            ("Raw Reflectance", f"{s1_sample_name} across scanners", f'<img class="fit-img" src="{img_s1_raw}" alt="Raw">'),
            ("Absorbance log10(100/R)", "Linearizes Starch response", f'<img class="fit-img" src="{img_s1_abs}" alt="Absorbance">'),
            ("SavGol 1st Deriv", "Removes constant offset", f'<img class="fit-img" src="{img_s1_d1}" alt="First Deriv">'),
            ("SNV", "Scatter normalization", f'<img class="fit-img" src="{img_s1_snv}" alt="SNV">'),
            ("Repeat Check (S22)", "3 repeats dispersion", f'<img class="fit-img" src="{img_s1_rep}" alt="Repeats">'),
        ],
    )
    s1_audit_tabs = _render_tabs(
        "s1-tables",
        [
            ("Join Completeness", "90 scans / scanner", t_s1_join),
            ("Wavenumber Grids", "257 channels", t_s1_grid),
            ("Reflectance Range", "Zero NaNs / negatives", t_s1_refl),
        ],
    )

    s2_tabs_html = _render_tabs(
        "s2-plots",
        [
            ("Metric Comparison", "6 candidates on 6-fold CV", f'<img class="fit-img" src="{img_s2_comp}" alt="Model Comparison">'),
            ("All Source Scanners", "OOF scatter grid", f'<img class="fit-img" src="{img_s2_all}" alt="All Scanners OOF">'),
            ("Scanner 3", "OOF scatter", f'<img class="fit-img" src="{s2_scanner_imgs[3]}" alt="Scanner 3">'),
            ("Scanner 4", "OOF scatter", f'<img class="fit-img" src="{s2_scanner_imgs[4]}" alt="Scanner 4">'),
            ("Scanner 11", "OOF scatter", f'<img class="fit-img" src="{s2_scanner_imgs[11]}" alt="Scanner 11">'),
            ("Scanner 22", "OOF scatter", f'<img class="fit-img" src="{s2_scanner_imgs[22]}" alt="Scanner 22">'),
            ("Scanner 52", "OOF scatter", f'<img class="fit-img" src="{s2_scanner_imgs[52]}" alt="Scanner 52">'),
        ],
    )

    s3_tabs_html = _render_tabs(
        "s3-plots",
        [
            ("Interactive Paired Transfer", "Hover for Sample ID", transfer_div),
            ("Error Bar Summary", "S3 vs S41 Raw vs S41 SST", f'<img class="fit-img" src="{img_s3_bar}" alt="Transfer Error">'),
            ("Leave-One-Standard-Out", "5 vs 6 standards impact", f'<img class="fit-img" src="{img_s3_sens}" alt="Sensitivity">'),
        ],
    )

    s4_diag_tabs = _render_tabs(
        "s4-plots",
        [
            ("Hover Predictions", "Sample ID on hover", hover_pred_div),
            ("Residuals by Scanner", "pred - ref distribution", residuals_div),
            ("Bootstrap 95% CI", "5,000 resamples on S41", f'<img class="fit-img" src="{img_s4_boot}" alt="Bootstrap CI">'),
            ("Failure Investigation", "Sample 11 vs Sample 25", f'<img class="fit-img" src="{img_s4_fail}" alt="Failure Trace">'),
            ("Review Rule (T2 vs Q)", "98% OOF limits", f'<img class="fit-img" src="{img_s4_rule}" alt="Review Rule">'),
        ],
    )

    s5_tabs_html = _render_tabs(
        "s5-plots",
        [
            ("Interactive Blind Map", "Hover for review reason", blind_div),
            ("Key Scanners (3 vs 41 vs 74)", "Cross-scanner agreement", f'<img class="fit-img" src="{img_s5_key}" alt="S3 S41 S74">'),
            ("All 7 Scanners", "Review flags outlined", f'<img class="fit-img" src="{img_s5_all}" alt="All 7 Scanners">'),
            ("Review Diagnostics", "Dispersion, T2/Q & counts", f'<img class="fit-img" src="{img_s5_rev}" alt="Blind Review">'),
        ],
    )

    dec_tlc = next(d for d in step4_summary["deployment_decisions"] if d["target"] == "TLC/SUM")
    dec_st = next(d for d in step4_summary["deployment_decisions"] if d["target"] == "Starch/SUM")
    fail_info = step4_summary["failure_investigation"]
    sfm_items = "".join(f"<li>{html.escape(item)}</li>" for item in step4_summary["sfm_justification_criteria"])
    plotly_js = pyo.get_plotlyjs()

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NIR Calibration &amp; Cross-Scanner Transfer — Step-by-Step Report</title>
<script>{plotly_js}</script>
<style>
  :root {{
    --bg: #0d1117; --surface: #161b22; --surface2: #21262d;
    --border: #30363d; --text: #e6edf3; --muted: #8b949e;
    --blue: #58a6ff; --green: #3fb950; --orange: #d29922;
    --red: #f85149; --purple: #bc8cff; --cyan: #57d6d0;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html {{ scroll-padding-top: 72px; scroll-behavior: smooth; }}
  body {{
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    font-size: 14.5px; line-height: 1.6;
  }}
  nav {{
    background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 0 24px; display: flex; align-items: center; gap: 6px;
    position: sticky; top: 0; z-index: 100; height: 56px; overflow-x: auto;
  }}
  nav .logo {{ font-weight: 700; font-size: 14.5px; color: var(--blue); margin-right: 14px; white-space: nowrap; }}
  nav a {{
    color: var(--muted); text-decoration: none; padding: 6px 12px; border-radius: 6px;
    font-size: 13px; white-space: nowrap; position: relative; transition: background .2s, color .2s;
  }}
  nav a:hover {{ background: var(--surface2); color: var(--text); }}
  nav a.active {{
    color: #fff; font-weight: 600;
    background: linear-gradient(180deg, #1f6feb40, #1f6feb1f);
    box-shadow: 0 0 0 1px #58a6ff77;
  }}
  .page {{ max-width: 1200px; margin: 0 auto; padding: 28px 20px 80px; }}
  .hero {{
    background: linear-gradient(135deg, #0d1117 0%, #161b22 65%, #0d1117 100%);
    border: 1px solid var(--border); border-radius: 16px;
    padding: 32px 36px; margin-bottom: 34px; position: relative; overflow: hidden;
  }}
  .hero::before {{
    content: ''; position: absolute; top: -70px; right: -70px; width: 280px; height: 280px;
    background: radial-gradient(circle, #1f6feb26 0%, transparent 70%); pointer-events: none;
  }}
  .hero-tag {{
    display: inline-block; background: #1f6feb22; color: var(--blue);
    border: 1px solid #1f6feb55; border-radius: 20px; padding: 3px 12px;
    font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 10px;
  }}
  .hero h1 {{ font-size: 27px; margin-bottom: 8px; }}
  .hero-sub {{ color: var(--muted); max-width: 780px; margin-bottom: 18px; }}
  .rec-strip {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 14px;
  }}
  .rec-pill {{
    background: var(--surface2); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 15px; font-size: 13px; color: var(--muted);
  }}
  .rec-pill.good {{ border-left: 3px solid var(--green); }}
  .rec-pill.warn {{ border-left: 3px solid var(--orange); }}
  .rec-pill b {{ display: block; color: var(--text); font-size: 12px; text-transform: uppercase; letter-spacing: .5px; margin-bottom: 4px; }}
  .section {{
    background: linear-gradient(180deg, rgba(22,27,34,0.62) 0%, rgba(14,18,24,0.52) 100%);
    border: 1px solid var(--border); border-radius: 18px;
    padding: 26px 28px; margin-bottom: 34px; box-shadow: 0 4px 22px rgba(0,0,0,0.22);
  }}
  .step-kicker {{
    font-size: 11px; font-weight: 800; letter-spacing: 1.5px; text-transform: uppercase;
    color: var(--cyan); margin-bottom: 4px;
  }}
  h2 {{
    font-size: 20px; font-weight: 600; color: var(--blue);
    border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 16px;
  }}
  h3 {{
    font-size: 12.5px; font-weight: 700; color: var(--muted);
    text-transform: uppercase; letter-spacing: .6px; margin: 18px 0 10px;
  }}
  p {{ color: var(--muted); margin-bottom: 12px; }}
  p strong {{ color: var(--text); }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 12px; margin: 14px 0 18px; }}
  .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .card .val {{ font-size: 22px; font-weight: 700; }}
  .card .lab {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}
  .card.blue .val {{ color: var(--blue); }}
  .card.green .val {{ color: var(--green); }}
  .card.orange .val {{ color: var(--orange); }}
  .card.purple .val {{ color: var(--purple); }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 16px; margin-top: 14px; }}
  .panel {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }}
  .flow {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; justify-content: center; margin: 14px 0 18px; }}
  .flow-box {{
    background: var(--surface2); border: 1px solid var(--border); border-radius: 9px;
    padding: 9px 14px; text-align: center; font-size: 12.5px; min-width: 140px;
  }}
  .flow-box b {{ display: block; color: var(--text); }}
  .flow-box span {{ color: var(--muted); font-size: 11px; }}
  .flow-arr {{ color: var(--blue); font-size: 18px; font-weight: 700; }}
  .tab-bar {{
    display: grid; gap: 4px; margin-top: 14px; border-bottom: 1px solid var(--border);
  }}
  .tab-btn {{
    background: var(--surface2); border: 1px solid var(--border); border-bottom: 1px solid var(--border);
    border-radius: 8px 8px 0 0; padding: 9px 8px; font-size: 12px; font-weight: 600;
    color: var(--muted); cursor: pointer; text-align: center; transition: all .15s;
  }}
  .tab-btn span {{ display: block; font-size: 10.5px; font-weight: 400; color: var(--muted); margin-top: 2px; }}
  .tab-btn.active {{
    background: var(--surface); color: var(--text); border-bottom: 2px solid var(--surface);
  }}
  .tab-body {{
    background: var(--surface); border: 1px solid var(--border); border-top: none;
    border-radius: 0 0 10px 10px; padding: 14px;
  }}
  .fit-img {{ width: 100%; height: auto; border-radius: 8px; display: block; }}
  .callout {{
    border-left: 3px solid var(--blue); background: rgba(88,166,255,0.08);
    padding: 12px 16px; border-radius: 0 10px 10px 0; margin-top: 14px; font-size: 13.5px; color: var(--muted);
  }}
  .callout.green {{ border-left-color: var(--green); background: rgba(63,185,80,0.08); }}
  .callout.warn {{ border-left-color: var(--orange); background: rgba(210,153,34,0.08); }}
  .callout strong {{ color: var(--text); }}
  .tbl-wrap {{ overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; margin-top: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th {{
    background: var(--surface2); color: var(--muted); font-weight: 600;
    text-align: left; padding: 8px 11px; border-bottom: 1px solid var(--border);
    font-size: 11px; text-transform: uppercase; letter-spacing: .4px; white-space: nowrap;
  }}
  td {{ padding: 8px 11px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: var(--surface2); }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 11px; font-weight: 600; }}
  .badge.good {{ background: #3fb95022; color: var(--green); border: 1px solid #3fb95055; }}
  .badge.bad {{ background: #f8514922; color: var(--red); border: 1px solid #f8514955; }}
  .badge.info {{ background: #58a6ff22; color: var(--blue); border: 1px solid #58a6ff55; }}
  ul.clean {{ padding-left: 18px; color: var(--muted); font-size: 13.5px; }}
  ul.clean li {{ margin-bottom: 6px; }}
  @media(max-width:760px) {{ .rec-strip {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<nav>
  <span class="logo">Si-Ware NIR Pipeline</span>
  <a href="#step1" class="active">Step 1 · Audit</a>
  <a href="#step2">Step 2 · Calibration</a>
  <a href="#step3">Step 3 · Transfer</a>
  <a href="#step4">Step 4 · Decision</a>
  <a href="#step5">Step 5 · Blind Inference</a>
</nav>

<div class="page">
  <div class="hero">
    <div class="hero-tag">Offline Chemometrics Review Report</div>
    <h1>NIR Calibration &amp; Transfer Across Scanners</h1>
    <p class="hero-sub">
      Chronological walkthrough from <code>results/step_1</code> through <code>results/step_5</code> for predicting
      <strong>TLC/SUM</strong> and <strong>Starch/SUM</strong> across 7 instruments (Scanners 3, 4, 11, 22, 52 &rarr; 41 &rarr; 74).
    </p>
    <div class="rec-strip">
      <div class="rec-pill good">
        <b>Recommendation</b>
        Deploy <strong>PLS (Raw)</strong> for <code>TLC/SUM</code> and <strong>PLS (Absorbance)</strong> for <code>Starch/SUM</code>,
        each paired with <strong>6-standard SST (2 components &rarr; Scanner 3)</strong> and automated <code>review = 1</code> flags.
      </div>
      <div class="rec-pill warn">
        <b>Main Limitation</b>
        Requires all 6 Kennard-Stone standards intact (dropping Sample 11 or 16 worsens S41 RMSEP above unchanged), and
        <code>n = 24</code> paired bootstrap CIs still span zero, making ongoing <code>review</code> monitoring essential on Scanner 74.
      </div>
    </div>
  </div>

  <!-- ═══════════════════════════════════════════════════ STEP 1 -->
  <div class="section" id="step1">
    <div class="step-kicker">Step 1 · results/step_1</div>
    <h2>Audit the Spectra &amp; Reference Values</h2>
    <div class="cards">
      <div class="card blue"><div class="val">{step1_summary['total_scans']}</div><div class="lab">Total Scans (7 scanners × 90)</div></div>
      <div class="card green"><div class="val">{step1_summary['labeled_scans']}</div><div class="lab">Labeled Scans (24 samples)</div></div>
      <div class="card purple"><div class="val">{step1_summary['blind_scans']}</div><div class="lab">Blind Isolated (IDs: {html.escape(str(step1_summary['blind_sample_ids']))})</div></div>
      <div class="card orange"><div class="val">{step1_summary['missing_readings_count']} / {step1_summary['duplicate_readings_count']}</div><div class="lab">Missing / Duplicate Readings</div></div>
    </div>
    <p>
      Every CSV contains <strong>257 wavenumbers</strong> (~3921–7407 cm<sup>-1</sup>). Trailing blank header columns in 4 files were cleaned,
      and <code>reading_id</code> was decoded into <code>(sample_id, repeat)</code>. Source scanners show low within-scanner repeat noise
      but clear multiplicative and baseline offsets across instruments (e.g., Scanner 11 reads higher than Scanner 4).
    </p>
    {s1_tabs_html}
    <h3>Audit Tables</h3>
    {s1_audit_tabs}
  </div>

  <!-- ═══════════════════════════════════════════════════ STEP 2 -->
  <div class="section" id="step2">
    <div class="step-kicker">Step 2 · results/step_2</div>
    <h2>Build a Calibration That Generalizes to New Samples</h2>
    <div class="flow">
      <div class="flow-box"><b>5 Source Scanners</b><span>3, 4, 11, 22, 52 (S41 &amp; S74 held out)</span></div>
      <div class="flow-arr">&rarr;</div>
      <div class="flow-box"><b>Repeat Averaging</b><span>3 repeats &rarr; 120 sample-scanner rows</span></div>
      <div class="flow-arr">&rarr;</div>
      <div class="flow-box"><b>6-Fold Grouped Split</b><span>20 Train / 4 Val samples (0 overlap)</span></div>
      <div class="flow-arr">&rarr;</div>
      <div class="flow-box"><b>Inner 5-Fold Group CV</b><span>Tune components &amp; parameters inside train</span></div>
    </div>
    <p>
      We evaluated <strong>6 candidates</strong> on identical grouped splits: <code>Training Mean</code>, <code>PLS (Raw)</code>,
      <code>PLS (SavGol 1st Deriv)</code>, <code>PLS (Absorbance log10(100/R))</code>, <code>SVR (RBF)</code>, and <code>LWR (PLS Scores)</code>.
      <strong>Selection:</strong> <code>PLS (Raw)</code> won <code>TLC/SUM</code> (RMSEP <strong>5.93</strong>), while <code>PLS (Absorbance)</code>
      won <code>Starch/SUM</code> (RMSEP <strong>4.30</strong>, halving fold-to-fold variance). Nonlinear <code>SVR-RBF</code> and <code>LWR-PLS</code> underperformed at target extremes.
    </p>
    {s2_tabs_html}
    <div class="grid-2">
      <div class="panel">
        <h3>6-Fold Grouped Validation Manifest</h3>
        {t_s2_splits}
      </div>
      <div class="panel">
        <h3>Model Comparison (Grouped 6-Fold CV)</h3>
        {t_s2_comp}
      </div>
    </div>
    <div class="grid-2">
      <div class="panel">
        <h3>Leakage Diagnostic (Random Scan Split vs Grouped Split)</h3>
        <p>Random scan splitting leaks ~21.8 / 24 sample IDs across train/val and artificially cuts scan-level error in half (kept strictly out of model selection).</p>
        {t_s2_leak}
      </div>
      <div class="panel">
        <img class="fit-img" src="{img_s2_leak}" alt="Leakage Diagnostic">
      </div>
    </div>
  </div>

  <!-- ═══════════════════════════════════════════════════ STEP 3 -->
  <div class="section" id="step3">
    <div class="step-kicker">Step 3 · results/step_3</div>
    <h2>Transfer the Calibration to Scanner 41</h2>
    <div class="flow">
      <div class="flow-box"><b>Fixed Step 2 Models</b><span>Loaded from step_2/model (no refit)</span></div>
      <div class="flow-arr">&rarr;</div>
      <div class="flow-box"><b>Kennard-Stone (6 std)</b><span>Selected from training source spectra only</span></div>
      <div class="flow-arr">&rarr;</div>
      <div class="flow-box"><b>Mean-Centered SST</b><span>2 components: Scanner 41 &rarr; Scanner 3</span></div>
      <div class="flow-arr">&rarr;</div>
      <div class="flow-box"><b>Leave-One-Out Test</b><span>Drop each of 6 standards in turn</span></div>
    </div>
    <p>
      Applying <strong>SST (2 components)</strong> reduced Scanner 41 RMSEP and bias on both targets
      (<code>TLC/SUM</code>: 6.33 &rarr; <strong>6.09</strong>; <code>Starch/SUM</code>: 4.85 &rarr; <strong>4.54</strong>) and brought predictions closer to Scanner 3.
      Leave-one-standard-out analysis shows pooled 5-standard SST still beats unchanged, but losing critical edge standards
      (especially <strong>Sample 11</strong> or <strong>Sample 16</strong>) pushes worst-case error above the unchanged baseline.
    </p>
    {s3_tabs_html}
    <div class="grid-2">
      <div class="panel">
        <h3>Paired Transfer Summary (24 OOF Held-Out Samples)</h3>
        {t_s3_sum}
        <h3>Kennard-Stone Standards per Fold</h3>
        {t_s3_std}
      </div>
      <div class="panel">
        <h3>Leave-One-Standard-Out Sensitivity</h3>
        {t_s3_sens}
      </div>
    </div>
  </div>

  <!-- ═══════════════════════════════════════════════════ STEP 4 -->
  <div class="section" id="step4">
    <div class="step-kicker">Step 4 · results/step_4</div>
    <h2>Explain Errors, Quantify Uncertainty &amp; Make a Decision</h2>
    <p>
      All 24 held-out samples are scored with equal weight across every source and transfer scanner. Paired bootstrap
      (5,000 resamples on Scanner 41) shows SST lowers MAE with 79.2% probability on <code>Starch/SUM</code> and 56.7% on <code>TLC/SUM</code>,
      though 95% CIs still cross zero due to small sample count (<code>n = 24</code>).
    </p>
    {s4_diag_tabs}
    <div class="grid-2">
      <div class="panel">
        <h3>Equal-Weight Independent Sample Scores</h3>
        {t_s4_scores}
      </div>
      <div class="panel">
        <h3>Paired Bootstrap 95% CI &amp; Review Rule Firing</h3>
        {t_s4_boot}
        <h3>Review Rule Firing Rate (Flagged Cases Kept in Metrics)</h3>
        {t_s4_firing}
      </div>
    </div>
    <div class="grid-2">
      <div class="panel">
        <h3>Failure Mode Findings</h3>
        <p>
          <strong>Sample {fail_info['primary_sample_id']} ({fail_info['primary_target']} = {fail_info['primary_reference_value']:.2f}%):</strong>
          large negative error (<code>{fail_info['primary_error_range'][0]:.1f}</code> to <code>{fail_info['primary_error_range'][1]:.1f} pp</code>)
          <strong>follows the sample</strong> across every scanner.
          <strong>Sample {fail_info['secondary_sample_id']} on Scanner {fail_info['secondary_scanner_id']}</strong>
          (<code>{fail_info['secondary_outlier_error']:+.1f} pp</code>) <strong>follows the scanner</strong> due to spectral distortion.
        </p>
        <div class="callout green">
          <strong>Pre-Deployment Decision:</strong> Both <code>TLC/SUM</code> (RMSEP {dec_tlc['sst_rmsep']:.2f} &le; 6.5, R2 {dec_tlc['sst_r2']:.3f} &ge; 0.80)
          and <code>Starch/SUM</code> (RMSEP {dec_st['sst_rmsep']:.2f}, R2 {dec_st['sst_r2']:.3f}) pass deployment criteria with
          <strong>6-standard SST + <code>review = 1</code> monitoring</strong>.
        </div>
      </div>
      <div class="panel">
        <h3>When to Adapt a Spectral Foundation Model (SFM) Instead of PLS</h3>
        <ul class="clean">{sfm_items}</ul>
      </div>
    </div>
    <div class="panel" style="margin-top:16px;">
      <img class="fit-img" src="{img_s4_scores}" alt="Scanner Metrics Comparison">
    </div>
  </div>

  <!-- ═══════════════════════════════════════════════════ STEP 5 -->
  <div class="section" id="step5">
    <div class="step-kicker">Step 5 · results/step_5</div>
    <h2>Freeze Models &amp; Predict Blind Samples</h2>
    <div class="flow">
      <div class="flow-box"><b>Refit on All 24 Samples</b><span>TLC/SUM (8 comp Raw) · Starch/SUM (7 comp Abs)</span></div>
      <div class="flow-arr">&rarr;</div>
      <div class="flow-box"><b>6 Source Standards</b><span>{html.escape(str(step5_summary['frozen_manifest']['standard_sample_ids']))}</span></div>
      <div class="flow-arr">&rarr;</div>
      <div class="flow-box"><b>Separate SST</b><span>S41 &amp; S74 fitted independently (no S74 tuning)</span></div>
      <div class="flow-arr">&rarr;</div>
      <div class="flow-box"><b>Label-Free Inference</b><span>3 scans/sample · 8/8 unit tests pass</span></div>
    </div>
    <p>
      Frozen predictions were generated one blind sample and scanner at a time for all <strong>42 rows</strong>
      (6 blind samples × 7 scanners), flagging <strong>{step5_summary['flagged_count']} predictions</strong> (<code>review = 1</code>)
      due to negative boundary predictions on Sample 2 or high repeat dispersion.
    </p>
    {s5_tabs_html}
    <h3>Final Blind Predictions (<code>results/step_5/predictions.csv</code>)</h3>
    {t_s5_blind}
  </div>
</div>

<script>
// Tab switching across steps
document.querySelectorAll('.tab-btn').forEach(function(btn) {{
  btn.addEventListener('click', function() {{
    var group = btn.getAttribute('data-group');
    var idx = btn.getAttribute('data-idx');
    document.querySelectorAll('.tab-btn[data-group="' + group + '"]').forEach(function(b) {{
      b.classList.toggle('active', b.getAttribute('data-idx') === idx);
    }});
    document.querySelectorAll('.tab-panel[data-group="' + group + '"]').forEach(function(p) {{
      p.style.display = (p.getAttribute('data-idx') === idx) ? '' : 'none';
    }});
    // Trigger resize so Plotly charts inside newly shown tabs fit cleanly
    window.dispatchEvent(new Event('resize'));
  }});
}});

// Active section highlighting in sticky navbar
var navLinks = document.querySelectorAll('nav a');
var sections = Array.from(navLinks).map(function(a) {{
  return document.querySelector(a.getAttribute('href'));
}}).filter(Boolean);

var observer = new IntersectionObserver(function(entries) {{
  entries.forEach(function(entry) {{
    if (entry.isIntersecting) {{
      navLinks.forEach(function(a) {{
        a.classList.toggle('active', a.getAttribute('href') === '#' + entry.target.id);
      }});
    }}
  }});
}}, {{ rootMargin: '-25% 0px -65% 0px' }});
sections.forEach(function(sec) {{ observer.observe(sec); }});
</script>
</body>
</html>
"""

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(html_doc, encoding="utf-8")
    return report_path
