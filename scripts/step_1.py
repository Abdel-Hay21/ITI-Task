"""Run Step 1: Audit spectra and reference values."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow direct execution via `python scripts/step_1.py` from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader                import load_all_scanners, load_config, load_reference_values
from src.step_1.decode_the_readings import decode_all_scanners
from src.step_1.verify_the_join     import verify_join_and_completeness
from src.step_1.examine_the_spectra import (
    audit_wavenumber_grids,
    audit_reflectance_values,
    compare_sample_repeats,
    save_step1_plots,
)



def main() -> None:
    """Execute the full Step 1 audit and save structured outputs."""
    config = load_config(PROJECT_ROOT / "config.yaml")

    paths_cfg    = config["paths"   ]
    scanners_cfg = config["scanners"]
    data_cfg     = config["data"    ]
    step1_cfg    = config["step_1"  ]

    data_dir = PROJECT_ROOT / paths_cfg["data_dir"      ]
    ref_path = PROJECT_ROOT / paths_cfg["reference_file"]
    out_dir  = PROJECT_ROOT / paths_cfg["step_1_dir"    ]
    out_dir.mkdir(parents=True, exist_ok=True)

    num_wavenumbers = int(data_cfg["num_wavenumbers"])
    sample_id_col   = str(data_cfg["reference_sample_id_col"])
    target_cols     = list(data_cfg["target_columns"])

    scanners = load_all_scanners     (data_dir, num_wavenumbers=num_wavenumbers)
    ref_df   = load_reference_values (ref_path, sample_id_col=sample_id_col, target_cols=target_cols)

    decoded_df, grids, channel_cols = decode_all_scanners(scanners)

    join_result = verify_join_and_completeness(
        decoded_df    = decoded_df,
        ref_df        = ref_df,
        sample_id_col = sample_id_col,
        target_cols   = target_cols,
    )

    grid_audit = audit_wavenumber_grids(
        grids                = grids,
        reference_scanner_id = int(scanners_cfg["reference_grid_scanner"]),
    )
    reflectance_audit = audit_reflectance_values(
        decoded_df   = decoded_df,
        channel_cols = channel_cols,
        low_thresh   = float(step1_cfg["low_reflectance_threshold"]),
        high_thresh  = float(step1_cfg["high_reflectance_threshold"]),
    )
    repeat_comparison = compare_sample_repeats(
        labeled_df      = join_result["labeled_df"],
        channel_cols    = channel_cols,
        sample_id       = int(step1_cfg["representative_sample_id"]),
        source_scanners = [int(s) for s in scanners_cfg["source"]],
    )

    #saved_plots = save_step1_plots(
    #    output_dir        = out_dir,
    #    repeat_comparison = repeat_comparison,
    #    grids             = grids,
    #    channel_cols      = channel_cols,
    #    source_scanners   = [int(s) for s in scanners_cfg["source"]],
    #)

    saved_plots = save_step1_plots(
        output_dir      = out_dir,
        labeled_df      = join_result["labeled_df"],
        grids           = grids,
        channel_cols    = channel_cols,
        source_scanners = [int(s) for s in scanners_cfg["source"]],
    )    
    join_result["scanner_summary"].to_csv(out_dir / "scanner_join_summary.csv", index=False)
    grid_audit.to_csv(out_dir / "wavenumber_grid_audit.csv", index=False)
    reflectance_audit.to_csv(out_dir / "reflectance_audit.csv", index=False)
    repeat_comparison["within_scanner_stats"].to_csv(
        out_dir / f"sample_{repeat_comparison['sample_id']}_within_scanner_stats.csv",
        index=False,
    )

    summary_payload = {
        "total_scans"                   : join_result["total_scans"],
        "labeled_scans"                 : join_result["labeled_scans"],
        "blind_scans"                   : join_result["blind_scans"],
        "labeled_sample_ids"            : join_result["labeled_sample_ids"],
        "blind_sample_ids"              : join_result["blind_sample_ids"],
        "unmatched_reference_ids"       : join_result["unmatched_reference_ids"],
        "missing_readings_count"        : len(join_result["missing_readings"]),
        "duplicate_readings_count"      : len(join_result["duplicate_readings"]),
        "duplicate_sample_repeats_count": len(join_result["duplicate_sample_repeats"]),
        "representative_sample_id"      : repeat_comparison["sample_id"],
        "across_scanner_mean_std"       : repeat_comparison["across_scanner_mean_std"],
        "across_scanner_max_std"        : repeat_comparison["across_scanner_max_std"],
        "across_scanner_max_range"      : repeat_comparison["across_scanner_max_range"],
        "saved_plots"                   : [str(p.relative_to(PROJECT_ROOT)) for p in saved_plots],
    }
    with (out_dir / "audit_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    print("=== STEP 1: SPECTRA & REFERENCE AUDIT ===")
    print(f"Total scans: {join_result['total_scans']}")
    print(
        f"Labeled scans: {join_result['labeled_scans']} "
        f"({len(join_result['labeled_sample_ids'])} samples)"
    )
    print(
        f"Blind scans set aside: {join_result['blind_scans']} "
        f"(sample IDs: {join_result['blind_sample_ids']})"
    )
    print(f"Missing readings: {len(join_result['missing_readings'])}")
    print(f"Duplicate reading IDs: {len(join_result['duplicate_readings'])}")
    print("\n--- Join Summary by Scanner ---")
    print(join_result["scanner_summary"].to_string(index=False))
    print("\n--- Wavenumber Grid Audit ---")
    print(grid_audit.to_string(index=False))
    print("\n--- Reflectance Audit ---")
    print(reflectance_audit.to_string(index=False))
    print(
        f"\n--- Sample {repeat_comparison['sample_id']} Within-Scanner Repeat Stats ---"
    )
    print(repeat_comparison["within_scanner_stats"].to_string(index=False))
    print(
        f"Across-scanner mean std: {repeat_comparison['across_scanner_mean_std']:.4f}, "
        f"max range: {repeat_comparison['across_scanner_max_range']:.4f}"
    )
    print(f"\nSaved Step 1 outputs to: {out_dir}")


if __name__ == "__main__":
    main()
