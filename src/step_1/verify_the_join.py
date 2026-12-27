"""Verify the join between scanner readings and reference values."""

from __future__ import annotations

from typing import Any

import pandas as pd


def verify_join_and_completeness(
    decoded_df    : pd.DataFrame,
    ref_df        : pd.DataFrame,
    valid_repeats : tuple[int, ...] = (1, 2, 3),
    sample_id_col : str = "Sample ID",
    target_cols   : list[str] | None = None,
) -> dict[str, Any]:
    """Check duplicates, missing repeats, and labeled vs blind scan counts."""
    targets = target_cols or ["TLC/SUM", "Starch/SUM"]

    dup_reading_mask       = decoded_df.duplicated(subset=["scanner_id", "reading_id"]         , keep=False)
    dup_sample_repeat_mask = decoded_df.duplicated(subset=["scanner_id", "sample_id", "repeat"], keep=False)

    duplicate_readings       = decoded_df.loc[dup_reading_mask      , ["scanner_id", "reading_id", "sample_id", "repeat"]].to_dict(orient="records")
    duplicate_sample_repeats = decoded_df.loc[dup_sample_repeat_mask, ["scanner_id", "reading_id", "sample_id", "repeat"]].to_dict(orient="records")

    all_sample_ids = sorted(decoded_df["sample_id"].unique().tolist())
    ref_sample_ids = sorted(ref_df[sample_id_col].unique().tolist())

    missing_readings: list[dict[str, int]] = []
    scanner_rows    : list[dict[str, Any]] = []

    ref_rename = ref_df.rename(columns={sample_id_col: "sample_id"})
    merged     = decoded_df.merge(
        ref_rename[["sample_id", *targets]],
        on        ="sample_id",
        how       ="left",
        indicator =True,
    )
    merged["is_labeled"] = merged["_merge"] == "both"
    merged = merged.drop(columns=["_merge"])

    for scanner_id, group in merged.groupby("scanner_id", sort=True):
        present_pairs = set(zip(group["sample_id"].tolist(), group["repeat"].tolist()))
        scanner_missing = 0
        for sid in all_sample_ids:
            for rep in valid_repeats:
                if (sid, rep) not in present_pairs:
                    scanner_missing += 1
                    missing_readings.append(
                        {"scanner_id": int(scanner_id), "sample_id": int(sid), "repeat": int(rep)}
                    )

        scanner_rows.append(
            {
                "scanner_id"               : int(scanner_id),
                "total_scans"              : int(len(group)),
                "labeled_scans"            : int(group["is_labeled"].sum()),
                "blind_scans"              : int((~group["is_labeled"]).sum()),
                "unique_samples"           : int(group["sample_id"].nunique()),
                "missing_expected_readings": int(scanner_missing),
                "duplicate_readings"       : int(group.duplicated(subset=["reading_id"]).sum()),
            }
        )

    labeled_df = merged.loc[ merged["is_labeled"]].copy().reset_index(drop=True)
    blind_df   = merged.loc[~merged["is_labeled"]].copy().reset_index(drop=True)

    labeled_sample_ids      = sorted(labeled_df["sample_id"].unique().tolist())
    blind_sample_ids        = sorted(blind_df  ["sample_id"].unique().tolist())
    unmatched_reference_ids = sorted(set(ref_sample_ids) - set(all_sample_ids))

    return {
        "merged_df"               : merged,
        "labeled_df"              : labeled_df,
        "blind_df"                : blind_df,
        "scanner_summary"         : pd.DataFrame(scanner_rows),
        "total_scans"             : int(len(merged)),
        "labeled_scans"           : int(len(labeled_df)),
        "blind_scans"             : int(len(blind_df)),
        "all_sample_ids"          : all_sample_ids,
        "labeled_sample_ids"      : labeled_sample_ids,
        "blind_sample_ids"        : blind_sample_ids,
        "unmatched_reference_ids" : unmatched_reference_ids,
        "missing_readings"        : missing_readings,
        "duplicate_readings"      : duplicate_readings,
        "duplicate_sample_repeats": duplicate_sample_repeats,
    }
