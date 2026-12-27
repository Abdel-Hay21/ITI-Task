# NIR Calibration & Cross-Scanner Transfer Pipeline

End-to-end Python pipeline for auditing NIR reflectance spectra, building grouped sample calibrations for `TLC/SUM` and `Starch/SUM`, transferring calibrations from five source scanners (`3, 4, 11, 22, 52`) to new scanners (`41` and `74`) using 6-standard Spectral Space Transformation (SST), evaluating uncertainty and failure modes, and generating frozen label-free blind predictions.

## Headline Recommendation & Main Limitation

- **Decision (both targets):** **Deploy with 6-standard SST** (`deploy_with_sst_6_standards`), using target-specific source models:
  - `TLC/SUM`: `pls_raw` (`RMSEP = 6.09`, `R² = 0.839`, `Bias = -1.87` pp on Scanner 41; criteria: `RMSEP <= 6.5`, `R² >= 0.80`, `|Bias| <= 2.0`).
  - `Starch/SUM`: `pls_absorbance` (`RMSEP = 4.54`, `R² = 0.867`, `Bias = -0.37` pp on Scanner 41).
- **Main limitations:**
  1. **Requires all 6 paired standards:** Leave-one-standard-out sensitivity shows that dropping the worst single standard raises Scanner 41 RMSEP above the unchanged baseline (`7.27` vs `6.33` for `TLC/SUM`; `5.75` vs `4.85` for `Starch/SUM`).
  2. **Uncertain transfer gain magnitude:** With 24 held-out samples, the paired bootstrap 95% CI for `ΔMAE (SST − unchanged)` spans zero for both targets (`TLC/SUM`: `[-0.81, +0.64]`, `P(improves) = 56.7%`; `Starch/SUM`: `[-1.41, +0.60]`, `P(improves) = 79.2%`). Scanner 74 performance must therefore be monitored after deployment rather than assumed identical to Scanner 41.

## Deliverables

| Deliverable | Path | Details |
|---|---|---|
| **Python project** | `src/`, `scripts/`, `config.yaml`, `requirements.txt` | Reproducible Steps 1–5 pipeline with pinned dependencies. |
| **Offline interactive HTML report** | [`Report/Report.html`](Report/Report.html) | Self-contained (`9.28 MB`, zero external CDN links): recommendation, split design, validation metrics, interactive prediction plots with sample IDs on hover, residuals by scanner, and paired transfer comparison. |
| **Blind predictions CSV** | [`results/step_5/predictions.csv`](results/step_5/predictions.csv) | `42` rows (`6` blind samples × `7` scanners), exact columns `scanner_id,sample_id,TLC/SUM,Starch/SUM,review`. |
| **Instructions & AI disclosure** | [`Instructions.md`](Instructions.md) | Setup, full reproduction, inference-only execution, test commands, and AI use disclosure & verification. |
| **Automated tests** | [`tests/test_pipeline.py`](tests/test_pipeline.py) | `8` unit & label-free inference tests (including scan-shuffle invariance and missing-channel error checks). |

## Pipeline Summary (Steps 1–5)

1. **Step 1 — Audit spectra & references (`src/step_1/`)**
   - `630` total scans (`7` scanners × `30` samples × `3` repeats): `504` labeled (`24` samples) and `126` reserved blind (`6` samples: `[2, 4, 13, 18, 21, 27]`).
   - Zero missing or duplicate readings and zero unmatched reference IDs.
   - All `7` wavenumber grids have `257` strictly increasing channels (max diff vs Scanner 3: `~0.06 cm⁻¹`). No NaN/Inf or negative reflectance values; values `> 100%` occur on all scanners (most prominently Scanners 11 and 74), which are retained (note: `log10(100/R)` yields finite, slightly negative absorbance values for `R > 100%`).

2. **Step 2 — Calibration & leakage diagnostic (`src/step_2/`)**
   - **6-fold grouped CV** over the `24` labeled samples (`20` train / `4` val per fold) on source scanners `[3, 4, 11, 22, 52]` with repeats averaged per `(scanner_id, sample_id)` and verified zero sample-ID overlap.
   - Best models on identical splits (inner 5-fold `GroupKFold` tuning inside each training set):
     - `TLC/SUM`: `pls_raw` (`RMSEP = 5.93`) vs `training_mean` (`15.67`), `pls_savgol_d1` (`6.41`), `lwr_pls` (`7.07`), `pls_absorbance` (`8.53`), `svr_rbf` (`10.97`).
     - `Starch/SUM`: `pls_absorbance` (`RMSEP = 4.30`) vs `training_mean` (`12.93`), `pls_savgol_d1` (`5.39`), `lwr_pls` (`5.57`), `svr_rbf` (`5.77`), `pls_raw` (`5.83`).
   - **Leakage diagnostic** (kept out of model selection): a random scan-level split shares `20–23` (mean `21.83`) of `24` sample IDs between train and val and artificially drops scan-level RMSEP (`TLC/SUM`: `3.72` vs `6.89`; `Starch/SUM`: `3.56` vs `4.93`).

3. **Step 3 — Transfer to Scanner 41 (`src/step_3/`)**
   - Per fold, `6` paired standards are selected strictly from source training samples via Kennard-Stone.
   - Mean-centered **SST (`n_components = 2`)** improves all metrics on Scanner 41 vs unchanged:
     - `TLC/SUM`: RMSEP `6.33 → 6.09`, MAE `4.77 → 4.70`, Bias `-2.70 → -1.87`, RMSD vs S3 `2.73 → 2.28`.
     - `Starch/SUM`: RMSEP `4.85 → 4.54`, MAE `3.97 → 3.55`, Bias `-0.94 → -0.37`, RMSD vs S3 `4.92 → 2.76`.
   - **Leave-one-standard-out sensitivity** keeps the source model fixed and shows worst-case 5-standard drops degrade both targets below unchanged.

4. **Step 4 — Scoring, uncertainty, failure trace & decision (`src/step_4/`)**
   - Equal-weight held-out scoring per sample across source scanners and Scanner 41 (`unchanged` vs `sst`), including all flagged samples.
   - **Failure investigation:** Sample `11` (`TLC/SUM`, ref `35.07%`) fails across every scanner (`-12.6` to `-20.2` pp) → follows the **sample**. Sample `25` on Scanner `22` (`TLC/SUM`, ref `3.43%`) has `+18.85` pp error only on S22 → follows the **scanner**.
   - **Review rule:** Combines repeat dispersion, Hotelling `T²`, Q-residual RMSE (inner `GroupKFold` OOF 98th percentile thresholds), and prediction bounds `[0, 100]`. Fires `4.2%–12.5%` across source/transfer scanners.
   - Pre-defined deployment criteria and evidence required to justify a spectral foundation model over PLS are saved in [`results/step_4/deployment_decision.csv`](results/step_4/deployment_decision.csv) and [`results/step_4/step4_summary.json`](results/step_4/step4_summary.json).

5. **Step 5 — Frozen packaging & blind inference (`src/step_5/`)**
   - Models refit on all `24` labeled source samples; `6` standards chosen from source data alone: `[14, 19, 23, 16, 10, 11]`.
   - Separate SST transforms fit for Scanners `41` and `74` using only the `6` standards; all other labeled spectra on Scanner `74` are ignored.
   - Single-sample inference runs on `3` scans per `(scanner_id, sample_id)` without refitting, outputting `results/step_5/predictions.csv`.

## Quickstart

```powershell
pip install -r requirements.txt

# Reproduce Steps 1–5 and regenerate Report/Report.html
python scripts/step_1.py
python scripts/step_2.py
python scripts/step_3.py
python scripts/step_4.py
python scripts/step_5.py

# Run blind inference only from saved frozen models
python scripts/step_5.py --inference-only

# Run automated tests
python -m unittest discover -s tests -v
```

See [`Instructions.md`](Instructions.md) for full details and AI use disclosure.

## Project Structure

- `config.yaml` — Central pipeline configuration (paths, scanner roles, model & transfer settings, review thresholds).
- `src/data_loader.py` — CSV/Excel loading, trailing blank-column cleanup, and schema validation.
- `src/step_1/` — Reading ID decoding, reference join verification, and spectral/grid audit plots.
- `src/step_2/` — Grouped 6-fold sample splits, baseline & candidate models, and leakage diagnostic.
- `src/step_3/` — Kennard-Stone standard selection, mean-centered SST transfer, and leave-one-standard-out sensitivity.
- `src/step_4/` — Equal-weight scoring, paired bootstrap 95% CI, failure tracing, PCA/repeat-dispersion review rule, and deployment decision.
- `src/step_5/` — Frozen packaging (`frozen_models/`), single-sample blind inference, diagnostic plots, and offline HTML report generation.
- `scripts/` — CLI entry points (`step_1.py` through `step_5.py`).
- `tests/` — Unit and label-free inference tests (`test_pipeline.py`).

## Confidentiality

All task materials, spectra, reference values, and outputs are **confidential** and kept strictly within this private workspace.
