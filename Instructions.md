# Project Instructions

## 1. Environment Setup

Install the pinned Python dependencies from the project root:

```powershell
pip install -r requirements.txt
```

## 2. Reproduce the Full Analysis (Steps 1–5)

Run the five pipeline scripts in order from the repository root:

```powershell
python scripts/step_1.py
python scripts/step_2.py
python scripts/step_3.py
python scripts/step_4.py
python scripts/step_5.py
```

Key outputs generated:
- `results/step_1/` — Data audit tables, wavenumber/reflectance summaries, and spectral plots.
- `results/step_2/` — 6-fold grouped CV splits, model comparison metrics, leakage diagnostic, and saved fold models (`results/step_2/model/`).
- `results/step_3/` — Paired Kennard-Stone standard selection, Scanner 41 SST transfer metrics, and leave-one-standard-out sensitivity results.
- `results/step_4/` — Equal-weight independent sample scores, paired bootstrap 95% CI, failure investigation traces, review-rule firing summary, and deployment decisions.
- `results/step_5/predictions.csv` — Final blind predictions (`42` rows: `scanner_id,sample_id,TLC/SUM,Starch/SUM,review`).
- `Report/Report.html` — Self-contained offline interactive HTML report.

## 3. Run Blind Inference Only from Saved Models

After `scripts/step_5.py` has frozen the bundle in `results/step_5/frozen_models/`, run inference directly without refitting:

```powershell
python scripts/step_5.py --inference-only
```

To inspect single-sample inference programmatically, use `predict_single_sample(scans, scanner_id, bundle)` in `src/step_5/inference.py` after loading `load_frozen_bundle("results/step_5/frozen_models")`.

## 4. Run Automated Tests

Run the label-free inference and core pipeline unit tests:

```powershell
python -m unittest discover -s tests -v
```

## 5. AI Use Disclosure and Verification

- **AI tools used:** Google Antigravity AI assistant (Gemini models) was used as a coding and design partner to structure modules, implement preprocessing/transfer/uncertainty scripts, and design the offline HTML report. All confidential project data remained inside the local workspace.
- **How a suggestion was checked:**
  1. **Target-specific preprocessing & nonlinear models (Step 2):** Instead of accepting a single preprocessing rule globally, we tested `pls_raw`, `pls_savgol_d1`, `pls_absorbance` (`log10(100/R)`), `svr_rbf`, and `lwr_pls` on the exact same 6-fold grouped sample splits with inner 5-fold GroupKFold tuning. This verified quantitatively that `pls_raw` generalized best for `TLC/SUM` (`RMSEP = 5.93` vs `8.53` for absorbance and `10.97` for SVR) while `pls_absorbance` reduced `Starch/SUM` error substantially (`RMSEP = 4.30` vs `5.83` for raw).
  2. **SST component count (Step 3):** Instead of blindly fixing `sst_n_components = 2`, we swept `n_components` from `2` to `5` across all folds and checked leave-one-standard-out stability, confirming `n_components = 2` avoided the overfitting observed at `4` and `5` while preserving stability under 5-standard drops.
