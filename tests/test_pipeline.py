"""Unit and inference verification tests (no labels required at inference time)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.step_1.decode_the_readings import decode_reading_id
from src.step_2.validation_split import create_grouped_sample_splits
from src.step_3.transfer_calibration import SSTTransfer
from src.step_4.failure_and_review_rule import SpectralReviewRule
from src.step_5.freeze_and_package import load_frozen_bundle
from src.step_5.inference import predict_single_sample


class TestStep1And2Core(unittest.TestCase):
    """Verify reading decoding and grouped split invariants."""

    def test_decode_reading_id_valid_and_invalid(self) -> None:
        self.assertEqual(decode_reading_id(303), (30, 3))
        self.assertEqual(decode_reading_id(11), (1, 1))
        with self.assertRaises(ValueError):
            decode_reading_id(304)
        with self.assertRaises(ValueError):
            decode_reading_id(-11)
        with self.assertRaises(ValueError):
            decode_reading_id(True)

    def test_grouped_splits_never_overlap(self) -> None:
        sample_ids = list(range(1, 25))
        splits = create_grouped_sample_splits(sample_ids, n_splits=6, random_state=42)
        self.assertEqual(len(splits), 6)
        seen_val: list[int] = []
        for split in splits:
            tr = set(split["train_sample_ids"])
            va = set(split["val_sample_ids"])
            self.assertTrue(tr.isdisjoint(va))
            seen_val.extend(split["val_sample_ids"])
        self.assertEqual(sorted(seen_val), sample_ids)


class TestStep3And4Components(unittest.TestCase):
    """Verify SST alignment and automated review rule boundaries."""

    def test_sst_recovers_affine_shift_on_shared_subspace(self) -> None:
        rng = np.random.default_rng(7)
        x_a = 50.0 + rng.normal(0.0, 5.0, size=(6, 40))
        x_b = x_a * 1.15 + 4.0
        sst = SSTTransfer(n_components=2).fit(x_a, x_b)

        x_test_a = 50.0 + rng.normal(0.0, 5.0, size=(4, 40))
        x_test_b = x_test_a * 1.15 + 4.0
        x_corr = sst.transform(x_test_b)
        self.assertLess(
            float(np.mean(np.abs(x_corr - x_test_a))),
            float(np.mean(np.abs(x_test_b - x_test_a))),
        )

    def test_review_rule_flags_repeat_dispersion_and_oob_prediction(self) -> None:
        rng = np.random.default_rng(11)
        x_tr = 60.0 + rng.normal(0.0, 1.0, size=(30, 20))
        rep_tr = np.full(30, 0.3)
        groups = np.repeat(np.arange(1, 11), 3)

        rule = SpectralReviewRule(
            pca_n_components=4, quantile_threshold=0.95, pred_min=0.0, pred_max=100.0
        ).fit(x_tr, rep_tr, train_groups=groups, inner_n_folds=5)

        normal = rule.evaluate(
            spectra=x_tr[:1],
            mean_repeat_stds=np.array([0.25]),
            predictions_by_target={"TLC/SUM": np.array([25.0]), "Starch/SUM": np.array([15.0])},
        )
        self.assertEqual(int(normal["review"].iloc[0]), 0)

        oob = rule.evaluate(
            spectra=x_tr[:1],
            mean_repeat_stds=np.array([0.25]),
            predictions_by_target={"TLC/SUM": np.array([-1.5]), "Starch/SUM": np.array([15.0])},
        )
        self.assertEqual(int(oob["review"].iloc[0]), 1)
        self.assertIn("out_of_bounds_prediction", str(oob["review_reasons"].iloc[0]))


class TestStep5LabelFreeInference(unittest.TestCase):
    """Test frozen inference without labels: permutation invariance and missing-channel errors."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.frozen_dir = PROJECT_ROOT / "results" / "step_5" / "frozen_models"
        cls.predictions_path = PROJECT_ROOT / "results" / "step_5" / "predictions.csv"
        if not (cls.frozen_dir / "frozen_manifest.json").is_file():
            raise unittest.SkipTest("Frozen Step 5 bundle not found; run scripts/step_5.py first.")
        cls.bundle = load_frozen_bundle(cls.frozen_dir)
        cls.channel_cols = list(cls.bundle["manifest"]["channel_cols"])

    def _make_synthetic_sample_df(self, seed: int = 123) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        base = np.linspace(35.0, 85.0, len(self.channel_cols))
        scans = np.vstack([base + rng.normal(0.0, 0.3, size=len(self.channel_cols)) for _ in range(3)])
        return pd.DataFrame(scans, columns=self.channel_cols)

    def test_shuffling_scans_preserves_predictions_and_review(self) -> None:
        sample_df = self._make_synthetic_sample_df(seed=99)
        shuffled_df = sample_df.iloc[[2, 0, 1]].reset_index(drop=True)

        for scanner_id in [3, 41, 74]:
            res_orig = predict_single_sample(sample_df, scanner_id=scanner_id, bundle=self.bundle)
            res_shuf = predict_single_sample(shuffled_df, scanner_id=scanner_id, bundle=self.bundle)

            self.assertEqual(res_orig["review"], res_shuf["review"])
            self.assertEqual(res_orig["review_reasons"], res_shuf["review_reasons"])
            for target in self.bundle["manifest"]["target_cols"]:
                self.assertAlmostEqual(
                    res_orig["predictions"][target],
                    res_shuf["predictions"][target],
                    places=12,
                )

        # Also verify raw numpy array permutation invariance.
        arr = sample_df.to_numpy(dtype=float)
        res_arr_orig = predict_single_sample(arr, scanner_id=74, bundle=self.bundle)
        res_arr_shuf = predict_single_sample(arr[[1, 2, 0]], scanner_id=74, bundle=self.bundle)
        for target in self.bundle["manifest"]["target_cols"]:
            self.assertAlmostEqual(
                res_arr_orig["predictions"][target],
                res_arr_shuf["predictions"][target],
                places=12,
            )

    def test_missing_channel_triggers_clear_error(self) -> None:
        sample_df = self._make_synthetic_sample_df(seed=101)

        dropped_df = sample_df.drop(columns=[self.channel_cols[-1]])
        with self.assertRaisesRegex(ValueError, "Missing spectral channels"):
            predict_single_sample(dropped_df, scanner_id=74, bundle=self.bundle)

        dropped_arr = sample_df.to_numpy(dtype=float)[:, :-1]
        with self.assertRaisesRegex(ValueError, "Channel count mismatch"):
            predict_single_sample(dropped_arr, scanner_id=74, bundle=self.bundle)

    def test_invalid_scan_count_nan_and_unknown_scanner_raise_error(self) -> None:
        sample_df = self._make_synthetic_sample_df(seed=105)

        with self.assertRaisesRegex(ValueError, "Expected exactly 3 repeat scans"):
            predict_single_sample(sample_df.iloc[:2], scanner_id=3, bundle=self.bundle)

        nan_df = sample_df.copy()
        nan_df.iloc[0, 10] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            predict_single_sample(nan_df, scanner_id=3, bundle=self.bundle)

        with self.assertRaisesRegex(ValueError, "Unsupported scanner_id"):
            predict_single_sample(sample_df, scanner_id=999, bundle=self.bundle)

    def test_blind_predictions_csv_schema_and_types(self) -> None:
        self.assertTrue(
            self.predictions_path.is_file(),
            f"Expected predictions CSV at {self.predictions_path}",
        )
        df = pd.read_csv(self.predictions_path)
        self.assertEqual(
            list(df.columns),
            ["scanner_id", "sample_id", "TLC/SUM", "Starch/SUM", "review"],
        )
        self.assertEqual(len(df), 42)
        self.assertTrue(pd.api.types.is_integer_dtype(df["scanner_id"]))
        self.assertTrue(pd.api.types.is_integer_dtype(df["sample_id"]))
        self.assertTrue(pd.api.types.is_integer_dtype(df["review"]))
        self.assertTrue(set(df["review"].unique()).issubset({0, 1}))
        self.assertTrue(np.all(np.isfinite(df["TLC/SUM"].to_numpy(dtype=float))))
        self.assertTrue(np.all(np.isfinite(df["Starch/SUM"].to_numpy(dtype=float))))


if __name__ == "__main__":
    unittest.main()
