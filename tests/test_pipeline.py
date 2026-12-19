"""Sanity tests for the DSC293 bin-fill pipeline.

Run:
    python tests/test_pipeline.py
or (if pytest is installed):
    pytest tests/
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import (BANDS, FEATURE_COLS, RAW_COLS, SLOTS, TARGET_COL,  # noqa: E402
                          build_features, clean_logs, make_prediction_frame)
from src.generate_data import generate_logs  # noqa: E402


class TestDataAndFeatures(unittest.TestCase):
    def test_generator_schema_and_size(self):
        df = generate_logs("2026-12-01", n_days=14, seed=42)
        self.assertEqual(list(df.columns), RAW_COLS)
        self.assertEqual(len(df), 14 * 3 * 12)
        self.assertTrue(set(df["slot"]).issubset(SLOTS))
        self.assertTrue(set(df["fill_band"]).issubset(BANDS))
        self.assertTrue(set(df["service_seen"]).issubset({"Yes", "No"}))
        # an observed service means the bin was emptied -> visible band is Low
        self.assertTrue((df.loc[df["service_seen"] == "Yes", "fill_band"] == "Low").all())

    def test_clean_logs_handles_messy_rows(self):
        raw = pd.DataFrame(
            {
                "date": ["2026-12-01", "2026-12-01", "not-a-date", "2026-12-01"],
                "bin_code": [" b-01 ", "B-01", "B-01", "B-01"],
                "slot": [" morning", "Morning", "Morning", "Evening"],
                "fill_band": ["high", "Medium", "Low", "Low"],
                "service_seen": ["no", "Yes", "No", "1"],
            }
        )
        clean = clean_logs(raw, verbose=False)
        # invalid date dropped; duplicate (date, bin, slot) keeps the latest -> 2 rows
        self.assertEqual(len(clean), 2)
        morning = clean.loc[clean["slot"] == "Morning"].iloc[0]
        self.assertEqual(morning["fill_band"], "Medium")
        self.assertEqual(morning["service_seen"], "Yes")
        self.assertEqual(clean.loc[clean["slot"] == "Evening", "service_seen"].iloc[0], "Yes")

    def test_features_have_no_leakage_and_no_missing(self):
        clean = clean_logs(generate_logs(seed=42), verbose=False)
        feat = build_features(clean)
        self.assertEqual(len(feat), 12 * (14 * 3 - 3))
        self.assertEqual(int(feat[FEATURE_COLS].isna().sum().sum()), 0)
        self.assertNotIn("service_seen", FEATURE_COLS)
        self.assertTrue(set(feat[TARGET_COL].unique()).issubset({0, 1}))

        # changing an observation's OWN service_seen must not change its own features
        # (only later observations may see it through lag features)
        target = clean.iloc[30]
        clean_flipped = clean.copy()
        clean_flipped.loc[clean_flipped.index[30], "service_seen"] = (
            "No" if target["service_seen"] == "Yes" else "Yes"
        )
        feat_flipped = build_features(clean_flipped)
        mask = (
            (feat["bin_code"] == target["bin_code"])
            & (feat["date"].astype(str) == target["date"])
            & (feat["slot"].astype(str) == target["slot"])
        )
        pd.testing.assert_frame_equal(
            feat.loc[mask, FEATURE_COLS].reset_index(drop=True),
            feat_flipped.loc[mask, FEATURE_COLS].reset_index(drop=True),
        )

    def test_prediction_frame_matches_training_features(self):
        clean = clean_logs(generate_logs(seed=42), verbose=False)
        feat = build_features(clean)
        for bin_code, date, slot in [("B-02", "2026-12-10", "Evening"), ("B-08", "2026-12-07", "Midday")]:
            row = make_prediction_frame(clean, bin_code, date, slot)
            ref = feat[
                (feat["bin_code"] == bin_code)
                & (feat["date"].astype(str) == date)
                & (feat["slot"].astype(str) == slot)
            ][FEATURE_COLS].reset_index(drop=True)
            pd.testing.assert_frame_equal(row.reset_index(drop=True), ref, check_dtype=False)

    def test_saved_best_model_predicts_probabilities(self):
        import joblib

        model_path = ROOT / "models" / "best_model.joblib"
        if not model_path.exists():
            self.skipTest("model not trained yet - run the notebook first")
        model = joblib.load(model_path)
        clean = clean_logs(pd.read_csv(ROOT / "data" / "raw" / "bin_fill_log.csv", dtype=str), verbose=False)
        X = make_prediction_frame(clean, "B-02", "2026-12-15", "Evening")
        prob = float(model.predict_proba(X)[0, 1])
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)
        self.assertEqual(int(model.predict(X)[0]), int(prob >= 0.5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
