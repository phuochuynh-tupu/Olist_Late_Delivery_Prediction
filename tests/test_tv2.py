"""Chạy từ thư mục gốc bằng python -m unittest discover -s tests -p 'test_tv2.py' -v."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from scripts import config as cfg
from scripts.baseline import run_baseline
from scripts.model_comparison import export_metrics, validate_scores
from scripts.preprocessing import input_checks, make_preprocessor, prepare_data
from scripts.train import build_models


class TestTV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = prepare_data()
        cls.directory = cfg.REPORTS / "metrics"

    def test_input_checks(self):
        self.assertEqual(len(cfg.FEATURES), 20)
        self.assertTrue(set(cfg.FEATURES).isdisjoint(cfg.EXCLUDED))
        expected = self.data.checks.fillna("").astype(str)
        saved = pd.read_csv(self.directory / "input_checks.csv", dtype=str,
                            keep_default_na=False)
        pd.testing.assert_frame_equal(saved, expected, check_dtype=False)
        self.assertEqual(set(saved.status), {"INFO", "PASS"})

    def test_shared_order_is_rejected(self):
        invalid = self.data.validation.copy()
        invalid.loc[0, "order_id"] = self.data.train.order_id.iloc[0]
        with self.assertRaisesRegex(ValueError, "shared_order_ids"):
            input_checks(self.data.train, invalid)

    def test_unexpected_feature_is_rejected(self):
        invalid = self.data.train.rename(columns={"promised_days": cfg.DELIVERED})
        with self.assertRaisesRegex(ValueError, "schema_mismatch"):
            input_checks(invalid, self.data.validation)

    def test_train_only_imputation_and_unseen_state(self):
        x = self.data.train[cfg.FEATURES]
        prep = make_preprocessor().fit(x)
        medians = prep.named_transformers_["num"].named_steps["fill"].statistics_
        np.testing.assert_allclose(medians, x[cfg.NUMERIC].median().values)
        single = self.data.validation[cfg.FEATURES].iloc[:1].copy()
        single["customer_state"] = "UNKNOWN"
        single["total_weight_g"] = np.nan
        matrix = prep.transform(single)
        self.assertEqual(matrix.shape, (1, 46))
        self.assertTrue(np.isfinite(matrix).all())
        self.assertTrue((matrix[0, len(cfg.NUMERIC):] == 0).all())

    def test_class_counts_and_weights(self):
        table = pd.read_csv(self.directory / "class_balance.csv")
        pd.testing.assert_frame_equal(table, self.data.balance, check_dtype=False)
        self.assertEqual(len(table), 4)
        self.assertTrue(table.loc[table.split == "validation", "train_weight"].isna().all())
        train = table.loc[table.split == "train"]
        np.testing.assert_allclose(train["count"] * train.train_weight, len(self.data.train) / 2)
        np.testing.assert_allclose(table.groupby("split").ratio.sum(), 1.0)

    def test_time_boundaries(self):
        dates = [cfg.APPROVED, cfg.DELIVERED]
        raw = pd.read_csv(cfg.ORDERS, usecols=["order_id", *dates], parse_dates=dates)
        times = self.data.train[["order_id"]].merge(raw, how="left", on="order_id")
        held_out = set()
        for fit, check in self.data.folds:
            self.assertLess(times.loc[fit, cfg.DELIVERED].max(),
                            times.loc[check, cfg.APPROVED].min())
            self.assertTrue(held_out.isdisjoint(check))
            held_out.update(check)
            self.assertTrue(set(fit).isdisjoint(check))

    def test_reproduce_baseline(self):
        with TemporaryDirectory() as directory:
            calculated = run_baseline(self.data, Path(directory))
        baseline = pd.read_csv(self.directory / "baseline_metrics.csv")
        pd.testing.assert_frame_equal(calculated, baseline, check_dtype=False,
                                      rtol=1e-9, atol=1e-10)
        report = pd.read_csv(self.directory / "model_comparison.csv")
        dummy = report.loc[report.model == cfg.BASELINE].reset_index(drop=True)
        pd.testing.assert_frame_equal(dummy, baseline)

    def test_all_six_tables(self):
        self.assertEqual(set(build_models()), set(cfg.MODEL_NAMES))
        with TemporaryDirectory() as tmp:
            temp = Path(tmp)
            (temp / "modeling").mkdir()
            for name in ("validation_comparison.csv", "temporal_cv.csv", "folds.csv"):
                source = cfg.REPORTS / "modeling" / name
                (temp / "modeling" / name).write_bytes(source.read_bytes())
            export_metrics(self.data, temp)
            files = list((temp / "metrics").glob("*.csv"))
            self.assertEqual(len(files), 6)
            for path in files:
                if path.name in ("class_balance.csv", "input_checks.csv"):
                    continue  # Hai bảng được so sánh theo từng cột ở các kiểm thử riêng.
                self.assertEqual(
                    path.read_text(encoding="utf-8"),
                    (self.directory / path.name).read_text(encoding="utf-8")
                )

    def test_inconsistent_confusion_matrix_is_rejected(self):
        scores = pd.read_csv(self.directory / "model_comparison.csv")
        scores.loc[0, "TP"] += 1
        with self.assertRaisesRegex(ValueError, "Số đơn"):
            validate_scores(scores, self.data.validation[cfg.TARGET])


if __name__ == "__main__":
    unittest.main()
