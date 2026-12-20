"""Kiểm thử chức năng dự đoán dữ liệu mới theo ngưỡng đã chốt (Nhiệm vụ 09 - TV3).

Chạy từ thư mục gốc bằng:
- python -m unittest discover -s tests -p "test_predict.py" -v
- python tests/test_predict.py
"""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import config as cfg
from scripts.predict import (
    DEFAULT_MODEL_PATH,
    DEFAULT_PARAMS_PATH,
    PREDICTION_OUTPUT_COLUMNS,
    load_predictor,
    predict_csv,
    predict_dataframe,
    predict_one,
    sample_new_orders,
)


class TestPredict(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = load_predictor()
        cls.best_params = json.loads(DEFAULT_PARAMS_PATH.read_text(encoding="utf-8"))
        cls.val_df = pd.read_csv(cfg.PROCESSED / "validation.csv")
        cls.test_df = pd.read_csv(cfg.PROCESSED / "test.csv")
        cls.saved_test_preds = pd.read_csv(cfg.REPORTS / "metrics" / "predictions.csv")

    def test_01_load_predictor_and_artifact_integrity(self):
        self.assertIsInstance(self.predictor.pipeline, Pipeline)
        self.assertEqual(list(self.predictor.pipeline.named_steps.keys()), ["prep", "model"])
        self.assertEqual(self.predictor.model_name, "Logistic Regression")
        self.assertEqual(
            self.predictor.threshold,
            float(self.best_params["threshold_optimization"]["locked_threshold"]),
        )
        self.assertEqual(list(self.predictor.features), list(cfg.FEATURES))
        self.assertEqual(len(self.predictor.features), 20)
        self.assertEqual(self.predictor.model_path.resolve(), DEFAULT_MODEL_PATH.resolve())
        self.assertEqual(self.predictor.params_path.resolve(), DEFAULT_PARAMS_PATH.resolve())

    def test_02_tampered_or_missing_artifacts_rejected(self):
        with TemporaryDirectory() as tmp:
            temp_dir = Path(tmp)
            tampered_model = temp_dir / "tampered.joblib"
            raw_bytes = bytearray(DEFAULT_MODEL_PATH.read_bytes())
            raw_bytes[-1] ^= 0xFF
            tampered_model.write_bytes(bytes(raw_bytes))

            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_predictor(model_path=tampered_model, params_path=DEFAULT_PARAMS_PATH)

            with self.assertRaises(FileNotFoundError):
                load_predictor(
                    model_path=temp_dir / "does_not_exist.joblib",
                    params_path=DEFAULT_PARAMS_PATH,
                )

            with self.assertRaises(FileNotFoundError):
                load_predictor(
                    model_path=DEFAULT_MODEL_PATH,
                    params_path=temp_dir / "does_not_exist.json",
                )

    def test_03_single_order_prediction_low_and_high_risk(self):
        demo = sample_new_orders()
        low_rec = demo.loc[demo["order_id"] == "NEW_ORDER_LOW_RISK"].iloc[0].to_dict()
        high_rec = demo.loc[demo["order_id"] == "NEW_ORDER_HIGH_RISK"].iloc[0].to_dict()

        low_out = predict_one(low_rec, predictor=self.predictor)
        high_out = predict_one(high_rec, predictor=self.predictor)

        expected_keys = {
            "order_id",
            "customer_id",
            *PREDICTION_OUTPUT_COLUMNS,
            "model_name",
        }
        for out in (low_out, high_out):
            self.assertEqual(set(out.keys()), expected_keys)
            self.assertIsInstance(out["predicted_probability"], float)
            self.assertIsInstance(out["predicted_label"], int)
            self.assertIsInstance(out["prediction_text"], str)
            self.assertIsInstance(out["threshold"], float)
            self.assertIsInstance(out["risk_level"], str)
            self.assertIsInstance(out["risk_rank"], int)
            self.assertEqual(out["model_name"], "Logistic Regression")
            self.assertAlmostEqual(out["threshold"], self.predictor.threshold, places=15)

        self.assertGreater(high_out["predicted_probability"], low_out["predicted_probability"])
        self.assertEqual(low_out["predicted_label"], 0)
        self.assertEqual(low_out["risk_level"], "Thấp")
        self.assertEqual(high_out["predicted_label"], 1)
        self.assertIn(high_out["risk_level"], {"Trung bình", "Cao"})

    def test_04_batch_prediction_reproduces_validation_metrics(self):
        result = predict_dataframe(self.val_df, predictor=self.predictor)
        self.assertEqual(len(result), len(self.val_df))

        y_true = self.val_df[cfg.TARGET].to_numpy()
        probs = result["predicted_probability"].to_numpy()
        preds = result["predicted_label"].to_numpy()
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()

        saved = self.best_params["validation_metrics_at_locked_threshold"]
        self.assertEqual(int(tn), int(saved["TN"]))
        self.assertEqual(int(fp), int(saved["FP"]))
        self.assertEqual(int(fn), int(saved["FN"]))
        self.assertEqual(int(tp), int(saved["TP"]))
        self.assertEqual(int(preds.sum()), int(saved["alert_count"]))

        self.assertAlmostEqual(average_precision_score(y_true, probs), saved["AP"], delta=1e-12)
        self.assertAlmostEqual(roc_auc_score(y_true, probs), saved["ROC_AUC"], delta=1e-12)
        self.assertAlmostEqual(accuracy_score(y_true, preds), saved["Accuracy"], delta=1e-12)
        self.assertAlmostEqual(precision_score(y_true, preds), saved["Precision"], delta=1e-12)
        self.assertAlmostEqual(recall_score(y_true, preds), saved["Recall"], delta=1e-12)
        self.assertAlmostEqual(f1_score(y_true, preds), saved["F1"], delta=1e-12)

    def test_05_batch_prediction_reproduces_exported_test_predictions(self):
        result = predict_dataframe(self.test_df, predictor=self.predictor)
        self.assertEqual(len(result), len(self.saved_test_preds))
        self.assertTrue(result["order_id"].equals(self.saved_test_preds["order_id"]))

        np.testing.assert_allclose(
            result["predicted_probability"].to_numpy(),
            self.saved_test_preds["predicted_probability"].to_numpy(),
            atol=1e-12,
            rtol=0.0,
        )
        self.assertTrue(
            np.array_equal(
                result["predicted_label"].to_numpy(),
                self.saved_test_preds["predicted_label"].to_numpy(),
            )
        )
        self.assertTrue(
            np.array_equal(
                result["risk_rank"].to_numpy(),
                self.saved_test_preds["risk_rank"].to_numpy(),
            )
        )

    def test_06_column_order_invariance_and_extra_columns_ignored(self):
        clean_df = self.val_df.iloc[:50][["order_id", "customer_id", *cfg.FEATURES]].copy()
        shuffled_cols = list(reversed(cfg.FEATURES))
        noisy_df = self.val_df.iloc[:50][["order_id", "customer_id", *shuffled_cols]].copy()
        noisy_df["order_delivered_customer_date"] = "2099-01-01 00:00:00"
        noisy_df["late_delivery"] = 1 - self.val_df.iloc[:50][cfg.TARGET].to_numpy()
        noisy_df["extra_note"] = "ignore_me"

        res_clean = predict_dataframe(clean_df, predictor=self.predictor)
        res_noisy = predict_dataframe(noisy_df, predictor=self.predictor)

        np.testing.assert_allclose(
            res_clean["predicted_probability"].to_numpy(),
            res_noisy["predicted_probability"].to_numpy(),
            atol=1e-12,
            rtol=0.0,
        )
        self.assertTrue(
            res_clean["predicted_label"].equals(res_noisy["predicted_label"])
        )

    def test_07_missing_numeric_and_unseen_or_missing_state_handled(self):
        base = self.val_df.iloc[0][cfg.FEATURES].to_dict()

        edge_num = {**base, "max_distance_km": np.nan, "total_weight_g": np.nan, "customer_state": "UNKNOWN"}
        edge_out = predict_one(edge_num, predictor=self.predictor)
        self.assertTrue(np.isfinite(edge_out["predicted_probability"]))
        self.assertTrue(0.0 <= edge_out["predicted_probability"] <= 1.0)
        self.assertIn(edge_out["predicted_label"], {0, 1})

        prob_sp = predict_one({**base, "customer_state": "SP"}, predictor=self.predictor)[
            "predicted_probability"
        ]
        for missing_state in (None, np.nan, "", "   "):
            prob_missing = predict_one(
                {**base, "customer_state": missing_state},
                predictor=self.predictor,
            )["predicted_probability"]
            self.assertAlmostEqual(prob_missing, prob_sp, places=12)

        prob_rj = predict_one({**base, "customer_state": "RJ"}, predictor=self.predictor)[
            "predicted_probability"
        ]
        prob_rj_dirty = predict_one(
            {**base, "customer_state": " rj "}, predictor=self.predictor
        )["predicted_probability"]
        self.assertAlmostEqual(prob_rj_dirty, prob_rj, places=12)

    def test_08_missing_required_features_rejected(self):
        incomplete = self.val_df.iloc[:5].drop(columns=["promised_days", "customer_state"])
        with self.assertRaises(ValueError) as ctx:
            predict_dataframe(incomplete, predictor=self.predictor)
        msg = str(ctx.exception)
        self.assertIn("promised_days", msg)
        self.assertIn("customer_state", msg)

    def test_09_empty_invalid_numeric_and_bad_types_rejected(self):
        empty_df = pd.DataFrame(columns=cfg.FEATURES)
        with self.assertRaises(ValueError):
            predict_dataframe(empty_df, predictor=self.predictor)

        bad_num = self.val_df.iloc[:3][cfg.FEATURES].copy()
        bad_num["promised_days"] = ["10", "abc", "12"]
        with self.assertRaisesRegex(ValueError, "promised_days"):
            predict_dataframe(bad_num, predictor=self.predictor)

        for inf_val in (np.inf, -np.inf):
            inf_df = self.val_df.iloc[:2][cfg.FEATURES].copy()
            inf_df.loc[inf_df.index[0], "total_freight"] = inf_val
            with self.assertRaisesRegex(ValueError, "total_freight"):
                predict_dataframe(inf_df, predictor=self.predictor)

        with self.assertRaises(TypeError):
            predict_one([1, 2, 3], predictor=self.predictor)

    def test_10_threshold_boundary_rule_and_invalid_override(self):
        row = self.val_df.iloc[:1][cfg.FEATURES].copy()
        base_prob = predict_dataframe(row, predictor=self.predictor)[
            "predicted_probability"
        ].iloc[0]

        at_boundary = predict_dataframe(row, predictor=self.predictor, threshold=base_prob)
        self.assertEqual(int(at_boundary["predicted_label"].iloc[0]), 1)

        above_boundary = predict_dataframe(
            row, predictor=self.predictor, threshold=base_prob + 1e-9
        )
        self.assertEqual(int(above_boundary["predicted_label"].iloc[0]), 0)

        for bad_thr in (0.0, 1.0, -0.2, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                predict_dataframe(row, predictor=self.predictor, threshold=bad_thr)

    def test_11_predict_csv_roundtrip_and_include_features(self):
        subset = self.val_df.iloc[:25][["order_id", *cfg.FEATURES]].copy()
        with TemporaryDirectory() as tmp:
            temp_dir = Path(tmp)
            in_csv = temp_dir / "new_orders.csv"
            out_csv = temp_dir / "preds.csv"
            subset.to_csv(in_csv, index=False, encoding="utf-8")

            returned = predict_csv(
                in_csv,
                output_path=out_csv,
                predictor=self.predictor,
                include_input_features=True,
            )
            self.assertTrue(out_csv.is_file())
            reloaded = pd.read_csv(out_csv)

        expected_cols = ["order_id", *PREDICTION_OUTPUT_COLUMNS, *cfg.FEATURES]
        self.assertEqual(list(reloaded.columns), expected_cols)
        self.assertEqual(len(reloaded), 25)
        self.assertFalse(reloaded[PREDICTION_OUTPUT_COLUMNS].isna().any().any())
        self.assertEqual(set(reloaded["risk_rank"]), set(range(1, 26)))
        self.assertTrue(
            reloaded.sort_values("risk_rank")["predicted_probability"].is_monotonic_decreasing
        )
        pd.testing.assert_frame_equal(
            returned[PREDICTION_OUTPUT_COLUMNS],
            reloaded[PREDICTION_OUTPUT_COLUMNS],
            check_dtype=False,
            atol=1e-12,
        )

    def test_12_cli_execution_demo_csv_and_json(self):
        script_path = ROOT_DIR / "scripts" / "predict.py"
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}

        demo_proc = subprocess.run(
            [sys.executable, str(script_path), "--demo"],
            cwd=str(ROOT_DIR),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(demo_proc.returncode, 0, demo_proc.stderr)
        self.assertIn("NEW_ORDER_LOW_RISK", demo_proc.stdout)
        self.assertIn("NEW_ORDER_HIGH_RISK", demo_proc.stdout)
        self.assertIn("NEW_ORDER_EDGE_CASE", demo_proc.stdout)

        with TemporaryDirectory() as tmp:
            temp_dir = Path(tmp)
            in_csv = temp_dir / "orders.csv"
            out_csv = temp_dir / "orders_pred.csv"
            sample_new_orders().to_csv(in_csv, index=False, encoding="utf-8")

            csv_proc = subprocess.run(
                [sys.executable, str(script_path), "--input", str(in_csv), "--output", str(out_csv)],
                cwd=str(ROOT_DIR),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(csv_proc.returncode, 0, csv_proc.stderr)
            self.assertTrue(out_csv.is_file())
            self.assertEqual(len(pd.read_csv(out_csv)), 3)

            in_json = temp_dir / "single_order.json"
            record = sample_new_orders().iloc[1].to_dict()
            in_json.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")

            json_proc = subprocess.run(
                [sys.executable, str(script_path), "--json", str(in_json)],
                cwd=str(ROOT_DIR),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(json_proc.returncode, 0, json_proc.stderr)
            payload = json.loads(json_proc.stdout)
            self.assertIsInstance(payload, list)
            self.assertEqual(len(payload), 1)
            self.assertEqual(payload[0]["order_id"], "NEW_ORDER_HIGH_RISK")
            self.assertEqual(payload[0]["predicted_label"], 1)

    def test_13_determinism_repeated_predictions(self):
        subset = self.val_df.iloc[:100][["order_id", "customer_id", *cfg.FEATURES]].copy()
        predictor_a = load_predictor()
        predictor_b = load_predictor()
        out_a = predict_dataframe(subset, predictor=predictor_a)
        out_b = predict_dataframe(subset, predictor=predictor_b)
        pd.testing.assert_frame_equal(out_a, out_b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
