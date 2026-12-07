"""
Kiểm thử tổng thể Dataset Olist.

Kiểm tra:
- Sự tồn tại của các sản phẩm.
- Cấu trúc Dataset.
- Tính duy nhất của order_id.
- Tính hợp lệ của Target.
- Tính nhất quán giữa các tập dữ liệu.
- Tính hợp lệ của Features.
- Data Dictionary.
- Báo cáo Data Leakage.
"""

from pathlib import Path

import unittest

import pandas as pd
import numpy as np


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

INTERIM_DIR = ROOT_DIR / "data" / "interim"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

REPORT_DIR = ROOT_DIR / "reports" / "data_quality"

TARGET = "late_delivery"

ID_COLUMNS = [
    "order_id",
    "customer_id"
]

SPLIT_NAMES = [
    "train",
    "validation",
    "test"
]

EXCLUDED_COLUMNS = ID_COLUMNS + [
    TARGET,
    "split"
]

EXPECTED_FEATURES = [
    "approval_hours",
    "promised_days",
    "approval_dayofweek",
    "approval_hour",
    "is_weekend",
    "total_items",
    "unique_products",
    "total_price",
    "total_freight",
    "total_weight_g",
    "total_volume_cm3",
    "total_sellers",
    "customer_state",
    "max_distance_km",
    "mean_distance_km",
    "same_state_ratio",
    "total_payment",
    "payment_count",
    "payment_type_count",
    "max_installments"
]


# ==========================================
# 2. TEST DATA CLASS
# ==========================================

class TestOlistDataset(unittest.TestCase):

    # --------------------------------------
    # 2.1. Load data before testing
    # --------------------------------------

    @classmethod
    def setUpClass(cls):

        cls.train = pd.read_csv(
            PROCESSED_DIR / "train.csv"
        )

        cls.validation = pd.read_csv(
            PROCESSED_DIR / "validation.csv"
        )

        cls.test = pd.read_csv(
            PROCESSED_DIR / "test.csv"
        )

        cls.ml_dataset = pd.read_csv(
            PROCESSED_DIR / "ml_dataset.csv"
        )

        cls.order_features = pd.read_csv(
            INTERIM_DIR / "order_features.csv"
        )

        cls.order_base = pd.read_csv(
            INTERIM_DIR / "order_base.csv"
        )

        cls.assignments = pd.read_csv(
            INTERIM_DIR / "split_assignments.csv"
        )

        cls.dictionary = pd.read_csv(
            PROCESSED_DIR / "data_dictionary.csv"
        )

        cls.leakage_report = pd.read_csv(
            REPORT_DIR / "leakage_checks.csv"
        )

        cls.datasets = {
            "train": cls.train,
            "validation": cls.validation,
            "test": cls.test
        }


    # ======================================
    # TEST 01: REQUIRED FILES
    # ======================================

    def test_01_required_files(self):

        required_files = [

            INTERIM_DIR / "order_base.csv",

            INTERIM_DIR / "split_assignments.csv",

            INTERIM_DIR / "order_item_features.csv",

            INTERIM_DIR / "order_geo_features.csv",

            INTERIM_DIR / "order_payment_features.csv",

            INTERIM_DIR / "order_features.csv",

            PROCESSED_DIR / "ml_dataset.csv",

            PROCESSED_DIR / "train.csv",

            PROCESSED_DIR / "validation.csv",

            PROCESSED_DIR / "test.csv",

            PROCESSED_DIR / "data_dictionary.csv",

            REPORT_DIR / "leakage_checks.csv"

        ]

        for path in required_files:

            with self.subTest(file=path.name):

                self.assertTrue(
                    path.is_file(),
                    f"Missing file: {path}"
                )

                self.assertGreater(
                    path.stat().st_size,
                    0,
                    f"Empty file: {path}"
                )


    # ======================================
    # TEST 02: DATASET STRUCTURE
    # ======================================

    def test_02_dataset_structure(self):

        expected_columns = set(
            EXPECTED_FEATURES
            + EXCLUDED_COLUMNS
        )

        for name, df in self.datasets.items():

            with self.subTest(dataset=name):

                self.assertGreater(
                    len(df),
                    0
                )

                self.assertEqual(
                    len(df.columns),
                    24
                )

                self.assertEqual(
                    set(df.columns),
                    expected_columns
                )

                self.assertEqual(
                    list(df.columns),
                    list(self.ml_dataset.columns)
                )

                feature_columns = [
                    col for col in df.columns
                    if col not in EXCLUDED_COLUMNS
                ]

                self.assertEqual(
                    len(feature_columns),
                    20
                )


    # ======================================
    # TEST 03: UNIQUE ORDER ID
    # ======================================

    def test_03_unique_order_id(self):

        datasets = {
            **self.datasets,
            "ml_dataset": self.ml_dataset,
            "order_features": self.order_features,
            "order_base": self.order_base,
            "assignments": self.assignments
        }

        for name, df in datasets.items():

            with self.subTest(dataset=name):

                self.assertTrue(
                    df["order_id"].notna().all()
                )

                self.assertTrue(
                    df["order_id"].is_unique
                )


    # ======================================
    # TEST 04: TARGET VALIDITY
    # ======================================

    def test_04_target_validity(self):

        for name, df in self.datasets.items():

            with self.subTest(dataset=name):

                self.assertTrue(
                    df[TARGET].notna().all()
                )

                self.assertTrue(
                    df[TARGET].isin([0, 1]).all()
                )

                expected = df[
                    ["order_id", TARGET]
                ].merge(
                    self.order_base[
                        ["order_id", TARGET]
                    ],
                    on="order_id",
                    how="left",
                    suffixes=("", "_base"),
                    validate="one_to_one"
                )

                self.assertTrue(
                    expected[TARGET].eq(
                        expected[f"{TARGET}_base"]
                    ).all()
                )

        # Train phải có đủ hai lớp
        self.assertEqual(
            set(self.train[TARGET].unique()),
            {0, 1}
        )


    # ======================================
    # TEST 05: NO OVERLAPPING ORDERS
    # ======================================

    def test_05_no_overlapping_orders(self):

        train_ids = set(
            self.train["order_id"]
        )

        val_ids = set(
            self.validation["order_id"]
        )

        test_ids = set(
            self.test["order_id"]
        )

        self.assertFalse(
            train_ids & val_ids
        )

        self.assertFalse(
            train_ids & test_ids
        )

        self.assertFalse(
            val_ids & test_ids
        )


    # ======================================
    # TEST 06: SPLIT CONSISTENCY
    # ======================================

    def test_06_split_consistency(self):

        total_rows = (
            len(self.train)
            + len(self.validation)
            + len(self.test)
        )

        self.assertEqual(
            total_rows,
            len(self.ml_dataset)
        )

        self.assertEqual(
            total_rows,
            len(self.assignments)
        )

        self.assertEqual(
            set(self.assignments["split"]),
            set(SPLIT_NAMES)
        )

        for name, df in self.datasets.items():

            with self.subTest(dataset=name):

                expected_ids = set(
                    self.assignments.loc[
                        self.assignments["split"] == name,
                        "order_id"
                    ]
                )

                self.assertEqual(
                    set(df["order_id"]),
                    expected_ids
                )

                self.assertTrue(
                    df["split"].eq(name).all()
                )

        combined = pd.concat(
            [
                self.train,
                self.validation,
                self.test
            ],
            ignore_index=True
        )

        combined = combined.sort_values(
            "order_id"
        ).reset_index(drop=True)

        expected = self.ml_dataset.sort_values(
            "order_id"
        ).reset_index(drop=True)

        # Kiểm tra cả giá trị, không chỉ số dòng
        pd.testing.assert_frame_equal(
            combined,
            expected,
            check_dtype=False
        )


    # ======================================
    # TEST 07: ORDER FEATURES CONSISTENCY
    # ======================================

    def test_07_order_features_consistency(self):

        expected_columns = (
            EXPECTED_FEATURES + ID_COLUMNS
        )

        self.assertEqual(
            len(self.order_features.columns),
            22
        )

        self.assertEqual(
            set(self.order_features.columns),
            set(expected_columns)
        )

        self.assertNotIn(
            TARGET,
            self.order_features.columns
        )

        self.assertNotIn(
            "split",
            self.order_features.columns
        )

        self.assertEqual(
            set(self.order_features["order_id"]),
            set(self.order_base["order_id"])
        )

        actual = self.ml_dataset.set_index(
            "order_id"
        )

        reference = self.order_features.set_index(
            "order_id"
        )

        columns = reference.columns.tolist()

        pd.testing.assert_frame_equal(

            actual[columns].sort_index(),

            reference.loc[
                actual.index,
                columns
            ].sort_index(),

            check_dtype=False
        )


    # ======================================
    # TEST 08: FEATURE VALIDITY
    # ======================================

    def test_08_feature_validity(self):

        nonnegative_columns = [
            "approval_hours",
            "total_items",
            "unique_products",
            "total_price",
            "total_freight",
            "total_weight_g",
            "total_volume_cm3",
            "total_sellers",
            "max_distance_km",
            "mean_distance_km",
            "total_payment",
            "payment_count",
            "payment_type_count",
            "max_installments"
        ]

        for name, df in self.datasets.items():

            with self.subTest(dataset=name):

                # Không được có giá trị âm
                for col in nonnegative_columns:

                    self.assertTrue(
                        df[col].dropna().ge(0).all(),
                        f"{name}: Invalid {col}"
                    )

                # Kiểm tra thứ trong tuần
                self.assertTrue(
                    df["approval_dayofweek"]
                    .dropna()
                    .between(0, 6)
                    .all()
                )

                # Kiểm tra giờ xác nhận
                self.assertTrue(
                    df["approval_hour"]
                    .dropna()
                    .between(0, 23)
                    .all()
                )

                # Kiểm tra biến nhị phân
                self.assertTrue(
                    df["is_weekend"]
                    .dropna()
                    .isin([0, 1])
                    .all()
                )

                # Kiểm tra tỷ lệ cùng bang
                self.assertTrue(
                    df["same_state_ratio"]
                    .dropna()
                    .between(0, 1)
                    .all()
                )

                # Kiểm tra khoảng cách
                distances = df[
                    [
                        "max_distance_km",
                        "mean_distance_km"
                    ]
                ].dropna()

                maximum = distances["max_distance_km"]

                mean = distances["mean_distance_km"]

                valid_distances = (
                    (maximum >= mean)
                    | np.isclose(
                        maximum,
                        mean,
                        rtol=0,
                        atol=1e-8
                    )
                )

                self.assertTrue(
                    valid_distances.all()
                )

                # Không cho phép vô cùng
                # Nhưng vẫn cho phép NaN
                numeric_columns = [
                    col for col in EXPECTED_FEATURES
                    if col != "customer_state"
                ]

                numeric_data = df[
                    numeric_columns
                ].to_numpy(dtype=float)

                self.assertFalse(
                    np.isinf(numeric_data).any()
                )


    # ======================================
    # TEST 09: DATA DICTIONARY
    # ======================================

    def test_09_data_dictionary(self):

        dictionary = self.dictionary

        self.assertEqual(
            len(dictionary),
            24
        )

        self.assertTrue(
            dictionary["column_name"].is_unique
        )

        self.assertEqual(
            dictionary["column_name"].tolist(),
            self.train.columns.tolist()
        )

        actual_features = set(
            dictionary.loc[
                dictionary["role"] == "Feature",
                "column_name"
            ]
        )

        self.assertEqual(
            actual_features,
            set(EXPECTED_FEATURES)
        )

        self.assertEqual(
            (dictionary["role"] == "ID").sum(),
            2
        )

        self.assertEqual(
            (dictionary["role"] == "Target").sum(),
            1
        )

        self.assertEqual(
            (dictionary["role"] == "Metadata").sum(),
            1
        )

        training_columns = set(
            dictionary.loc[
                dictionary["used_for_training"] == True,
                "column_name"
            ]
        )

        self.assertEqual(
            training_columns,
            set(EXPECTED_FEATURES)
        )


    # ======================================
    # TEST 10: LEAKAGE REPORT
    # ======================================

    def test_10_leakage_report(self):

        report = self.leakage_report

        self.assertGreater(
            len(report),
            0
        )

        self.assertTrue(
            report["check_name"].is_unique
        )

        self.assertTrue(
            report["status"].isin(
                ["PASS", "FAIL", "ASSUMPTION"]
            ).all()
        )

        failed = report[
            report["status"] == "FAIL"
        ]

        self.assertEqual(
            len(failed),
            0,
            failed.to_string(index=False)
        )

        required_checks = [
            "valid_time_cutoffs",
            "train_time_range",
            "validation_time_range",
            "test_time_range",
            "train_label_availability",
            "validation_label_availability",
            "train_validation_overlap",
            "train_test_overlap",
            "validation_test_overlap"
        ]

        passed_checks = set(
            report.loc[
                report["status"] == "PASS",
                "check_name"
            ]
        )

        self.assertTrue(
            set(required_checks).issubset(
                passed_checks
            )
        )


# ==========================================
# 3. RUN ALL TESTS
# ==========================================

if __name__ == "__main__":

    unittest.main(
        verbosity=2
    )