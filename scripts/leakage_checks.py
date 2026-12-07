"""
Kiểm tra Data Leakage cho dự án Olist.

- Kiểm tra các đặc trưng đầu vào.
- Kiểm tra thông tin tương lai.
- Kiểm tra trùng lặp giữa các tập.
- Kiểm tra thứ tự thời gian.
- Kiểm tra thời điểm khả dụng của nhãn.
- Ghi nhận các giả định về nguồn dữ liệu.
"""

from pathlib import Path

import pandas as pd

from data_loader import load_dataset

from build_dataset import EXPECTED_FEATURES


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

INTERIM_DIR = ROOT_DIR / "data" / "interim"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

REPORT_DIR = ROOT_DIR / "reports" / "data_quality"

TARGET = "late_delivery"

PREDICTION_TIME = "order_approved_at"

LABEL_TIME = "order_delivered_customer_date"

SPLIT_NAMES = [
    "train",
    "validation",
    "test"
]

EXCLUDED_COLUMNS = [
    "order_id",
    "customer_id",
    TARGET,
    "split"
]

FORBIDDEN_FEATURES = [
    "order_delivered_customer_date",
    "order_delivered_carrier_date",
    "order_status",
    "shipping_limit_date",
    "review_score",
    "review_comment_title",
    "review_comment_message",
    "review_creation_date",
    "review_answer_timestamp",
    "delay_days",
    "delivery_days",
    "actual_delivery_days",
    "late_delivery"
]


# ==========================================
# 2. LOAD DATASETS
# ==========================================

def load_inputs():

    datasets = {
        name: pd.read_csv(
            PROCESSED_DIR / f"{name}.csv"
        )
        for name in SPLIT_NAMES
    }

    orders = load_dataset("orders")

    order_base = pd.read_csv(
        INTERIM_DIR / "order_base.csv"
    )

    assignments = pd.read_csv(
        INTERIM_DIR / "split_assignments.csv"
    )

    dictionary = pd.read_csv(
        PROCESSED_DIR / "data_dictionary.csv"
    )

    date_columns = [
        PREDICTION_TIME,
        LABEL_TIME,
        "order_estimated_delivery_date"
    ]

    for col in date_columns:

        orders[col] = pd.to_datetime(
            orders[col],
            errors="coerce"
        )

    return (
        datasets,
        orders,
        order_base,
        assignments,
        dictionary
    )


# ==========================================
# 3. RECORD CHECK RESULTS
# ==========================================

def add_check(results, name, passed, detail):

    status = "PASS" if passed else "FAIL"

    results.append({
        "check_name": name,
        "status": status,
        "detail": detail
    })

    print(f"[{status}] {name}")


def add_assumption(results, name, detail):

    results.append({
        "check_name": name,
        "status": "ASSUMPTION",
        "detail": detail
    })

    print(f"[ASSUMPTION] {name}")


# ==========================================
# 4. CHECK INPUT FEATURES
# ==========================================

def check_features(datasets, dictionary, results):

    dictionary_features = set(
        dictionary.loc[
            dictionary["role"] == "Feature",
            "column_name"
        ]
    )

    for name, df in datasets.items():

        feature_columns = [
            col for col in df.columns
            if col not in EXCLUDED_COLUMNS
        ]

        features = set(feature_columns)

        forbidden = features.intersection(
            FORBIDDEN_FEATURES
        )

        add_check(
            results,
            f"{name}_feature_count",
            len(feature_columns) == 20,
            f"Feature count: {len(feature_columns)}"
        )

        add_check(
            results,
            f"{name}_expected_features",
            features == set(EXPECTED_FEATURES),
            "Features match expected feature list"
        )

        add_check(
            results,
            f"{name}_forbidden_features",
            not forbidden,
            f"Forbidden features: {sorted(forbidden)}"
        )

        add_check(
            results,
            f"{name}_excluded_columns",
            not features.intersection(
                EXCLUDED_COLUMNS
            ),
            "ID, target and split excluded from X"
        )

        add_check(
            results,
            f"{name}_dictionary_match",
            features == dictionary_features,
            "Features match Data Dictionary"
        )


# ==========================================
# 5. CHECK OVERLAPPING ORDERS
# ==========================================

def check_overlapping_orders(
    datasets,
    assignments,
    results
):

    ids = {
        name: set(df["order_id"])
        for name, df in datasets.items()
    }

    pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test")
    ]

    for first, second in pairs:

        overlap = ids[first] & ids[second]

        add_check(
            results,
            f"{first}_{second}_overlap",
            len(overlap) == 0,
            f"Overlapping orders: {len(overlap)}"
        )

    for name, df in datasets.items():

        expected_ids = set(
            assignments.loc[
                assignments["split"] == name,
                "order_id"
            ]
        )

        valid = (
            df["order_id"].notna().all()
            and df["order_id"].is_unique
            and ids[name] == expected_ids
            and df["split"].eq(name).all()
        )

        add_check(
            results,
            f"{name}_split_assignment",
            valid,
            "Order IDs match split_assignments.csv"
        )


# ==========================================
# 6. CHECK TARGET
# ==========================================

def check_target(datasets, orders, results):

    for name, df in datasets.items():

        merged = df[
            ["order_id", TARGET]
        ].merge(
            orders[
                [
                    "order_id",
                    LABEL_TIME,
                    "order_estimated_delivery_date"
                ]
            ],
            on="order_id",
            how="left",
            validate="one_to_one"
        )

        actual = merged[LABEL_TIME]

        estimated = merged[
            "order_estimated_delivery_date"
        ]

        expected_target = (
            actual.dt.normalize()
            > estimated.dt.normalize()
        ).astype(int)

        valid = (
            actual.notna().all()
            and estimated.notna().all()
            and merged[TARGET].isin([0, 1]).all()
            and merged[TARGET].eq(
                expected_target
            ).all()
        )

        add_check(
            results,
            f"{name}_target_correctness",
            valid,
            "Target matches actual and estimated dates"
        )


# ==========================================
# 7. CHECK TEMPORAL LEAKAGE
# ==========================================

def check_temporal_leakage(
    datasets,
    orders,
    order_base,
    results
):

    # Khôi phục các mốc chia tập ban đầu
    eligible_orders = order_base[
        ["order_id"]
    ].merge(
        orders[
            [
                "order_id",
                PREDICTION_TIME,
                LABEL_TIME
            ]
        ],
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    eligible_orders = eligible_orders.sort_values(
        PREDICTION_TIME
    ).reset_index(drop=True)

    n = len(eligible_orders)

    train_cutoff = eligible_orders.iloc[
        int(n * 0.70)
    ][PREDICTION_TIME]

    validation_cutoff = eligible_orders.iloc[
        int(n * 0.85)
    ][PREDICTION_TIME]

    add_check(
        results,
        "valid_time_cutoffs",
        (
            eligible_orders[PREDICTION_TIME]
            .notna().all()
            and train_cutoff < validation_cutoff
        ),
        (
            f"Validation starts: {train_cutoff}; "
            f"Test starts: {validation_cutoff}"
        )
    )

    time_data = {}

    for name, df in datasets.items():

        time_data[name] = df[
            ["order_id"]
        ].merge(
            orders[
                [
                    "order_id",
                    PREDICTION_TIME,
                    LABEL_TIME
                ]
            ],
            on="order_id",
            how="left",
            validate="one_to_one"
        )

        current = time_data[name]

        valid_dates = (
            current[PREDICTION_TIME].notna().all()
            and current[LABEL_TIME].notna().all()
            and (
                current[LABEL_TIME]
                >= current[PREDICTION_TIME]
            ).all()
        )

        add_check(
            results,
            f"{name}_valid_timestamps",
            valid_dates,
            "Delivery timestamp >= prediction timestamp"
        )

    train = time_data["train"]

    validation = time_data["validation"]

    test = time_data["test"]

    # Kiểm tra vị trí theo thời gian
    add_check(
        results,
        "train_time_range",
        (
            train[PREDICTION_TIME]
            < train_cutoff
        ).all(),
        f"Train approval < {train_cutoff}"
    )

    add_check(
        results,
        "validation_time_range",
        (
            (
                validation[PREDICTION_TIME]
                >= train_cutoff
            )
            &
            (
                validation[PREDICTION_TIME]
                < validation_cutoff
            )
        ).all(),
        "Validation is between two cutoffs"
    )

    add_check(
        results,
        "test_time_range",
        (
            test[PREDICTION_TIME]
            >= validation_cutoff
        ).all(),
        f"Test approval >= {validation_cutoff}"
    )

    # Kiểm tra thời điểm khả dụng của nhãn
    add_check(
        results,
        "train_label_availability",
        (
            train[LABEL_TIME]
            < train_cutoff
        ).all(),
        "All train labels known before validation"
    )

    add_check(
        results,
        "validation_label_availability",
        (
            validation[LABEL_TIME]
            < validation_cutoff
        ).all(),
        "All validation labels known before test"
    )

    print("\nTemporal boundaries:")

    print("Validation cutoff:", train_cutoff)

    print("Test cutoff:", validation_cutoff)


# ==========================================
# 8. FEATURE AVAILABILITY ASSUMPTIONS
# ==========================================

def check_feature_availability(results):

    add_assumption(
        results,
        "item_features_availability",
        (
            "Order items, product IDs, seller IDs, "
            "prices and freight values are assumed "
            "known at order approval. The dataset "
            "does not provide complete historical "
            "timestamps to verify this."
        )
    )

    add_assumption(
        results,
        "product_features_availability",
        (
            "Product weight and dimensions are "
            "treated as information known at "
            "order approval."
        )
    )

    add_assumption(
        results,
        "geolocation_features_availability",
        (
            "Customer and seller locations and "
            "ZIP coordinates are treated as static "
            "reference information. Historical "
            "availability cannot be fully verified."
        )
    )

    add_assumption(
        results,
        "payment_features_availability",
        (
            "Payment amounts, payment types and "
            "installments are assumed known at "
            "order approval. Payment timestamps "
            "are unavailable for verification."
        )
    )

    add_assumption(
        results,
        "estimated_delivery_availability",
        (
            "The estimated delivery date is assumed "
            "available at approval and not revised "
            "using future delivery information."
        )
    )


# ==========================================
# 9. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 50)
    print("DATA LEAKAGE CHECKS")
    print("=" * 50)

    (
        datasets,
        orders,
        order_base,
        assignments,
        dictionary
    ) = load_inputs()

    results = []

    check_features(
        datasets,
        dictionary,
        results
    )

    check_overlapping_orders(
        datasets,
        assignments,
        results
    )

    check_target(
        datasets,
        orders,
        results
    )

    check_temporal_leakage(
        datasets,
        orders,
        order_base,
        results
    )

    check_feature_availability(results)

    report = pd.DataFrame(results)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        REPORT_DIR / "leakage_checks.csv"
    )

    report.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    passed = report["status"].eq("PASS").sum()

    failed = report["status"].eq("FAIL").sum()

    assumptions = report[
        "status"
    ].eq("ASSUMPTION").sum()

    print("\n" + "=" * 50)
    print("LEAKAGE CHECK SUMMARY")
    print("=" * 50)

    print(f"Total checks: {len(report)}")

    print(f"Passed: {passed}")

    print(f"Failed: {failed}")

    print(f"Assumptions: {assumptions}")

    print(f"Saved: {output_path}")

    print("=" * 50)

    if failed == 0:

        print("DATA LEAKAGE CHECKS SUCCESS")
        print("Feature availability assumptions remain.")

    else:

        print("DATA LEAKAGE CHECKS FAILED")

        raise ValueError(
            "One or more leakage checks failed."
        )

    print("=" * 50)


if __name__ == "__main__":

    main()