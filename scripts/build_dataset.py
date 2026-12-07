"""
Tổng hợp Dataset phục vụ dự đoán giao hàng trễ.

- Kết hợp các nhóm đặc trưng.
- Kiểm tra cấu trúc dữ liệu.
- Kết hợp kết quả chia tập theo thời gian.
- Xuất Train, Validation và Test.
"""

from pathlib import Path

import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

INTERIM_DIR = ROOT_DIR / "data" / "interim"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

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
# 2. LOAD DATASETS
# ==========================================

def load_datasets():

    names = [
        "order_base",
        "order_item_features",
        "order_geo_features",
        "order_payment_features",
        "split_assignments"
    ]

    datasets = {}

    for name in names:

        path = INTERIM_DIR / f"{name}.csv"

        df = pd.read_csv(path)

        datasets[name] = df

        print(
            f"{name:25} | "
            f"Rows: {len(df):,} | "
            f"Columns: {len(df.columns)}"
        )

    return datasets


# ==========================================
# 3. VALIDATE INPUT DATASETS
# ==========================================

def validate_inputs(datasets):

    for name, df in datasets.items():

        assert not df.empty, (
            f"{name}: Empty dataset"
        )

        assert "order_id" in df.columns, (
            f"{name}: Missing order_id column"
        )

        assert df["order_id"].notna().all(), (
            f"{name}: Missing order_id"
        )

        assert df["order_id"].is_unique, (
            f"{name}: Duplicate order_id"
        )

    order_base = datasets["order_base"]

    assignments = datasets["split_assignments"]

    # Kiểm tra Target
    assert order_base[TARGET].isin([0, 1]).all()

    # Kiểm tra tên các tập dữ liệu
    assert set(assignments["split"]) == set(
        SPLIT_NAMES
    )

    # Kiểm tra các đơn hàng đã được chia tập
    assert assignments["order_id"].isin(
        order_base["order_id"]
    ).all()

    print("Input validation successful.")


# ==========================================
# 4. BUILD ORDER FEATURES
# ==========================================

def build_order_features(datasets):

    order_base = datasets["order_base"]

    df_ml = order_base.copy()

    feature_tables = [
        "order_item_features",
        "order_geo_features",
        "order_payment_features"
    ]

    for name in feature_tables:

        rows_before = len(df_ml)

        df_ml = df_ml.merge(
            datasets[name],
            on="order_id",
            how="left",
            validate="one_to_one"
        )

        # LEFT JOIN không được làm thay đổi số dòng
        assert len(df_ml) == rows_before

        print(
            f"Joined {name}: "
            f"{df_ml.shape}"
        )

    assert df_ml["order_id"].is_unique

    # Tách Target khỏi bảng đặc trưng
    order_features = df_ml.drop(
        columns=[TARGET]
    )

    feature_columns = [
        col for col in order_features.columns
        if col not in ID_COLUMNS
    ]

    # Kiểm tra đủ 20 đặc trưng
    assert len(feature_columns) == 20

    assert set(feature_columns) == set(
        EXPECTED_FEATURES
    )

    assert TARGET not in order_features.columns

    print(
        "Order features:",
        order_features.shape
    )

    return df_ml, order_features


# ==========================================
# 5. BUILD MACHINE LEARNING DATASET
# ==========================================

def build_ml_dataset(
    df_ml,
    split_assignments
):

    df_ml = df_ml.merge(
        split_assignments[
            ["order_id", "split"]
        ],
        on="order_id",
        how="inner",
        validate="one_to_one"
    )

    # Chỉ giữ đơn hàng đã được phân tập hợp lệ
    assert len(df_ml) == len(
        split_assignments
    )

    assert df_ml["order_id"].is_unique

    assert df_ml["split"].notna().all()

    assert df_ml[TARGET].isin([0, 1]).all()

    # 20 features + 2 IDs + target + split
    assert len(df_ml.columns) == 24

    print(
        "ML dataset:",
        df_ml.shape
    )

    return df_ml


# ==========================================
# 6. SPLIT DATASETS
# ==========================================

def create_splits(df_ml):

    splits = {}

    for name in SPLIT_NAMES:

        splits[name] = df_ml[
            df_ml["split"] == name
        ].copy()

    return splits


# ==========================================
# 7. VALIDATE FINAL DATASETS
# ==========================================

def validate_splits(df_ml, splits):

    train = splits["train"]

    validation = splits["validation"]

    test = splits["test"]

    # Kiểm tra tổng số dòng
    assert (
        len(train)
        + len(validation)
        + len(test)
        == len(df_ml)
    )

    # Kiểm tra từng tập dữ liệu
    for name, df in splits.items():

        assert not df.empty

        assert df["order_id"].notna().all()

        assert df["order_id"].is_unique

        assert df[TARGET].isin([0, 1]).all()

        assert df["split"].eq(name).all()

        assert list(df.columns) == list(
            df_ml.columns
        )

    # Kiểm tra trùng lặp giữa các tập
    train_ids = set(train["order_id"])

    val_ids = set(validation["order_id"])

    test_ids = set(test["order_id"])

    assert not (train_ids & val_ids)

    assert not (train_ids & test_ids)

    assert not (val_ids & test_ids)

    assert (
        train_ids | val_ids | test_ids
    ) == set(df_ml["order_id"])

    print("Split validation successful.")

    print("No overlapping order IDs.")


# ==========================================
# 8. PRINT DATASET SUMMARY
# ==========================================

def print_summary(df_ml, splits):

    print("\n" + "=" * 50)

    print("DATASET SUMMARY")

    print("=" * 50)

    print(f"Total orders: {len(df_ml):,}")

    print("Number of features: 20")

    print(
        f"Total columns: "
        f"{len(df_ml.columns)}"
    )

    print("-" * 50)

    for name, df in splits.items():

        percent = len(df) / len(df_ml) * 100

        print(
            f"{name:12} | "
            f"Rows: {len(df):,} | "
            f"Columns: {len(df.columns)} | "
            f"{percent:.2f}%"
        )

    # Chỉ thống kê phân phối Target trên Train
    train = splits["train"]

    print("\nTrain target distribution:")

    print(
        train[TARGET]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(
        f"\nTrain late delivery rate: "
        f"{train[TARGET].mean() * 100:.2f}%"
    )

    # Chỉ phân tích dữ liệu thiếu trên Train
    print("\nTrain missing values:")

    missing = train.isna().sum()

    print(
        missing[missing > 0].to_string()
    )


# ==========================================
# 9. SAVE DATASETS
# ==========================================

def save_datasets(
    order_features,
    df_ml,
    splits
):

    INTERIM_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Lưu bảng đặc trưng tổng hợp
    path = INTERIM_DIR / "order_features.csv"

    order_features.to_csv(
        path,
        index=False
    )

    print(f"Saved: {path}")

    # Lưu Dataset tổng hợp
    path = PROCESSED_DIR / "ml_dataset.csv"

    df_ml.to_csv(
        path,
        index=False
    )

    print(f"Saved: {path}")

    # Lưu từng tập dữ liệu
    for name, df in splits.items():

        path = PROCESSED_DIR / f"{name}.csv"

        df.to_csv(
            path,
            index=False
        )

        print(f"Saved: {path}")


# ==========================================
# 10. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 50)

    print("BUILD MACHINE LEARNING DATASET")

    print("=" * 50)

    # Đọc dữ liệu
    datasets = load_datasets()

    # Kiểm tra dữ liệu đầu vào
    validate_inputs(datasets)

    # Kết hợp các nhóm đặc trưng
    df_ml, order_features = (
        build_order_features(datasets)
    )

    # Kết hợp kết quả chia tập
    df_ml = build_ml_dataset(
        df_ml,
        datasets["split_assignments"]
    )

    # Tạo Train, Validation và Test
    splits = create_splits(df_ml)

    # Kiểm tra các tập dữ liệu
    validate_splits(df_ml, splits)

    # In thống kê
    print_summary(df_ml, splits)

    # Lưu dữ liệu
    save_datasets(
        order_features,
        df_ml,
        splits
    )

    print("=" * 50)

    print("BUILD DATASET SUCCESS")

    print("=" * 50)


if __name__ == "__main__":

    main()