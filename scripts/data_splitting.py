from pathlib import Path

import pandas as pd

from data_loader import load_dataset


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

INTERIM_DIR = ROOT_DIR / "data" / "interim"

DATE_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]


# ==========================================
# 2. PREPARE ORDERS
# ==========================================

def prepare_orders(df_orders):

    orders_ml = df_orders.copy()

    # Chuyển đổi kiểu dữ liệu thời gian
    for col in DATE_COLUMNS:

        orders_ml[col] = pd.to_datetime(
            orders_ml[col],
            errors="coerce"
        )

    # Chỉ giữ các đơn hàng đã giao
    orders_ml = orders_ml[
        orders_ml["order_status"] == "delivered"
    ].copy()

    # Loại các đơn hàng thiếu ngày cần thiết
    orders_ml = orders_ml.dropna(
        subset=DATE_COLUMNS
    ).copy()

    # Kiểm tra logic thời gian
    valid_time = (
        (
            orders_ml["order_approved_at"]
            >= orders_ml["order_purchase_timestamp"]
        )
        &
        (
            orders_ml["order_delivered_carrier_date"]
            >= orders_ml["order_approved_at"]
        )
        &
        (
            orders_ml["order_delivered_customer_date"]
            >= orders_ml["order_delivered_carrier_date"]
        )
    )

    orders_ml = orders_ml[
        valid_time
    ].copy()

    # Kiểm tra khóa chính
    if (
        orders_ml["order_id"].isna().any()
        or not orders_ml["order_id"].is_unique
    ):

        raise ValueError(
            "order_id must be nonmissing and unique."
        )

    return orders_ml


# ==========================================
# 3. CREATE TARGET
# ==========================================

def create_target(orders_ml):

    result = orders_ml.copy()

    # Số ngày giao hàng trễ hoặc sớm
    result["delay_days"] = (
        result["order_delivered_customer_date"]
        .dt.normalize()
        -
        result["order_estimated_delivery_date"]
        .dt.normalize()
    ).dt.days

    # Tạo biến mục tiêu
    # 0: Đúng hạn hoặc sớm
    # 1: Giao hàng trễ

    result["late_delivery"] = (
        result["delay_days"] > 0
    ).astype(int)

    return result


# ==========================================
# 4. CREATE TIME FEATURES
# ==========================================

def create_time_features(orders_ml):

    features = orders_ml[
        ["order_id", "customer_id"]
    ].copy()

    # Thời gian xác nhận đơn hàng
    features["approval_hours"] = (
        orders_ml["order_approved_at"]
        -
        orders_ml["order_purchase_timestamp"]
    ).dt.total_seconds() / 3600

    # Số ngày giao hàng dự kiến
    features["promised_days"] = (
        orders_ml["order_estimated_delivery_date"]
        .dt.normalize()
        -
        orders_ml["order_approved_at"]
        .dt.normalize()
    ).dt.days

    # Thứ trong tuần
    features["approval_dayofweek"] = (
        orders_ml["order_approved_at"]
        .dt.dayofweek
    )

    # Giờ xác nhận đơn hàng
    features["approval_hour"] = (
        orders_ml["order_approved_at"]
        .dt.hour
    )

    # Kiểm tra cuối tuần
    features["is_weekend"] = (
        features["approval_dayofweek"]
        .isin([5, 6])
        .astype(int)
    )

    return features


# ==========================================
# 5. TIME-BASED DATA SPLITTING
# ==========================================

def split_by_time(orders_ml):

    meta = orders_ml[
        [
            "order_id",
            "order_approved_at",
            "order_delivered_customer_date",
            "late_delivery"
        ]
    ].copy()

    # Sắp xếp theo thời điểm dự đoán
    meta = meta.sort_values(
        by="order_approved_at"
    ).reset_index(drop=True)

    n = len(meta)

    if n < 3:

        raise ValueError(
            "Not enough eligible orders "
            "for three splits."
        )

    # Mốc thời gian chia 70% - 15% - 15%
    train_cutoff = meta.iloc[
        int(n * 0.7)
    ]["order_approved_at"]

    val_cutoff = meta.iloc[
        int(n * 0.85)
    ]["order_approved_at"]

    if train_cutoff >= val_cutoff:

        raise ValueError(
            "Split cutoffs must be "
            "strictly increasing."
        )

    approval = meta["order_approved_at"]

    # Train
    train = meta[
        approval < train_cutoff
    ].copy()

    # Validation
    val = meta[
        (approval >= train_cutoff)
        & (approval < val_cutoff)
    ].copy()

    # Test
    test = meta[
        approval >= val_cutoff
    ].copy()

    train_before = len(train)
    val_before = len(val)

    # ======================================
    # Kiểm soát thời điểm khả dụng của nhãn
    # ======================================

    # Train phải biết nhãn trước Validation
    train = train[
        train["order_delivered_customer_date"]
        < train_cutoff
    ].copy()

    # Validation phải biết nhãn trước Test
    val = val[
        val["order_delivered_customer_date"]
        < val_cutoff
    ].copy()

    splits = {
        "train": train,
        "validation": val,
        "test": test
    }

    # Kiểm tra tập dữ liệu rỗng
    if any(
        df.empty
        for df in splits.values()
    ):

        raise ValueError(
            "A split is empty "
            "after time/label filtering."
        )

    # Tạo bảng phân chia
    assignments = pd.concat(
        [
            df[["order_id"]].assign(
                split=name
            )
            for name, df in splits.items()
        ],
        ignore_index=True
    )

    # Không cho phép trùng order_id
    # giữa các tập dữ liệu
    if not assignments["order_id"].is_unique:

        raise ValueError(
            "Overlapping order IDs "
            "between splits."
        )

    # Thống kê kết quả
    print("Validation cutoff:", train_cutoff)
    print("Test cutoff:", val_cutoff)

    print(
        "Purged Train:",
        train_before - len(train)
    )

    print(
        "Purged Validation:",
        val_before - len(val)
    )

    summary = (
        assignments["split"]
        .value_counts()
        .reindex(splits.keys())
        .rename("total_orders")
        .to_frame()
    )

    summary["percent"] = (
        summary["total_orders"]
        / len(assignments) * 100
    ).round(3)

    print(summary.to_string())

    # Chỉ thống kê nhãn Train và Validation
    for name in ("train", "validation"):

        print(
            name,
            "class counts:",
            splits[name]["late_delivery"]
            .value_counts()
            .to_dict()
        )

    return assignments


# ==========================================
# 6. BUILD ORDER BASE
# ==========================================

def build_order_base(orders_ml):

    features = create_time_features(
        orders_ml
    )

    order_base = features.merge(
        orders_ml[
            ["order_id", "late_delivery"]
        ],
        on="order_id",
        how="inner",
        validate="one_to_one"
    )

    return order_base


# ==========================================
# 7. MAIN FUNCTION
# ==========================================

def main():

    # Đọc dữ liệu Orders
    df_orders = load_dataset("orders")

    # Chuẩn bị dữ liệu và tạo Target
    orders_ml = prepare_orders(df_orders)

    orders_ml = create_target(orders_ml)

    print(
        "Original orders:",
        len(df_orders)
    )

    print(
        "Eligible orders:",
        len(orders_ml)
    )

    print(
        "Excluded orders:",
        len(df_orders) - len(orders_ml)
    )

    # Chia tập dữ liệu
    assignments = split_by_time(
        orders_ml
    )

    # Xây dựng dữ liệu nền tảng
    order_base = build_order_base(
        orders_ml
    )

    # Kiểm tra order_id trong split
    if not assignments["order_id"].isin(
        order_base["order_id"]
    ).all():

        raise ValueError(
            "Split contains unknown order IDs."
        )

    # Tạo thư mục đầu ra
    INTERIM_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Lưu kết quả
    assignments.to_csv(
        INTERIM_DIR / "split_assignments.csv",
        index=False
    )

    order_base.to_csv(
        INTERIM_DIR / "order_base.csv",
        index=False
    )

    print(
        "Saved:",
        INTERIM_DIR / "split_assignments.csv",
        len(assignments)
    )

    print(
        "Saved:",
        INTERIM_DIR / "order_base.csv",
        len(order_base)
    )

    print("DATA SPLITTING SUCCESS")


if __name__ == "__main__":

    main()