"""
Tạo Data Dictionary cho Dataset Olist.

Mô tả ý nghĩa, nguồn gốc, kiểu dữ liệu,
đơn vị và vai trò của từng cột.
"""

from pathlib import Path

import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

OUTPUT_PATH = PROCESSED_DIR / "data_dictionary.csv"


# ==========================================
# 2. DATA DICTIONARY
# ==========================================

COLUMN_INFO = [

    # --------------------------------------
    # 2.1. IDENTIFIERS
    # --------------------------------------

    (
        "order_id",
        "ID",
        "String",
        "Orders",
        "-",
        "Mã định danh duy nhất của đơn hàng"
    ),

    (
        "customer_id",
        "ID",
        "String",
        "Orders",
        "-",
        "Mã định danh khách hàng của đơn hàng"
    ),

    # --------------------------------------
    # 2.2. TIME FEATURES
    # --------------------------------------

    (
        "approval_hours",
        "Feature",
        "Numeric",
        "Orders",
        "Hour",
        "Thời gian từ lúc đặt hàng đến lúc xác nhận"
    ),

    (
        "promised_days",
        "Feature",
        "Numeric",
        "Orders",
        "Day",
        "Số ngày từ ngày xác nhận đến ngày giao dự kiến"
    ),

    (
        "approval_dayofweek",
        "Feature",
        "Integer",
        "Orders",
        "0-6",
        "Thứ xác nhận đơn hàng, 0 là thứ Hai"
    ),

    (
        "approval_hour",
        "Feature",
        "Integer",
        "Orders",
        "0-23",
        "Giờ xác nhận đơn hàng"
    ),

    (
        "is_weekend",
        "Feature",
        "Binary",
        "Orders",
        "0/1",
        "Đơn hàng được xác nhận vào cuối tuần"
    ),

    # --------------------------------------
    # 2.3. ITEM & PRODUCT FEATURES
    # --------------------------------------

    (
        "total_items",
        "Feature",
        "Integer",
        "Order Items",
        "Item",
        "Tổng số mục hàng trong đơn hàng"
    ),

    (
        "unique_products",
        "Feature",
        "Integer",
        "Order Items",
        "Product",
        "Số sản phẩm khác nhau trong đơn hàng"
    ),

    (
        "total_price",
        "Feature",
        "Numeric",
        "Order Items",
        "BRL",
        "Tổng giá trị hàng hóa"
    ),

    (
        "total_freight",
        "Feature",
        "Numeric",
        "Order Items",
        "BRL",
        "Tổng phí vận chuyển"
    ),

    (
        "total_weight_g",
        "Feature",
        "Numeric",
        "Order Items, Products",
        "Gram",
        "Tổng khối lượng sản phẩm"
    ),

    (
        "total_volume_cm3",
        "Feature",
        "Numeric",
        "Order Items, Products",
        "cm3",
        "Tổng thể tích sản phẩm"
    ),

    (
        "total_sellers",
        "Feature",
        "Integer",
        "Order Items",
        "Seller",
        "Số người bán khác nhau trong đơn hàng"
    ),

    # --------------------------------------
    # 2.4. GEOLOCATION FEATURES
    # --------------------------------------

    (
        "customer_state",
        "Feature",
        "Categorical",
        "Customers",
        "-",
        "Bang nơi khách hàng nhận hàng"
    ),

    (
        "max_distance_km",
        "Feature",
        "Numeric",
        "Customers, Sellers, Geolocation, Orders, Order Items",
        "Kilometer",
        "Khoảng cách Haversine lớn nhất từ người bán đến khách hàng"
    ),

    (
        "mean_distance_km",
        "Feature",
        "Numeric",
        "Customers, Sellers, Geolocation, Orders, Order Items",
        "Kilometer",
        "Khoảng cách Haversine trung bình theo các mục hàng"
    ),

    (
        "same_state_ratio",
        "Feature",
        "Numeric",
        "Customers, Sellers, Orders, Order Items",
        "0-1",
        "Tỷ lệ mục hàng có người bán cùng bang với khách hàng"
    ),

    # --------------------------------------
    # 2.5. PAYMENT FEATURES
    # --------------------------------------

    (
        "total_payment",
        "Feature",
        "Numeric",
        "Payments",
        "BRL",
        "Tổng số tiền thanh toán"
    ),

    (
        "payment_count",
        "Feature",
        "Integer",
        "Payments",
        "Record",
        "Số bản ghi thanh toán của đơn hàng"
    ),

    (
        "payment_type_count",
        "Feature",
        "Integer",
        "Payments",
        "Type",
        "Số phương thức thanh toán khác nhau"
    ),

    (
        "max_installments",
        "Feature",
        "Integer",
        "Payments",
        "Installment",
        "Số kỳ trả góp lớn nhất"
    ),

    # --------------------------------------
    # 2.6. TARGET
    # --------------------------------------

    (
        "late_delivery",
        "Target",
        "Binary",
        "Orders",
        "0/1",
        "1: Giao trễ; 0: Giao đúng hạn hoặc sớm"
    ),

    # --------------------------------------
    # 2.7. SPLIT INFORMATION
    # --------------------------------------

    (
        "split",
        "Metadata",
        "Categorical",
        "Split Assignments",
        "-",
        "Đánh dấu tập Train, Validation hoặc Test"
    )

]


# ==========================================
# 3. BUILD DATA DICTIONARY
# ==========================================

def build_data_dictionary():

    dictionary = pd.DataFrame(
        COLUMN_INFO,
        columns=[
            "column_name",
            "role",
            "data_type",
            "source",
            "unit",
            "description"
        ]
    )

    # Cột có được sử dụng để huấn luyện không
    dictionary["used_for_training"] = (
        dictionary["role"] == "Feature"
    )

    return dictionary


# ==========================================
# 4. VALIDATE DATA DICTIONARY
# ==========================================

def validate_dictionary(dictionary):

    # Chỉ đọc tên cột của Dataset
    dataset_columns = pd.read_csv(
        PROCESSED_DIR / "train.csv",
        nrows=0
    ).columns.tolist()

    dictionary_columns = (
        dictionary["column_name"].tolist()
    )

    assert dictionary["column_name"].is_unique, (
        "Duplicate column descriptions"
    )

    assert set(dataset_columns) == set(
        dictionary_columns
    ), (
        "Data Dictionary does not match Dataset"
    )

    assert len(dictionary) == 24

    assert (
        dictionary["role"] == "Feature"
    ).sum() == 20

    # Sắp xếp đúng thứ tự cột trong Dataset
    dictionary = (
        dictionary
        .set_index("column_name")
        .loc[dataset_columns]
        .reset_index()
    )

    print("Data Dictionary validation successful.")

    return dictionary


# ==========================================
# 5. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 50)
    print("BUILD DATA DICTIONARY")
    print("=" * 50)

    dictionary = build_data_dictionary()

    dictionary = validate_dictionary(dictionary)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dictionary.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print(dictionary.to_string(index=False))

    print("-" * 50)

    print("Total columns:", len(dictionary))

    print(
        dictionary["role"]
        .value_counts()
        .to_string()
    )

    print(f"Saved: {OUTPUT_PATH}")

    print("=" * 50)
    print("DATA DICTIONARY SUCCESS")
    print("=" * 50)


if __name__ == "__main__":

    main()