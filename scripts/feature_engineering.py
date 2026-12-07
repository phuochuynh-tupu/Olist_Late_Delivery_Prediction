"""
Xây dựng đặc trưng cấp đơn hàng từ notebook 05.

Bao gồm:
- Item & Product Features
- Customer, Seller & Geolocation Features
- Payment Features
"""

from pathlib import Path

import pandas as pd
import numpy as np


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

INTERIM_DIR = ROOT_DIR / "data" / "interim"

PRODUCT_COLUMNS = [
    "product_id",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm"
]


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_feature_inputs():

    datasets = {
        "items": pd.read_csv(
            INTERIM_DIR / "items_clean.csv"
        ),

        "products": pd.read_csv(
            INTERIM_DIR / "products_clean.csv"
        ),

        "customers": pd.read_csv(
            INTERIM_DIR / "customers_clean.csv",
            dtype={
                "customer_zip_code_prefix": "string"
            }
        ),

        "sellers": pd.read_csv(
            INTERIM_DIR / "sellers_clean.csv",
            dtype={
                "seller_zip_code_prefix": "string"
            }
        ),

        "geolocation": pd.read_csv(
            INTERIM_DIR / "geolocation_clean.csv",
            dtype={
                "geolocation_zip_code_prefix": "string"
            }
        ),

        "payments": pd.read_csv(
            INTERIM_DIR / "payments_clean.csv"
        ),

        "order_base": pd.read_csv(
            INTERIM_DIR / "order_base.csv"
        )
    }

    return datasets


# ==========================================
# 3. STRICT SUM
# ==========================================

def strict_sum(series):

    return series.sum(
        min_count=len(series)
    )


# ==========================================
# 4. ITEM & PRODUCT FEATURES
# ==========================================

def build_item_features(items, products):

    items_enriched = items.merge(
        products[PRODUCT_COLUMNS],
        on="product_id",
        how="left",
        validate="many_to_one"
    )

    assert len(items_enriched) == len(items)

    # Tính thể tích sản phẩm
    items_enriched["product_volume_cm3"] = (
        items_enriched["product_length_cm"]
        * items_enriched["product_width_cm"]
        * items_enriched["product_height_cm"]
    )

    # Tổng hợp theo từng đơn hàng
    order_item_features = items_enriched.groupby(
        "order_id"
    ).agg(

        total_items=(
            "order_item_id", "size"
        ),

        unique_products=(
            "product_id", "nunique"
        ),

        total_price=(
            "price", strict_sum
        ),

        total_freight=(
            "freight_value", strict_sum
        ),

        total_weight_g=(
            "product_weight_g", strict_sum
        ),

        total_volume_cm3=(
            "product_volume_cm3", strict_sum
        ),

        total_sellers=(
            "seller_id", "nunique"
        )

    ).reset_index()

    return order_item_features


# ==========================================
# 5. HAVERSINE DISTANCE
# ==========================================

def haversine(lat1, lon1, lat2, lon2):

    R = 6371

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)

    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    distance = 2 * R * np.arcsin(
        np.sqrt(a)
    )

    return distance


# ==========================================
# 6. GEOLOCATION FEATURES
# ==========================================

def build_geo_features(
    items,
    customers,
    sellers,
    geolocation,
    order_base
):

    # --------------------------------------
    # 6.1. Tổng hợp tọa độ theo ZIP
    # --------------------------------------

    geo_agg = geolocation.groupby(
        "geolocation_zip_code_prefix"
    ).agg(

        lat=("geolocation_lat", "median"),

        lng=("geolocation_lng", "median")

    ).reset_index()

    assert geo_agg[
        "geolocation_zip_code_prefix"
    ].is_unique

    # --------------------------------------
    # 6.2. Tọa độ khách hàng
    # --------------------------------------

    customers_geo = customers[
        [
            "customer_id",
            "customer_zip_code_prefix",
            "customer_state"
        ]
    ].merge(
        geo_agg,
        left_on="customer_zip_code_prefix",
        right_on="geolocation_zip_code_prefix",
        how="left",
        validate="many_to_one"
    )

    customers_geo = customers_geo.rename(
        columns={
            "lat": "customer_lat",
            "lng": "customer_lng"
        }
    )

    customers_geo = customers_geo[
        [
            "customer_id",
            "customer_state",
            "customer_lat",
            "customer_lng"
        ]
    ]

    # --------------------------------------
    # 6.3. Tọa độ người bán
    # --------------------------------------

    sellers_geo = sellers[
        [
            "seller_id",
            "seller_zip_code_prefix",
            "seller_state"
        ]
    ].merge(
        geo_agg,
        left_on="seller_zip_code_prefix",
        right_on="geolocation_zip_code_prefix",
        how="left",
        validate="many_to_one"
    )

    sellers_geo = sellers_geo.rename(
        columns={
            "lat": "seller_lat",
            "lng": "seller_lng"
        }
    )

    sellers_geo = sellers_geo[
        [
            "seller_id",
            "seller_state",
            "seller_lat",
            "seller_lng"
        ]
    ]

    # --------------------------------------
    # 6.4. Kết hợp dữ liệu
    # --------------------------------------

    order_customer = order_base[
        ["order_id", "customer_id"]
    ].merge(
        customers_geo,
        on="customer_id",
        how="left",
        validate="many_to_one"
    )

    items_geo = items[
        [
            "order_id",
            "order_item_id",
            "seller_id"
        ]
    ].merge(
        order_customer,
        on="order_id",
        how="inner",
        validate="many_to_one"
    )

    items_geo = items_geo.merge(
        sellers_geo,
        on="seller_id",
        how="left",
        validate="many_to_one"
    )

    # --------------------------------------
    # 6.5. Tính khoảng cách
    # --------------------------------------

    items_geo["distance_km"] = haversine(
        items_geo["seller_lat"],
        items_geo["seller_lng"],
        items_geo["customer_lat"],
        items_geo["customer_lng"]
    )

    # --------------------------------------
    # 6.6. Kiểm tra cùng bang
    # --------------------------------------

    known_state = (
        items_geo["seller_state"].notna()
        & items_geo["customer_state"].notna()
    )

    items_geo["same_state"] = (
        items_geo["seller_state"]
        == items_geo["customer_state"]
    ).astype(float).where(known_state)

    # --------------------------------------
    # 6.7. Tổng hợp theo đơn hàng
    # --------------------------------------

    order_route_features = items_geo.groupby(
        "order_id"
    ).agg(

        max_distance_km=(
            "distance_km", "max"
        ),

        mean_distance_km=(
            "distance_km", "mean"
        ),

        same_state_ratio=(
            "same_state", "mean"
        ),

        total_rows=(
            "order_item_id", "size"
        ),

        known_distances=(
            "distance_km", "count"
        ),

        known_states=(
            "same_state", "count"
        )

    ).reset_index()

    # --------------------------------------
    # 6.8. Xử lý thông tin không đầy đủ
    # --------------------------------------

    incomplete_distance = (
        order_route_features["known_distances"]
        < order_route_features["total_rows"]
    )

    order_route_features.loc[
        incomplete_distance,
        ["max_distance_km", "mean_distance_km"]
    ] = np.nan

    incomplete_state = (
        order_route_features["known_states"]
        < order_route_features["total_rows"]
    )

    order_route_features.loc[
        incomplete_state,
        "same_state_ratio"
    ] = np.nan

    order_route_features = order_route_features.drop(
        columns=[
            "total_rows",
            "known_distances",
            "known_states"
        ]
    )

    # --------------------------------------
    # 6.9. Tạo bảng địa lý cuối cùng
    # --------------------------------------

    order_geo_features = order_customer[
        ["order_id", "customer_state"]
    ].merge(
        order_route_features,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    # --------------------------------------
    # 6.10. Kiểm tra tính hợp lệ
    # --------------------------------------

    valid_distances = order_geo_features[
        [
            "max_distance_km",
            "mean_distance_km"
        ]
    ].dropna()

    assert (
        (
            valid_distances["max_distance_km"]
            >= valid_distances["mean_distance_km"]
        )
        | np.isclose(
            valid_distances["max_distance_km"],
            valid_distances["mean_distance_km"],
            rtol=0,
            atol=1e-8
        )
    ).all()

    assert (
        valid_distances >= 0
    ).all().all()

    assert order_geo_features[
        "same_state_ratio"
    ].dropna().between(0, 1).all()

    return order_geo_features


# ==========================================
# 7. PAYMENT FEATURES
# ==========================================

def build_payment_features(payments):

    order_payment_features = payments.groupby(
        "order_id"
    ).agg(

        total_payment=(
            "payment_value", strict_sum
        ),

        payment_count=(
            "payment_sequential", "size"
        ),

        payment_type_count=(
            "payment_type", "nunique"
        ),

        max_installments=(
            "payment_installments", "max"
        ),

        known_types=(
            "payment_type", "count"
        ),

        known_installments=(
            "payment_installments", "count"
        )

    ).reset_index()

    # Kiểm tra loại thanh toán bị thiếu
    order_payment_features.loc[
        order_payment_features["known_types"]
        < order_payment_features["payment_count"],
        "payment_type_count"
    ] = np.nan

    # Kiểm tra số kỳ thanh toán bị thiếu
    order_payment_features.loc[
        order_payment_features["known_installments"]
        < order_payment_features["payment_count"],
        "max_installments"
    ] = np.nan

    order_payment_features = (
        order_payment_features.drop(
            columns=[
                "known_types",
                "known_installments"
            ]
        )
    )

    return order_payment_features


# ==========================================
# 8. VALIDATE FEATURES
# ==========================================

def validate_features(features, name):

    assert not features.empty, (
        f"{name}: Empty dataset"
    )

    assert features["order_id"].notna().all(), (
        f"{name}: Missing order_id"
    )

    assert features["order_id"].is_unique, (
        f"{name}: Duplicate order_id"
    )

    print(
        f"{name}: Validation successful"
    )


# ==========================================
# 9. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 50)
    print("FEATURE ENGINEERING")
    print("=" * 50)

    datasets = load_feature_inputs()

    # Item & Product Features
    order_item_features = build_item_features(
        datasets["items"],
        datasets["products"]
    )

    # Geolocation Features
    order_geo_features = build_geo_features(
        datasets["items"],
        datasets["customers"],
        datasets["sellers"],
        datasets["geolocation"],
        datasets["order_base"]
    )

    # Payment Features
    order_payment_features = build_payment_features(
        datasets["payments"]
    )

    features = {
        "order_item_features": order_item_features,

        "order_geo_features": order_geo_features,

        "order_payment_features": order_payment_features
    }

    # Kiểm tra toàn bộ trước khi ghi file
    for name, df in features.items():

        validate_features(df, name)

    # Xuất các bảng đặc trưng
    INTERIM_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, df in features.items():

        path = INTERIM_DIR / f"{name}.csv"

        df.to_csv(
            path,
            index=False
        )

        print("-" * 50)

        print(
            f"{name:25} | "
            f"Rows: {len(df):,} | "
            f"Columns: {len(df.columns)}"
        )

        print("Missing values:")

        print(df.isna().sum().to_string())

        print(f"Saved: {path}")

    print("=" * 50)
    print("FEATURE ENGINEERING SUCCESS")
    print("=" * 50)


if __name__ == "__main__":

    main()