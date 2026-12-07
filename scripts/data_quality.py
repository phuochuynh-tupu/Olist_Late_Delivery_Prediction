from pathlib import Path

import pandas as pd

from data_loader import load_all_datasets


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

QUALITY_DIR = ROOT_DIR / "reports" / "data_quality"

DATE_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]

PHYSICAL_COLUMNS = [
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm"
]

KEYS = {
    "orders": ["order_id"],
    "customers": ["customer_id"],
    "products": ["product_id"],
    "sellers": ["seller_id"],
    "items": ["order_id", "order_item_id"],
    "payments": ["order_id", "payment_sequential"],
    "category": ["product_category_name"]
}


# ==========================================
# 2. MISSING VALUES
# ==========================================

def check_missing(df):

    mask = df.isna()

    result = pd.DataFrame({
        "missing_count": mask.sum(),
        "missing_percent": mask.mean() * 100
    })

    return result[
        result["missing_count"] > 0
    ].sort_values(
        "missing_percent",
        ascending=False
    )


# ==========================================
# 3. DATA QUANTITY
# ==========================================

def check_quantity(datasets):

    rows = []

    for name, df in datasets.items():

        n, m = df.shape

        missing = df.isna().sum().sum()

        duplicates = df.duplicated().sum()

        rows.append({
            "dataset": name,
            "total_rows": n,
            "total_columns": m,
            "total_cells": n * m,
            "missing_cells": missing,
            "missing_percent": (
                missing / (n * m) * 100
                if n * m else 0
            ),
            "duplicate_rows": duplicates,
            "duplicate_percent": (
                duplicates / n * 100
                if n else 0
            )
        })

    return pd.DataFrame(rows)


# ==========================================
# 4. DUPLICATE RECORDS
# ==========================================

def check_duplicates(datasets):

    rows = []

    for name, df in datasets.items():

        count = df.duplicated().sum()

        rows.append({
            "dataset": name,
            "total_rows": len(df),
            "duplicate_count": count,
            "duplicate_percent": (
                count / len(df) * 100
                if len(df) else 0
            )
        })

    return pd.DataFrame(rows)


# ==========================================
# 5. KEY UNIQUENESS
# ==========================================

def check_keys(datasets):

    return {
        name: int(
            datasets[name].duplicated(
                subset=keys
            ).sum()
        )
        for name, keys in KEYS.items()
    }


# ==========================================
# 6. DATA TYPES
# ==========================================

def check_data_types(datasets):

    return pd.concat(
        [
            df.dtypes.astype(str)
            .rename("dtype")
            .reset_index()
            .rename(columns={"index": "column"})
            .assign(dataset=name)

            for name, df in datasets.items()
        ],
        ignore_index=True
    )


def parse_order_dates(orders):

    result = orders.copy()

    for col in DATE_COLUMNS:

        result[col] = pd.to_datetime(
            result[col],
            errors="coerce"
        )

    return result


# ==========================================
# 7. BUSINESS LOGIC VALIDATION
# ==========================================

def check_business_rules(datasets):

    orders = parse_order_dates(
        datasets["orders"]
    )

    reviews = datasets["reviews"]
    geo = datasets["geo"]
    products = datasets["products"]

    rules = [
        (
            "orders",
            "approval_before_purchase",
            orders["order_approved_at"]
            < orders["order_purchase_timestamp"]
        ),
        (
            "orders",
            "carrier_before_approval",
            orders["order_delivered_carrier_date"]
            < orders["order_approved_at"]
        ),
        (
            "orders",
            "delivery_before_carrier",
            orders["order_delivered_customer_date"]
            < orders["order_delivered_carrier_date"]
        ),
        (
            "orders",
            "delivery_before_purchase",
            orders["order_delivered_customer_date"]
            < orders["order_purchase_timestamp"]
        ),
        (
            "reviews",
            "invalid_review_score",
            reviews["review_score"].notna()
            & ~reviews["review_score"].isin(
                [1, 2, 3, 4, 5]
            )
        ),
        (
            "geolocation",
            "invalid_latitude",
            (geo["geolocation_lat"] < -90)
            | (geo["geolocation_lat"] > 90)
        ),
        (
            "geolocation",
            "invalid_longitude",
            (geo["geolocation_lng"] < -180)
            | (geo["geolocation_lng"] > 180)
        ),
        (
            "products",
            "nonpositive_physical_values",
            (products[PHYSICAL_COLUMNS] <= 0)
            .any(axis=1)
        )
    ]

    result = pd.DataFrame([
        {
            "dataset": name,
            "issue": issue,
            "invalid_count": int(mask.sum())
        }
        for name, issue, mask in rules
    ])

    return result[
        result["invalid_count"] > 0
    ].copy()


# ==========================================
# 8. OUTLIER DETECTION - IQR
# ==========================================

def check_outliers(df, columns):

    rows = []

    for col in columns:

        data = df[col].dropna()

        if data.empty:
            continue

        q1 = data.quantile(0.25)
        q3 = data.quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = (
            (data < lower)
            | (data > upper)
        ).sum()

        rows.append({
            "column": col,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": count,
            "outlier_percent": (
                count / len(data) * 100
            )
        })

    return pd.DataFrame(
        rows,
        columns=[
            "column",
            "Q1",
            "Q3",
            "IQR",
            "lower_bound",
            "upper_bound",
            "outlier_count",
            "outlier_percent"
        ]
    )


# ==========================================
# 9. BUILD DATA QUALITY REPORTS
# ==========================================

def build_reports(datasets):

    missing = pd.concat(
        [
            check_missing(df)
            .reset_index()
            .rename(columns={"index": "column"})
            .assign(dataset=name)

            for name, df in datasets.items()
        ],
        ignore_index=True
    )

    outliers = pd.concat(
        [
            check_outliers(
                datasets["items"],
                ["price", "freight_value"]
            ).assign(dataset="items"),

            check_outliers(
                datasets["payments"],
                [
                    "payment_value",
                    "payment_installments"
                ]
            ).assign(dataset="payments"),

            check_outliers(
                datasets["products"],
                PHYSICAL_COLUMNS
            ).assign(dataset="products")
        ],
        ignore_index=True
    )

    return {
        "quantity_summary": check_quantity(
            datasets
        ),
        "missing_summary": missing,
        "duplicate_summary": check_duplicates(
            datasets
        ),
        "business_issues": check_business_rules(
            datasets
        ),
        "outlier_summary": outliers
    }


# ==========================================
# 10. PRINT ADDITIONAL DIAGNOSTICS
# ==========================================

def print_diagnostics(datasets):

    orders = datasets["orders"]

    status = orders.groupby(
        "order_status"
    )["order_delivered_customer_date"].agg(
        ["size", "count"]
    )

    status["missing_count"] = (
        status["size"] - status["count"]
    )

    status["missing_percent"] = (
        status["missing_count"]
        / status["size"] * 100
    )

    delivered = orders[
        orders["order_status"] == "delivered"
    ]

    missing_label = delivered[
        [
            "order_delivered_customer_date",
            "order_estimated_delivery_date"
        ]
    ].isna().any(axis=1).sum()

    print(
        "Missing delivery date by status:\n",
        status.to_string()
    )

    print(
        "Delivered orders missing label information:",
        missing_label
    )

    print(
        "Duplicate keys:",
        check_keys(datasets)
    )

    parsed = parse_order_dates(orders)

    print(
        "Invalid date strings:",
        {
            col: int(
                (
                    orders[col].notna()
                    & parsed[col].isna()
                ).sum()
            )
            for col in DATE_COLUMNS
        }
    )

    print(
        "Data types:\n",
        check_data_types(datasets).to_string(
            index=False
        )
    )

    print(
        "Nonpositive physical values:",
        (
            datasets["products"][PHYSICAL_COLUMNS]
            <= 0
        ).sum().to_dict()
    )


# ==========================================
# 11. MAIN FUNCTION
# ==========================================

def main():

    loaded = load_all_datasets()

    # Giữ tên dataset giống notebook 02
    datasets = {
        "orders": loaded["orders"],
        "customers": loaded["customers"],
        "items": loaded["items"],
        "payments": loaded["payments"],
        "reviews": loaded["reviews"],
        "products": loaded["products"],
        "sellers": loaded["sellers"],
        "geo": loaded["geolocation"],
        "category": loaded["category_translation"]
    }

    print_diagnostics(datasets)

    QUALITY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    reports = build_reports(datasets)

    for name, report in reports.items():

        path = QUALITY_DIR / f"{name}.csv"

        report.to_csv(
            path,
            index=False,
            encoding="utf-8"
        )

        print(
            f"Saved: {path} "
            f"({len(report):,} rows)"
        )

    print("DATA QUALITY SUCCESS")


if __name__ == "__main__":

    main()