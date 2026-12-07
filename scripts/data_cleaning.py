from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import (
    DATA_FILES,
    RAW_DIR,
    load_dataset
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

INTERIM_DIR = ROOT_DIR / "data" / "interim"

QUALITY_DIR = ROOT_DIR / "reports" / "data_quality"

PHYSICAL_COLUMNS = [
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm"
]

ZIP_COLUMNS = {
    "customers": "customer_zip_code_prefix",
    "sellers": "seller_zip_code_prefix",
    "geolocation": "geolocation_zip_code_prefix"
}

DATASET_NAMES = [
    "items",
    "products",
    "customers",
    "sellers",
    "geolocation",
    "payments"
]


# ==========================================
# 2. LOAD CLEANING INPUTS
# ==========================================

def load_cleaning_inputs():

    datasets = {}

    for name in DATASET_NAMES:

        # Đọc ZIP dưới dạng chuỗi
        # để giữ số 0 ở đầu
        if name in ZIP_COLUMNS:

            datasets[name] = pd.read_csv(
                RAW_DIR / DATA_FILES[name],
                dtype={
                    ZIP_COLUMNS[name]: "string"
                }
            )

        else:

            datasets[name] = load_dataset(
                name
            )

    return datasets


# ==========================================
# 3. CLEAN ZIP CODE
# ==========================================

def clean_zip_code(series):

    result = (
        series.astype("string")
        .str.strip()
        .str.zfill(5)
    )

    # Chỉ chấp nhận đúng 5 chữ số
    return result.where(
        result.str.fullmatch(
            r"[0-9]{5}",
            na=False
        )
    )


# ==========================================
# 4. CLEAN DATASETS
# ==========================================

def clean_datasets(originals):

    # --------------------------------------
    # 4.1. Remove duplicate records
    # --------------------------------------

    cleaned = {
        name: df.drop_duplicates().copy()
        for name, df in originals.items()
    }

    for name in DATASET_NAMES:

        print(
            name,
            "duplicates removed:",
            len(originals[name])
            - len(cleaned[name])
        )

    # --------------------------------------
    # 4.2. Handle invalid numerical values
    # --------------------------------------

    rules = {
        "products": (
            PHYSICAL_COLUMNS,
            True
        ),

        "items": (
            ["price", "freight_value"],
            False
        ),

        "payments": (
            [
                "payment_value",
                "payment_installments"
            ],
            False
        )
    }

    for name, (columns, nonpositive) in rules.items():

        for col in columns:

            values = cleaned[name][col]

            # Products: giá trị <= 0 không hợp lệ
            # Items/Payments: giá trị < 0 không hợp lệ

            if nonpositive:

                invalid = values <= 0

            else:

                invalid = values < 0

            print(
                name,
                col,
                "invalid:",
                int(invalid.sum())
            )

            # Chuyển giá trị không hợp lệ thành NaN
            cleaned[name].loc[
                invalid, col
            ] = np.nan

    # --------------------------------------
    # 4.3. Standardize ZIP codes
    # --------------------------------------

    for name, col in ZIP_COLUMNS.items():

        cleaned[name][col] = clean_zip_code(
            cleaned[name][col]
        )

    # --------------------------------------
    # 4.4. Clean geolocation coordinates
    # --------------------------------------

    geo = cleaned["geolocation"]

    valid = (
        geo["geolocation_lat"].between(-90, 90)
        &
        geo["geolocation_lng"].between(-180, 180)
        &
        geo["geolocation_zip_code_prefix"].notna()
    )

    cleaned["geolocation"] = geo[
        valid
    ].copy()

    print(
        "Invalid geolocation rows removed:",
        len(geo) - len(cleaned["geolocation"])
    )

    return cleaned


# ==========================================
# 5. BUILD CLEANING SUMMARY
# ==========================================

def build_cleaning_summary(originals, cleaned):

    summary = pd.DataFrame([
        {
            "name": name,

            "original_rows": len(
                originals[name]
            ),

            "cleaned_rows": len(
                cleaned[name]
            ),

            "removed_rows": (
                len(originals[name])
                - len(cleaned[name])
            ),

            "missing_before": (
                originals[name]
                .isna()
                .sum()
                .sum()
            ),

            "missing_after": (
                cleaned[name]
                .isna()
                .sum()
                .sum()
            )
        }
        for name in DATASET_NAMES
    ])

    return summary


# ==========================================
# 6. MAIN FUNCTION
# ==========================================

def main():

    # Đọc dữ liệu gốc
    originals = load_cleaning_inputs()

    # Làm sạch
    cleaned = clean_datasets(originals)

    # Tổng hợp kết quả làm sạch
    summary = build_cleaning_summary(
        originals,
        cleaned
    )

    # Tạo các thư mục đầu ra
    INTERIM_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    QUALITY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Lưu dữ liệu đã làm sạch
    for name, df in cleaned.items():

        path = INTERIM_DIR / f"{name}_clean.csv"

        df.to_csv(
            path,
            index=False
        )

        print(
            f"Saved: {path} "
            f"({len(df):,} rows)"
        )

    # Lưu báo cáo làm sạch
    summary.to_csv(
        QUALITY_DIR / "cleaning_summary.csv",
        index=False
    )

    # Hiển thị kết quả
    print(summary.to_string(index=False))

    print("DATA CLEANING SUCCESS")


if __name__ == "__main__":

    main()