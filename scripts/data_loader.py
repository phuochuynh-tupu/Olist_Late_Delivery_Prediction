from pathlib import Path

import pandas as pd


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT_DIR / "data" / "raw"


# ==========================================
# 2. DATASET FILES
# ==========================================

DATA_FILES = {
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv"
}


# ==========================================
# 3. LOAD SINGLE DATASET
# ==========================================

def load_dataset(name):

    if name not in DATA_FILES:
        raise ValueError(
            f"Dataset không hợp lệ: {name}"
        )

    file_path = RAW_DIR / DATA_FILES[name]

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy file: {file_path}"
        )

    return pd.read_csv(file_path)


# ==========================================
# 4. LOAD ALL DATASETS
# ==========================================

def load_all_datasets():

    datasets = {}

    for name in DATA_FILES:
        datasets[name] = load_dataset(name)

    return datasets


# ==========================================
# 5. TEST DATA LOADING
# ==========================================

if __name__ == "__main__":

    datasets = load_all_datasets()

    print("DATA LOADING SUCCESS")
    print("-" * 50)

    for name, df in datasets.items():

        print(
            f"{name:25} | "
            f"Rows: {df.shape[0]:>10,} | "
            f"Columns: {df.shape[1]}"
        )