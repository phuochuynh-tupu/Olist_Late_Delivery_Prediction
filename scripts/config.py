"""Cấu hình dùng chung cho giai đoạn huấn luyện của nhóm 5."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
ORDERS = ROOT / "data" / "raw" / "olist_orders_dataset.csv"
REPORTS = ROOT / "reports"
TARGET = "late_delivery"
APPROVED = "order_approved_at"
DELIVERED = "order_delivered_customer_date"
EXCLUDED = ["order_id", "customer_id", TARGET, "split"]

# Danh sách cho phép giúp chặn đặc trưng từ tương lai khi dữ liệu thay đổi.
NUMERIC = [
    "approval_hours", "promised_days", "approval_dayofweek", "approval_hour",
    "is_weekend", "total_items", "unique_products", "total_price", "total_freight",
    "total_weight_g", "total_volume_cm3", "total_sellers", "max_distance_km",
    "mean_distance_km", "same_state_ratio", "total_payment", "payment_count",
    "payment_type_count", "max_installments",
]
CATEGORICAL = ["customer_state"]
FEATURES = NUMERIC + CATEGORICAL
N_SPLITS = 3
SEED = 42
N_JOBS = 2
K_NEIGHBORS = 5
BASELINE = "Dummy"
MODEL_NAMES = (
    BASELINE, "Logistic Regression", "KNN", "Decision Tree",
    "Random Forest", "HistGradientBoosting",
)
