"""Kiểm tra Train/Validation và tạo Pipeline mới cho từng lần fit."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __package__:
    from . import config as cfg
else:
    import config as cfg


@dataclass
class Data:
    train: pd.DataFrame
    validation: pd.DataFrame
    folds: list
    boundaries: pd.DataFrame
    checks: pd.DataFrame
    balance: pd.DataFrame


def make_preprocessor():
    numeric = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, cfg.NUMERIC),
        ("cat", categorical, cfg.CATEGORICAL),
    ])


def make_pipeline(model):
    return Pipeline([("prep", make_preprocessor()), ("model", clone(model))])


def class_balance(train, validation):
    """Trọng số huấn luyện chỉ tính từ Train, để trống với Validation."""
    rows = []
    for split, frame in [("train", train), ("validation", validation)]:
        for label, name in [(0, "Đúng hạn hoặc sớm"), (1, "Giao trễ")]:
            count = int(frame[cfg.TARGET].eq(label).sum())
            ratio = count / len(frame)
            rows.append(dict(
                split=split, late_delivery=label, class_label=name, count=count,
                total=len(frame), ratio=ratio, percent=100 * ratio,
                train_weight=len(frame) / (2 * count) if split == "train" else None,
            ))
    return pd.DataFrame(rows)


def input_checks(train, validation):
    """Dừng khi sai hợp đồng dữ liệu. INFO ghi nhận giá trị thiếu có thể xử lý."""
    rows = []

    def check(split, name, value, expected=None, column=""):
        if expected is not None and value != expected:
            raise ValueError(f"{split} / {name} / {column}: {value}, cần {expected}")
        rows.append(dict(split=split, check=name, column=column, value=value,
                         expected="" if expected is None else expected,
                         status="INFO" if expected is None else "PASS"))

    expected_columns = set(cfg.FEATURES + cfg.EXCLUDED)
    for split, df in [("train", train), ("validation", validation)]:
        check(split, "rows", len(df))
        check(split, "columns", df.shape[1], len(expected_columns))
        check(split, "schema_mismatch", len(set(df) ^ expected_columns), 0)
        check(split, "wrong_split", int((~df["split"].isin([split])).sum()), 0)
        for key in ["order_id", "customer_id"]:
            check(split, "missing_id", int(df[key].isna().sum()), 0, key)
        check(split, "duplicate_order_ids", int(df.order_id.duplicated().sum()), 0)
        check(split, "invalid_labels", int((~df[cfg.TARGET].isin([0, 1])).sum()), 0)
        check(split, "label_classes", df[cfg.TARGET].nunique(), 2)
        check(split, "numeric_columns", df[cfg.NUMERIC].select_dtypes("number").shape[1],
              len(cfg.NUMERIC))
        check(split, "infinite_values", int(np.isinf(df[cfg.NUMERIC].to_numpy()).sum()), 0)
        missing = df[cfg.FEATURES].isna().sum()
        check(split, "features_with_missing", int((missing > 0).sum()))
        check(split, "missing_cells", int(missing.sum()))
        check(split, "rows_with_missing", int(df[cfg.FEATURES].isna().any(axis=1).sum()))
        for col, count in missing.items():
            check(split, "missing_by_feature", int(count), column=col)
    check("train", "entirely_missing_features",
          int(train[cfg.FEATURES].isna().all().sum()), 0)
    check("train_validation", "same_column_order", int(train.columns.equals(validation.columns)), 1)
    check("train_validation", "shared_order_ids",
          int(train.order_id.isin(validation.order_id).sum()), 0)

    # Bộ tiền xử lý này chỉ dùng để kiểm tra kích thước, không dùng lại trong các fold.
    prep = make_preprocessor()
    matrix = prep.fit_transform(train[cfg.FEATURES])
    val_matrix = prep.transform(validation[cfg.FEATURES])
    width = len(cfg.NUMERIC) + train["customer_state"].nunique()
    for split, data in [("train", matrix), ("validation", val_matrix)]:
        check(split, "encoded_columns", data.shape[1], width)
        check(split, "nonfinite_after_transform", int((~np.isfinite(data)).sum()), 0)
    return pd.DataFrame(rows)


def temporal_folds(meta):
    """Chia trên mốc xác nhận duy nhất và chỉ học từ đơn có nhãn trước mỗi kỳ."""
    approved, delivered = meta[cfg.APPROVED], meta[cfg.DELIVERED]
    times = approved.sort_values().unique()
    folds, bounds = [], []
    splitter = TimeSeriesSplit(n_splits=cfg.N_SPLITS)
    for k, (_, block) in enumerate(splitter.split(times), 1):
        start, end = times[block[0]], times[block[-1]]
        past = approved < start
        i = meta.index[past & (delivered < start)]
        j = meta.index[approved.between(start, end)]
        if i.empty or j.empty or delivered.loc[i].max() >= approved.loc[j].min():
            raise ValueError(f"Kỳ {k} không bảo đảm thứ tự thời gian.")
        folds.append((i, j))
        bounds.append(dict(fold=k, start=start, end=end, n_train=len(i),
                           n_eval=len(j), removed=int(past.sum() - len(i))))
    return folds, pd.DataFrame(bounds)


def prepare_data():
    train = pd.read_csv(cfg.PROCESSED / "train.csv")
    validation = pd.read_csv(cfg.PROCESSED / "validation.csv")
    checks = input_checks(train, validation).astype({"value": object})
    # Hai cột thời gian là thông tin kiểm tra, không truyền vào mô hình.
    dates = [cfg.APPROVED, cfg.DELIVERED]
    orders = pd.read_csv(cfg.ORDERS, usecols=["order_id", *dates], parse_dates=dates)
    meta = pd.concat([train[["order_id"]], validation[["order_id"]]], ignore_index=True)
    meta = meta.merge(orders, how="left", on="order_id", validate="one_to_one", sort=False)
    if meta[dates].isna().any().any() or (meta[cfg.DELIVERED] < meta[cfg.APPROVED]).any():
        raise ValueError("Thiếu hoặc sai thời gian xác nhận và giao hàng.")
    train_dates = meta.iloc[:len(train)]
    first_val = meta.iloc[len(train):][cfg.APPROVED].min()
    last_label = train_dates[cfg.DELIVERED].max()
    if last_label >= first_val:
        raise ValueError("Có đơn Train chưa giao trước khi Validation bắt đầu.")
    checks.loc[len(checks)] = ["train_validation", "last_train_delivery", "",
                               str(last_label), f"< {first_val}", "PASS"]
    folds, bounds = temporal_folds(train_dates)
    return Data(train, validation, folds, bounds, checks, class_balance(train, validation))


def export_checks(data, metrics_dir):
    out = Path(metrics_dir)
    out.mkdir(parents=True, exist_ok=True)
    data.checks.to_csv(out / "input_checks.csv", index=False)
    data.balance.to_csv(out / "class_balance.csv", index=False)


if __name__ == "__main__":
    data = prepare_data()
    export_checks(data, cfg.REPORTS / "metrics")
    print(data.balance.to_string(index=False))
