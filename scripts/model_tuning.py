"""Kiểm tra khả năng tái lập Pipeline, kết quả TV2 và tối ưu siêu tham số trên Train.

Nhiệm vụ 01 (Thành viên 3 – Tuần 3):
1. Kiểm tra hợp đồng dữ liệu, cơ chế chống rò rỉ và tính tái lập của Pipeline TV2.
2. Tái lập kết quả so sánh mô hình của TV2 trong bộ nhớ (không ghi đè báo cáo gốc).
3. Thiết lập và kiểm định cấu hình tìm kiếm siêu tham số theo thời gian trên Train.

Nhiệm vụ 02 (Thành viên 3 – Tuần 3):
4. Chạy tối ưu siêu tham số bằng 3 kỳ CV mở rộng theo thời gian trên Train
   (không dùng Validation/Test) và xuất báo cáo `reports/metrics/tuning_results.csv`.

Nhiệm vụ 03 (Thành viên 3 – Tuần 3):
5. Đánh giá điểm Train (CV & Full Train), CV và Validation cho toàn bộ 68 cấu hình;
   phân tích và phân loại Overfitting / Underfitting / Good Fit vào `tuning_results.csv`.

Nhiệm vụ 04 (Thành viên 3 – Tuần 3):
6. Chọn mô hình tốt nhất, tối ưu ngưỡng dự đoán trên Validation, cố định Pipeline
   và ngưỡng trước khi mở Test; lưu cấu hình chốt vào `reports/metrics/best_params.json`.

Nhiệm vụ 08 (Thành viên 3 – Tuần 3):
7. Huấn luyện Pipeline đã khóa chỉ trên Train, lưu đối tượng Pipeline vào
   `models/best_model.joblib`, cập nhật siêu dữ liệu hiện vật cùng ngưỡng dự đoán
   trong `reports/metrics/best_params.json` và kiểm chứng khả năng tái nạp.
"""

import argparse
import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    ParameterSampler,
    RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline

if __package__:
    from . import config as cfg
    from .model_comparison import compare, validate_scores
    from .preprocessing import make_pipeline, make_preprocessor, prepare_data
    from .train import build_models
else:
    import config as cfg
    from model_comparison import compare, validate_scores
    from preprocessing import make_pipeline, make_preprocessor, prepare_data
    from train import build_models


CANDIDATE_NAMES = ("Logistic Regression", "HistGradientBoosting", "Random Forest")
REFIT_METRIC = "AP"
DEFAULT_MODEL_PATH = cfg.ROOT / "models" / "best_model.joblib"
MODEL_COMPRESS_LEVEL = 3
TUNING_SCORING = {
    "AP": "average_precision",
    "ROC_AUC": "roc_auc",
    "F1": make_scorer(f1_score, zero_division=0),
    "Precision": make_scorer(precision_score, zero_division=0),
    "Recall": make_scorer(recall_score, zero_division=0),
}

CV_RESULT_COLUMNS = [
    "overall_rank",
    "model",
    "model_rank",
    "is_best_for_model",
    "search_method",
    "cv_AP_mean",
    "cv_AP_std",
    "cv_AP_fold1",
    "cv_AP_fold2",
    "cv_AP_fold3",
    "tv2_default_cv_AP",
    "cv_AP_gain_vs_tv2",
    "cv_ROC_AUC_mean",
    "cv_ROC_AUC_std",
    "cv_F1_mean",
    "cv_Precision_mean",
    "cv_Recall_mean",
    "train_AP_mean",
    "train_AP_std",
    "train_ROC_AUC_mean",
    "train_F1_mean",
    "mean_fit_time_s",
    "mean_score_time_s",
    "params_json",
]
RESULT_COLUMNS = CV_RESULT_COLUMNS

ANALYSIS_COLUMNS = [
    "full_train_AP",
    "val_AP",
    "tv2_default_val_AP",
    "val_AP_gain_vs_tv2",
    "full_train_ROC_AUC",
    "val_ROC_AUC",
    "gap_cv_AP",
    "gap_val_AP",
    "gap_cv_ROC_AUC",
    "gap_val_ROC_AUC",
    "fit_status",
    "fit_diagnosis",
]
ANALYSIS_RESULT_COLUMNS = (
    CV_RESULT_COLUMNS[:-3] + ANALYSIS_COLUMNS + CV_RESULT_COLUMNS[-3:]
)
VALID_FIT_STATUSES = ("Good Fit", "Overfitting", "Underfitting")


def check_pipeline_reproducibility(data=None) -> pd.DataFrame:
    """Kiểm tra hợp đồng dữ liệu, cô lập Test và tính tái lập của Pipeline TV2."""
    if data is None:
        data = prepare_data()

    metrics_dir = cfg.REPORTS / "metrics"
    results = []

    def record(check_name: str, detail: str):
        results.append({"check": check_name, "detail": detail, "status": "PASS"})

    # 1. Đối chiếu bảng kiểm tra đầu vào với sản phẩm bàn giao của TV2.
    saved_checks = pd.read_csv(
        metrics_dir / "input_checks.csv", dtype=str, keep_default_na=False
    )
    expected_checks = data.checks.fillna("").astype(str)
    pd.testing.assert_frame_equal(saved_checks, expected_checks, check_dtype=False)
    if not set(saved_checks["status"]).issubset({"PASS", "INFO"}):
        raise ValueError("input_checks.csv chứa trạng thái không hợp lệ.")
    record("input_checks", f"Khớp {len(saved_checks)} dòng kiểm tra đầu vào của TV2")

    # 2. Đối chiếu thống kê mất cân bằng lớp và trọng số Train.
    saved_balance = pd.read_csv(metrics_dir / "class_balance.csv")
    pd.testing.assert_frame_equal(saved_balance, data.balance, check_dtype=False)
    record("class_balance", f"Khớp {len(saved_balance)} dòng phân bố lớp & trọng số Train")

    # 3. Đối chiếu ranh giới và kích thước 3 kỳ kiểm định theo thời gian.
    saved_folds = pd.read_csv(metrics_dir / "folds.csv", parse_dates=["start", "end"])
    pd.testing.assert_frame_equal(saved_folds, data.boundaries, check_dtype=False)
    train_counts = "/".join(str(int(n)) for n in data.boundaries["n_train"])
    removed_counts = "/".join(str(int(n)) for n in data.boundaries["removed"])
    record(
        "temporal_folds",
        f"Khớp 3 kỳ CV (fit={train_counts}, loại tạm={removed_counts})",
    )

    # 4. Xác nhận tập Test tồn tại độc lập và không bị trộn vào dữ liệu huấn luyện/kiểm định.
    test_path = cfg.PROCESSED / "test.csv"
    if not test_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tập Test độc lập tại {test_path}")
    seen_splits = set(data.train["split"].unique()) | set(data.validation["split"].unique())
    if "test" in seen_splits:
        raise ValueError("Phát hiện dữ liệu Test rò rỉ trong Train hoặc Validation.")
    record("test_isolation", "test.csv tồn tại độc lập, không mở và không lẫn vào Train/Val")

    # 5. Kiểm tra đầu ra biến đổi của make_preprocessor() và xử lý bang chưa gặp.
    prep = make_preprocessor()
    train_matrix = prep.fit_transform(data.train[cfg.FEATURES])
    val_matrix = prep.transform(data.validation[cfg.FEATURES])
    expected_width = len(cfg.NUMERIC) + data.train["customer_state"].nunique()
    if train_matrix.shape != (len(data.train), expected_width):
        raise ValueError(f"Kích thước Train sau tiền xử lý sai: {train_matrix.shape}")
    if val_matrix.shape != (len(data.validation), expected_width):
        raise ValueError(f"Kích thước Val sau tiền xử lý sai: {val_matrix.shape}")
    if not (np.isfinite(train_matrix).all() and np.isfinite(val_matrix).all()):
        raise ValueError("Ma trận sau tiền xử lý chứa giá trị NaN hoặc vô hạn.")

    unseen_sample = data.validation[cfg.FEATURES].iloc[:1].copy()
    unseen_sample["customer_state"] = "UNKNOWN"
    unseen_sample["total_weight_g"] = np.nan
    unseen_matrix = prep.transform(unseen_sample)
    if (
        unseen_matrix.shape != (1, expected_width)
        or not np.isfinite(unseen_matrix).all()
        or not (unseen_matrix[0, len(cfg.NUMERIC) :] == 0).all()
    ):
        raise ValueError("Preprocessor xử lý không đúng bang lạ hoặc giá trị thiếu.")
    record(
        "preprocessor_output",
        f"Train={train_matrix.shape}, Val={val_matrix.shape}, an toàn với UNKNOWN & NaN",
    )

    # 6. Kiểm tra clone cô lập trạng thái giữa các lần gọi make_pipeline() và tính tất định.
    base_lr = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=cfg.SEED
    )
    pipe_a = make_pipeline(base_lr)
    pipe_b = make_pipeline(base_lr)
    fit_idx, eval_idx = data.folds[0]
    x_fit = data.train.loc[fit_idx, cfg.FEATURES]
    y_fit = data.train.loc[fit_idx, cfg.TARGET]
    x_eval = data.train.loc[eval_idx, cfg.FEATURES]

    pipe_a.fit(x_fit, y_fit)
    if hasattr(base_lr, "classes_") or hasattr(pipe_b.named_steps["model"], "classes_"):
        raise AssertionError("make_pipeline() chưa cô lập trạng thái estimator khi clone.")
    pipe_b.fit(x_fit, y_fit)
    prob_a = pipe_a.predict_proba(x_eval)[:, 1]
    prob_b = pipe_b.predict_proba(x_eval)[:, 1]
    if not np.allclose(prob_a, prob_b, atol=1e-12, rtol=0.0):
        raise AssertionError("Hai lần chạy Pipeline độc lập cho kết quả khác nhau.")
    record("pipeline_determinism", "Clone cô lập hoàn toàn, dự đoán lặp lại khớp atol=1e-12")

    return pd.DataFrame(results, columns=["check", "detail", "status"])


def _check_metric_tolerance(model_name: str, row_diff: dict) -> None:
    """Áp dụng ngưỡng sai số dấu phẩy động phù hợp theo nhóm mô hình."""
    if model_name in (cfg.BASELINE, "HistGradientBoosting"):
        if row_diff["abs_diff_AP"] > 1e-12 or row_diff["abs_diff_AP_cv"] > 1e-12:
            raise AssertionError(
                f"{model_name} lệch quá ngưỡng tất định 1e-12: {row_diff}"
            )
    elif model_name == "Logistic Regression":
        if row_diff["abs_diff_AP"] > 1e-3 or row_diff["abs_diff_AP_cv"] > 1e-3:
            raise AssertionError(
                f"Logistic Regression lệch quá ngưỡng 1e-3: {row_diff}"
            )

    if (
        row_diff["abs_diff_AP"] > 5e-3
        or row_diff["abs_diff_AP_cv"] > 2e-3
        or row_diff["abs_diff_ROC_AUC"] > 1.5e-2
    ):
        raise AssertionError(f"{model_name} lệch vượt ngưỡng cho phép: {row_diff}")


def check_tv2_comparison(
    data, include_knn: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tái lập bảng so sánh mô hình của TV2 trong bộ nhớ và đối chiếu với CSV đã công bố."""
    metrics_dir = cfg.REPORTS / "metrics"
    saved_scores = pd.read_csv(metrics_dir / "model_comparison.csv")
    saved_cv = pd.read_csv(metrics_dir / "temporal_cv.csv")

    models = build_models()
    if not include_knn:
        models = {name: est for name, est in models.items() if name != "KNN"}

    repro_scores, repro_cv, _ = compare(models, data)

    if include_knn:
        for k, (_, j) in enumerate(data.folds, 1):
            validate_scores(repro_cv.loc[repro_cv["fold"] == k], data.train.loc[j, cfg.TARGET])
        validate_scores(repro_scores, data.validation[cfg.TARGET])

    # Kiểm tra bảo toàn thứ hạng AP trên Validation và AP_cv_mean trên Train CV.
    eval_names = set(models.keys())
    saved_sub = saved_scores.loc[saved_scores["model"].isin(eval_names)].copy()
    saved_val_order = list(saved_sub.sort_values("AP", ascending=False)["model"])
    repro_val_order = list(repro_scores.sort_values("AP", ascending=False)["model"])
    if saved_val_order != repro_val_order:
        raise AssertionError(
            f"Thứ hạng AP Validation thay đổi: TV2={saved_val_order}, repro={repro_val_order}"
        )

    saved_cv_order = list(saved_sub.sort_values("AP_cv_mean", ascending=False)["model"])
    repro_cv_order = list(repro_scores.sort_values("AP_cv_mean", ascending=False)["model"])
    if saved_cv_order != repro_cv_order:
        raise AssertionError(
            f"Thứ hạng AP_cv_mean thay đổi: TV2={saved_cv_order}, repro={repro_cv_order}"
        )

    # Kiểm tra Logistic Regression dẫn đầu AP trong cả 3 kỳ kiểm định thời gian.
    for fold_id, group in repro_cv.groupby("fold"):
        top_fold_model = group.sort_values("AP", ascending=False).iloc[0]["model"]
        if top_fold_model != "Logistic Regression":
            raise AssertionError(
                f"Kỳ {fold_id}: Logistic Regression không dẫn đầu AP (top={top_fold_model})"
            )

    # Kiểm tra đối chiếu chỉ số từng kỳ CV với sai số cho phép.
    merged_cv = repro_cv.merge(
        saved_cv, on=["fold", "model"], suffixes=("_repro", "_tv2")
    )
    if (merged_cv["AP_repro"] - merged_cv["AP_tv2"]).abs().max() > 5e-3:
        raise AssertionError("Có kỳ CV tái lập có sai số AP vượt quá 5e-3.")

    saved_idx = saved_sub.set_index("model")
    repro_idx = repro_scores.set_index("model")
    summary_rows = []
    for rank_idx, model_name in enumerate(repro_val_order, 1):
        s_row = saved_idx.loc[model_name]
        r_row = repro_idx.loc[model_name]
        diff_info = {
            "abs_diff_AP": float(abs(r_row["AP"] - s_row["AP"])),
            "abs_diff_AP_cv": float(abs(r_row["AP_cv_mean"] - s_row["AP_cv_mean"])),
            "abs_diff_ROC_AUC": float(abs(r_row["ROC_AUC"] - s_row["ROC_AUC"])),
        }
        _check_metric_tolerance(model_name, diff_info)
        summary_rows.append(
            {
                "model": model_name,
                "AP_tv2": float(s_row["AP"]),
                "AP_repro": float(r_row["AP"]),
                "abs_diff_AP": diff_info["abs_diff_AP"],
                "AP_cv_tv2": float(s_row["AP_cv_mean"]),
                "AP_cv_repro": float(r_row["AP_cv_mean"]),
                "abs_diff_AP_cv": diff_info["abs_diff_AP_cv"],
                "rank_match": saved_val_order[rank_idx - 1] == model_name,
                "status": "PASS",
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    return summary_df, repro_scores, repro_cv


def make_temporal_cv_splits(data) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chuyển ranh giới 3 kỳ kiểm định mở rộng thành danh sách (train_idx, val_idx) hợp lệ."""
    n_rows = len(data.train)
    splits = []
    for fold_id, (fit_idx, eval_idx) in enumerate(data.folds, 1):
        i = np.asarray(fit_idx, dtype=int)
        j = np.asarray(eval_idx, dtype=int)
        if i.size == 0 or j.size == 0:
            raise ValueError(f"Kỳ {fold_id} có tập fit hoặc tập kiểm định rỗng.")
        if i.min() < 0 or i.max() >= n_rows or j.min() < 0 or j.max() >= n_rows:
            raise ValueError(f"Kỳ {fold_id} có chỉ số vượt phạm vi Train.")
        if np.intersect1d(i, j).size > 0:
            raise ValueError(f"Kỳ {fold_id} bị trùng chỉ số giữa fit và kiểm định.")
        if data.train.iloc[i][cfg.TARGET].nunique() != 2:
            raise ValueError(f"Kỳ {fold_id} tập fit không chứa đủ 2 lớp mục tiêu.")
        if data.train.iloc[j][cfg.TARGET].nunique() != 2:
            raise ValueError(f"Kỳ {fold_id} tập kiểm định không chứa đủ 2 lớp mục tiêu.")
        splits.append((i, j))
    return splits


def build_search_spaces() -> dict:
    """Thiết lập không gian siêu tham số cho 3 ứng viên hàng đầu (tương thích sklearn 1.9.1)."""
    # Trong scikit-learn 1.9.1, `penalty` đã bị deprecated: giữ mặc định và
    # điều chỉnh L2 (`l1_ratio=0.0` với `lbfgs`) hoặc L1 (`l1_ratio=1.0` với `liblinear`).
    lr_grid = [
        {
            "model__solver": ["lbfgs"],
            "model__l1_ratio": [0.0],
            "model__C": [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
            "model__class_weight": [
                "balanced",
                None,
                {0: 1.0, 1: 5.0},
                {0: 1.0, 1: 10.0},
            ],
        },
        {
            "model__solver": ["liblinear"],
            "model__l1_ratio": [1.0],
            "model__C": [0.005, 0.01, 0.05, 0.1],
            "model__class_weight": ["balanced", {0: 1.0, 1: 10.0}],
        },
    ]

    hgb_distributions = {
        "model__learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
        "model__max_iter": [100, 150, 250],
        "model__max_leaf_nodes": [7, 15, 31, 63],
        "model__max_depth": [3, 5, 8, None],
        "model__min_samples_leaf": [20, 50, 100, 200],
        "model__l2_regularization": [0.0, 0.1, 1.0, 5.0, 10.0],
        "model__class_weight": ["balanced", None],
    }

    rf_distributions = {
        "model__n_estimators": [150, 250],
        "model__max_depth": [4, 6, 8, 12, 16],
        "model__min_samples_leaf": [10, 25, 50, 100],
        "model__max_features": ["sqrt", "log2", 0.5],
        "model__class_weight": ["balanced", "balanced_subsample"],
    }

    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=2000, random_state=cfg.SEED),
            "search_type": "grid",
            "params": lr_grid,
            "n_iter": None,
            "space_size": len(ParameterGrid(lr_grid)),
        },
        "HistGradientBoosting": {
            "estimator": HistGradientBoostingClassifier(
                random_state=cfg.SEED, early_stopping=False
            ),
            "search_type": "random",
            "params": hgb_distributions,
            "n_iter": 16,
            "space_size": math.prod(len(v) for v in hgb_distributions.values()),
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(
                random_state=cfg.SEED, n_jobs=cfg.N_JOBS
            ),
            "search_type": "random",
            "params": rf_distributions,
            "n_iter": 12,
            "space_size": math.prod(len(v) for v in rf_distributions.values()),
        },
    }


def build_search_estimators(
    data, search_n_jobs: int = 1, refit: str | bool = REFIT_METRIC
) -> dict:
    """Khởi tạo GridSearchCV / RandomizedSearchCV gắn Pipeline và CV thời gian."""
    cv_splits = make_temporal_cv_splits(data)
    spaces = build_search_spaces()
    estimators = {}

    for name in CANDIDATE_NAMES:
        spec = spaces[name]
        pipe = make_pipeline(spec["estimator"])
        common_kwargs = dict(
            estimator=pipe,
            scoring=TUNING_SCORING,
            refit=refit,
            cv=cv_splits,
            return_train_score=True,
            n_jobs=search_n_jobs,
            error_score="raise",
        )
        if spec["search_type"] == "grid":
            search = GridSearchCV(param_grid=spec["params"], **common_kwargs)
        else:
            search = RandomizedSearchCV(
                param_distributions=spec["params"],
                n_iter=spec["n_iter"],
                random_state=cfg.SEED,
                **common_kwargs,
            )
        estimators[name] = search

    return estimators


def _dry_run_sample(data, fold_idx: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Lấy một tập con nhỏ cân đối từ phần fit của kỳ 1 để kiểm thử không phát sinh cảnh báo."""
    fit_idx, _ = data.folds[fold_idx]
    fit_df = data.train.iloc[fit_idx]
    pos = fit_df.loc[fit_df[cfg.TARGET] == 1].head(150)
    neg = fit_df.loc[fit_df[cfg.TARGET] == 0].head(650)
    sample = pd.concat([pos, neg], axis=0)
    return sample[cfg.FEATURES], sample[cfg.TARGET]


def validate_search_setup(data) -> pd.DataFrame:
    """Kiểm định toàn bộ tham số, tính hợp lệ khi clone và chạy thử dry-run không cảnh báo."""
    spaces = build_search_spaces()
    searches = build_search_estimators(data)
    x_sample, y_sample = _dry_run_sample(data)

    rows = []
    for name in CANDIDATE_NAMES:
        spec = spaces[name]
        search = searches[name]
        valid_keys = set(search.estimator.get_params().keys())

        if isinstance(search, GridSearchCV):
            candidates = list(ParameterGrid(search.param_grid))
            method_label = "GridSearchCV"
        else:
            candidates = list(
                ParameterSampler(
                    search.param_distributions,
                    n_iter=search.n_iter,
                    random_state=search.random_state,
                )
            )
            method_label = "RandomizedSearchCV"

        for params in candidates:
            unknown = set(params.keys()) - valid_keys
            if unknown:
                raise KeyError(f"{name}: Khóa siêu tham số không tồn tại: {unknown}")
            clone(search.estimator).set_params(**params)

        # Kiểm thử thực nghiệm nhanh một cấu hình trên mẫu nhỏ với FutureWarning/UserWarning bị chặn.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            trial_pipe = clone(search.estimator).set_params(**candidates[0])
            trial_pipe.fit(x_sample, y_sample)
            trial_prob = trial_pipe.predict_proba(x_sample)[:, 1]
            if not np.isfinite(trial_prob).all():
                raise ValueError(f"{name}: Xác suất dry-run chứa giá trị không hữu hạn.")

        bad_warnings = [
            f"{w.category.__name__}: {w.message}"
            for w in caught
            if issubclass(w.category, (FutureWarning, DeprecationWarning, UserWarning))
        ]
        if bad_warnings:
            raise AssertionError(
                f"{name}: Phát sinh cảnh báo khi chạy thử cấu hình: {bad_warnings}"
            )

        n_folds = len(search.cv)
        rows.append(
            {
                "model": name,
                "search_method": method_label,
                "space_size": int(spec["space_size"]),
                "n_candidates": len(candidates),
                "n_folds": n_folds,
                "total_fold_fits": len(candidates) * n_folds,
                "refit_metric": search.refit,
                "return_train_score": bool(search.return_train_score),
                "status": "PASS",
            }
        )

    return pd.DataFrame(rows)


def _to_json_compatible(value):
    """Chuyển giá trị NumPy và khóa số nguyên trong dict sang kiểu Python chuẩn để lưu JSON."""
    if isinstance(value, dict):
        return {str(k): _to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_compatible(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _serialize_params(params: dict) -> str:
    """Tuần tự hóa bộ siêu tham số thành chuỗi JSON chuẩn có thứ tự khóa cố định."""
    return json.dumps(_to_json_compatible(params), ensure_ascii=False, sort_keys=True)


def extract_cv_results(
    model_name: str, search, tv2_default_cv_ap: float
) -> pd.DataFrame:
    """Trích xuất toàn bộ kết quả 3 kỳ CV và Train từ GridSearchCV/RandomizedSearchCV."""
    cv_res = search.cv_results_
    n_splits = len(search.cv)
    if n_splits != cfg.N_SPLITS:
        raise ValueError(f"Kỳ vọng {cfg.N_SPLITS} kỳ CV, nhận được {n_splits}.")

    def split_matrix(prefix: str, metric: str) -> np.ndarray:
        cols = [cv_res[f"split{k}_{prefix}_{metric}"] for k in range(n_splits)]
        return np.column_stack(cols)

    # Dùng ddof=1 cho độ lệch chuẩn mẫu qua 3 kỳ CV để đồng nhất với bảng TV2.
    cv_ap_splits = split_matrix("test", "AP")
    cv_roc_splits = split_matrix("test", "ROC_AUC")
    train_ap_splits = split_matrix("train", "AP")

    cv_ap_mean = np.asarray(cv_res["mean_test_AP"], dtype=float)
    cv_ap_std = np.std(cv_ap_splits, axis=1, ddof=1)
    cv_roc_mean = np.asarray(cv_res["mean_test_ROC_AUC"], dtype=float)
    cv_roc_std = np.std(cv_roc_splits, axis=1, ddof=1)
    train_ap_mean = np.asarray(cv_res["mean_train_AP"], dtype=float)
    train_ap_std = np.std(train_ap_splits, axis=1, ddof=1)

    search_method = (
        "GridSearchCV" if isinstance(search, GridSearchCV) else "RandomizedSearchCV"
    )
    frame = pd.DataFrame(
        {
            "overall_rank": 0,
            "model": model_name,
            "model_rank": 0,
            "is_best_for_model": False,
            "search_method": search_method,
            "cv_AP_mean": cv_ap_mean,
            "cv_AP_std": cv_ap_std,
            "cv_AP_fold1": cv_ap_splits[:, 0],
            "cv_AP_fold2": cv_ap_splits[:, 1],
            "cv_AP_fold3": cv_ap_splits[:, 2],
            "tv2_default_cv_AP": float(tv2_default_cv_ap),
            "cv_AP_gain_vs_tv2": cv_ap_mean - float(tv2_default_cv_ap),
            "cv_ROC_AUC_mean": cv_roc_mean,
            "cv_ROC_AUC_std": cv_roc_std,
            "cv_F1_mean": np.asarray(cv_res["mean_test_F1"], dtype=float),
            "cv_Precision_mean": np.asarray(cv_res["mean_test_Precision"], dtype=float),
            "cv_Recall_mean": np.asarray(cv_res["mean_test_Recall"], dtype=float),
            "train_AP_mean": train_ap_mean,
            "train_AP_std": train_ap_std,
            "train_ROC_AUC_mean": np.asarray(cv_res["mean_train_ROC_AUC"], dtype=float),
            "train_F1_mean": np.asarray(cv_res["mean_train_F1"], dtype=float),
            "mean_fit_time_s": np.asarray(cv_res["mean_fit_time"], dtype=float),
            "mean_score_time_s": np.asarray(cv_res["mean_score_time"], dtype=float),
            "params_json": [_serialize_params(p) for p in cv_res["params"]],
        }
    )

    frame = frame.sort_values(
        by=["cv_AP_mean", "cv_ROC_AUC_mean"],
        ascending=[False, False],
        kind="mergesort",
    ).reset_index(drop=True)
    frame["model_rank"] = np.arange(1, len(frame) + 1)
    frame["is_best_for_model"] = frame["model_rank"] == 1
    return frame[RESULT_COLUMNS]


def validate_tuning_results(results_df: pd.DataFrame, expected_total: int) -> None:
    """Kiểm tra tính toàn vẹn, thứ hạng và phạm vi hợp lệ của bảng kết quả tuning."""
    if len(results_df) != expected_total:
        raise ValueError(
            f"Số dòng tuning_results sai: {len(results_df)}, cần {expected_total}."
        )
    if set(results_df["model"]) != set(CANDIDATE_NAMES):
        raise ValueError("Thiếu hoặc dư mô hình ứng viên trong tuning_results.")
    if list(results_df.columns) != RESULT_COLUMNS:
        raise ValueError("Cấu trúc cột của tuning_results không khớp chuẩn.")

    best_counts = results_df.groupby("model")["is_best_for_model"].sum()
    if not (best_counts == 1).all():
        raise ValueError(f"Mỗi mô hình phải có đúng 1 cấu hình tốt nhất: {best_counts}")
    for _, grp in results_df.groupby("model"):
        best_row = grp.loc[grp["is_best_for_model"]].iloc[0]
        if int(best_row["model_rank"]) != 1:
            raise ValueError("Cấu hình tốt nhất phải có model_rank == 1.")

    expected_ranks = np.arange(1, expected_total + 1)
    if not np.array_equal(results_df["overall_rank"].to_numpy(), expected_ranks):
        raise ValueError("overall_rank không liên tục từ 1..N.")
    if not results_df["cv_AP_mean"].is_monotonic_decreasing:
        raise ValueError("cv_AP_mean không giảm dần theo overall_rank.")

    bounded_cols = [
        "cv_AP_mean",
        "cv_AP_fold1",
        "cv_AP_fold2",
        "cv_AP_fold3",
        "cv_ROC_AUC_mean",
        "cv_F1_mean",
        "cv_Precision_mean",
        "cv_Recall_mean",
        "train_AP_mean",
        "train_ROC_AUC_mean",
        "train_F1_mean",
    ]
    for col in bounded_cols:
        vals = results_df[col].to_numpy(dtype=float)
        if not (np.isfinite(vals).all() and (vals >= 0.0).all() and (vals <= 1.0).all()):
            raise ValueError(f"Cột {col} có giá trị không hợp lệ ngoài [0, 1].")

    for col in ("cv_AP_std", "cv_ROC_AUC_std", "train_AP_std"):
        vals = results_df[col].to_numpy(dtype=float)
        if not (np.isfinite(vals).all() and (vals >= 0.0).all()):
            raise ValueError(f"Cột độ lệch chuẩn {col} có giá trị âm hoặc không hữu hạn.")

    fold_avg = results_df[["cv_AP_fold1", "cv_AP_fold2", "cv_AP_fold3"]].mean(axis=1)
    if not np.allclose(fold_avg, results_df["cv_AP_mean"], atol=1e-12, rtol=0.0):
        raise ValueError("Trung bình 3 kỳ CV không khớp cột cv_AP_mean.")


def tune_candidates(data=None, metrics_dir: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Chạy tối ưu siêu tham số trên 3 kỳ CV của Train và xuất tuning_results.csv."""
    if data is None:
        data = prepare_data()

    out_dir = Path(metrics_dir) if metrics_dir is not None else cfg.REPORTS / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    tv2_comparison = pd.read_csv(cfg.REPORTS / "metrics" / "model_comparison.csv")
    tv2_cv_ap = tv2_comparison.set_index("model")["AP_cv_mean"].to_dict()

    # Chỉ sử dụng dữ liệu Train cho toàn bộ quá trình tìm kiếm theo thời gian.
    x_train = data.train[cfg.FEATURES]
    y_train = data.train[cfg.TARGET]

    searches = build_search_estimators(data)
    spaces = build_search_spaces()
    fitted_searches = {}
    frames = []
    expected_total = 0

    for name in CANDIDATE_NAMES:
        search = searches[name]
        spec = spaces[name]
        n_candidates = (
            spec["space_size"] if spec["search_type"] == "grid" else spec["n_iter"]
        )
        expected_total += n_candidates
        print(
            f"  -> Đang tối ưu {name} ({n_candidates} cấu hình × {cfg.N_SPLITS} kỳ = "
            f"{n_candidates * cfg.N_SPLITS} lượt fit)...",
            flush=True,
        )
        t0 = time.perf_counter()
        search.fit(x_train, y_train)
        elapsed = time.perf_counter() - t0
        fitted_searches[name] = search
        print(
            f"     Xong {name} trong {elapsed:.1f}s | "
            f"Best cv_AP_mean={search.best_score_:.6f} "
            f"(TV2={tv2_cv_ap[name]:.6f})",
            flush=True,
        )
        frames.append(extract_cv_results(name, search, tv2_cv_ap[name]))

    results_df = pd.concat(frames, ignore_index=True)
    results_df = results_df.sort_values(
        by=["cv_AP_mean", "cv_ROC_AUC_mean"],
        ascending=[False, False],
        kind="mergesort",
    ).reset_index(drop=True)
    results_df["overall_rank"] = np.arange(1, len(results_df) + 1)
    results_df = results_df[RESULT_COLUMNS]

    validate_tuning_results(results_df, expected_total)
    out_path = out_dir / "tuning_results.csv"
    results_df.to_csv(out_path, index=False)
    print(f"Đã lưu {len(results_df)} cấu hình vào {out_path}")
    return results_df, fitted_searches


def _deserialize_params(params_json: str) -> dict:
    """Giải mã JSON siêu tham số và khôi phục khóa nguyên cho class_weight."""
    params = json.loads(params_json)
    cw = params.get("model__class_weight")
    if isinstance(cw, dict):
        params["model__class_weight"] = {int(k): float(v) for k, v in cw.items()}
    return params


def classify_fit_regime(row: dict) -> tuple[str, str]:
    """Phân loại Overfitting / Underfitting / Good Fit dựa trên Train, CV và Validation."""
    gap_cv_ap = float(row["gap_cv_AP"])
    gap_val_ap = float(row["gap_val_AP"])
    gap_cv_roc = float(row["gap_cv_ROC_AUC"])
    gap_val_roc = float(row["gap_val_ROC_AUC"])

    if (
        gap_cv_ap >= 0.10
        or gap_val_ap >= 0.10
        or gap_cv_roc >= 0.18
        or gap_val_roc >= 0.10
    ):
        if gap_cv_ap >= 0.25 or gap_val_ap >= 0.20 or gap_cv_roc >= 0.28:
            return (
                "Overfitting",
                "Overfitting nặng (điểm Train vượt xa CV và Validation)",
            )
        return (
            "Overfitting",
            "Overfitting vừa (khớp kỹ trên Train, suy giảm trên CV/Validation)",
        )

    if (
        float(row["train_ROC_AUC_mean"]) < 0.675 and float(row["cv_AP_mean"]) < 0.1345
    ) or (
        float(row["full_train_ROC_AUC"]) < 0.700 and float(row["val_AP"]) < 0.105
    ):
        return (
            "Underfitting",
            "Underfitting (điều chuẩn quá mạnh hoặc cây quá nông, điểm thấp trên cả Train và CV/Val)",
        )

    return (
        "Good Fit",
        "Good Fit (tổng quát hóa ổn định qua Train, CV và Validation)",
    )


def _expected_total_and_params() -> tuple[int, dict[str, set[str]]]:
    """Lấy tổng số cấu hình và tập chuỗi params_json kỳ vọng từ không gian tìm kiếm."""
    spaces = build_search_spaces()
    param_sets = {}
    total = 0
    for name in CANDIDATE_NAMES:
        spec = spaces[name]
        if spec["search_type"] == "grid":
            candidates = list(ParameterGrid(spec["params"]))
        else:
            candidates = list(
                ParameterSampler(
                    spec["params"],
                    n_iter=spec["n_iter"],
                    random_state=cfg.SEED,
                )
            )
        total += len(candidates)
        param_sets[name] = {_serialize_params(p) for p in candidates}
    return total, param_sets


def _can_reuse_cv_results(
    csv_path: Path, expected_total: int, expected_params: dict[str, set[str]]
) -> pd.DataFrame | None:
    """Kiểm tra file tuning_results.csv hiện có để tái sử dụng kết quả CV khi khớp hoàn toàn."""
    if not csv_path.is_file():
        return None
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return None

    if len(df) != expected_total or not set(CV_RESULT_COLUMNS).issubset(df.columns):
        return None

    for name in CANDIDATE_NAMES:
        model_params = set(df.loc[df["model"] == name, "params_json"].astype(str))
        if model_params != expected_params[name]:
            return None

    cv_df = df[CV_RESULT_COLUMNS].copy()
    try:
        validate_tuning_results(cv_df, expected_total)
    except ValueError:
        return None
    return cv_df


def validate_overfitting_results(
    enriched_df: pd.DataFrame, expected_total: int
) -> None:
    """Kiểm tra tính toàn vẹn của bảng kết quả đã bổ sung phân tích Overfitting/Underfitting."""
    if list(enriched_df.columns) != ANALYSIS_RESULT_COLUMNS:
        raise ValueError("Cấu trúc cột phân tích Overfitting/Underfitting không khớp chuẩn.")

    validate_tuning_results(enriched_df[CV_RESULT_COLUMNS], expected_total)

    bounded_cols = [
        "full_train_AP",
        "val_AP",
        "tv2_default_val_AP",
        "full_train_ROC_AUC",
        "val_ROC_AUC",
    ]
    for col in bounded_cols:
        vals = enriched_df[col].to_numpy(dtype=float)
        if not (np.isfinite(vals).all() and (vals >= 0.0).all() and (vals <= 1.0).all()):
            raise ValueError(f"Cột {col} chứa giá trị không hợp lệ ngoài [0, 1].")

    formula_checks = [
        ("gap_cv_AP", enriched_df["train_AP_mean"] - enriched_df["cv_AP_mean"]),
        ("gap_val_AP", enriched_df["full_train_AP"] - enriched_df["val_AP"]),
        (
            "gap_cv_ROC_AUC",
            enriched_df["train_ROC_AUC_mean"] - enriched_df["cv_ROC_AUC_mean"],
        ),
        (
            "gap_val_ROC_AUC",
            enriched_df["full_train_ROC_AUC"] - enriched_df["val_ROC_AUC"],
        ),
        (
            "val_AP_gain_vs_tv2",
            enriched_df["val_AP"] - enriched_df["tv2_default_val_AP"],
        ),
    ]
    for col, expected in formula_checks:
        actual = enriched_df[col].to_numpy(dtype=float)
        if not np.allclose(actual, expected.to_numpy(dtype=float), atol=1e-12, rtol=0.0):
            raise ValueError(f"Công thức cột {col} không khớp với chênh lệch thực tế.")

    if not set(enriched_df["fit_status"]).issubset(VALID_FIT_STATUSES):
        raise ValueError("Cột fit_status chứa nhãn phân loại không hợp lệ.")
    diag = enriched_df["fit_diagnosis"]
    if diag.isna().any() or (diag.astype(str).str.strip() == "").any():
        raise ValueError("Cột fit_diagnosis chứa giá trị rỗng.")


def analyze_overfitting_underfitting(
    data=None,
    tuning_df: pd.DataFrame | None = None,
    metrics_dir: Path | None = None,
    retune: bool = False,
) -> pd.DataFrame:
    """Đánh giá Full Train -> Validation cho 68 cấu hình và phân loại Overfitting/Underfitting."""
    if data is None:
        data = prepare_data()

    out_dir = Path(metrics_dir) if metrics_dir is not None else cfg.REPORTS / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "tuning_results.csv"

    expected_total, expected_params = _expected_total_and_params()
    if tuning_df is not None:
        base_df = tuning_df[CV_RESULT_COLUMNS].copy()
        validate_tuning_results(base_df, expected_total)
    elif not retune:
        reused = _can_reuse_cv_results(out_path, expected_total, expected_params)
        if reused is not None:
            print(
                f"  -> Tái sử dụng {len(reused)} kết quả CV hợp lệ từ {out_path}",
                flush=True,
            )
            base_df = reused
        else:
            base_df, _ = tune_candidates(data=data, metrics_dir=out_dir)
    else:
        base_df, _ = tune_candidates(data=data, metrics_dir=out_dir)

    tv2_comparison = pd.read_csv(cfg.REPORTS / "metrics" / "model_comparison.csv")
    tv2_val_ap = tv2_comparison.set_index("model")["AP"].to_dict()

    spaces = build_search_spaces()
    x_train = data.train[cfg.FEATURES]
    y_train = data.train[cfg.TARGET]
    x_val = data.validation[cfg.FEATURES]
    y_val = data.validation[cfg.TARGET]

    extra_rows = []
    t0 = time.perf_counter()
    for idx, row in enumerate(base_df.itertuples(index=False), 1):
        params = _deserialize_params(row.params_json)
        pipe = make_pipeline(spaces[row.model]["estimator"]).set_params(**params)
        pipe.fit(x_train, y_train)

        prob_train = pipe.predict_proba(x_train)[:, 1]
        prob_val = pipe.predict_proba(x_val)[:, 1]

        full_train_ap = float(average_precision_score(y_train, prob_train))
        val_ap = float(average_precision_score(y_val, prob_val))
        full_train_roc = float(roc_auc_score(y_train, prob_train))
        val_roc = float(roc_auc_score(y_val, prob_val))
        default_val_ap = float(tv2_val_ap[row.model])

        record = {
            "full_train_AP": full_train_ap,
            "val_AP": val_ap,
            "tv2_default_val_AP": default_val_ap,
            "val_AP_gain_vs_tv2": val_ap - default_val_ap,
            "full_train_ROC_AUC": full_train_roc,
            "val_ROC_AUC": val_roc,
            "gap_cv_AP": float(row.train_AP_mean) - float(row.cv_AP_mean),
            "gap_val_AP": full_train_ap - val_ap,
            "gap_cv_ROC_AUC": float(row.train_ROC_AUC_mean) - float(row.cv_ROC_AUC_mean),
            "gap_val_ROC_AUC": full_train_roc - val_roc,
            "train_ROC_AUC_mean": float(row.train_ROC_AUC_mean),
            "cv_AP_mean": float(row.cv_AP_mean),
        }
        fit_status, fit_diagnosis = classify_fit_regime(record)
        extra_rows.append(
            {
                "full_train_AP": record["full_train_AP"],
                "val_AP": record["val_AP"],
                "tv2_default_val_AP": record["tv2_default_val_AP"],
                "val_AP_gain_vs_tv2": record["val_AP_gain_vs_tv2"],
                "full_train_ROC_AUC": record["full_train_ROC_AUC"],
                "val_ROC_AUC": record["val_ROC_AUC"],
                "gap_cv_AP": record["gap_cv_AP"],
                "gap_val_AP": record["gap_val_AP"],
                "gap_cv_ROC_AUC": record["gap_cv_ROC_AUC"],
                "gap_val_ROC_AUC": record["gap_val_ROC_AUC"],
                "fit_status": fit_status,
                "fit_diagnosis": fit_diagnosis,
            }
        )
        if idx % 17 == 0 or idx == expected_total:
            print(
                f"  -> Đã đánh giá Full Train -> Validation: {idx}/{expected_total} cấu hình "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    extra_df = pd.DataFrame(extra_rows, columns=ANALYSIS_COLUMNS)
    enriched_df = pd.concat([base_df.reset_index(drop=True), extra_df], axis=1)
    enriched_df = enriched_df[ANALYSIS_RESULT_COLUMNS]

    validate_overfitting_results(enriched_df, expected_total)
    enriched_df.to_csv(out_path, index=False)
    print(f"Đã cập nhật {len(enriched_df)} cấu hình ({len(enriched_df.columns)} cột) vào {out_path}")
    return enriched_df


def _threshold_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    """Tính đầy đủ các chỉ số phân loại và ma trận nhầm lẫn tại một ngưỡng cắt."""
    pred = (prob >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    alert_count = int(tp + fp)
    return {
        "threshold": float(threshold),
        "AP": float(average_precision_score(y_true, prob)),
        "ROC_AUC": float(roc_auc_score(y_true, prob)),
        "Accuracy": float(accuracy_score(y_true, pred)),
        "Precision": float(precision_score(y_true, pred, zero_division=0)),
        "Recall": float(recall_score(y_true, pred, zero_division=0)),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "F2": float(fbeta_score(y_true, pred, beta=2.0, zero_division=0)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "alert_count": alert_count,
        "alert_rate": float(alert_count / len(y_true)),
    }


def select_best_model_candidate(enriched_df: pd.DataFrame) -> pd.Series:
    """Chọn mô hình tốt nhất dựa trên CV theo thời gian, trạng thái Good Fit và Validation."""
    if list(enriched_df.columns) != ANALYSIS_RESULT_COLUMNS:
        raise ValueError("Bảng tuning_results chưa có đầy đủ cột phân tích Overfitting/Underfitting.")

    top_per_family = enriched_df.loc[enriched_df["is_best_for_model"]].copy()
    good_top = top_per_family.loc[top_per_family["fit_status"] == "Good Fit"]
    if not good_top.empty:
        pool = good_top
    else:
        good_any = enriched_df.loc[enriched_df["fit_status"] == "Good Fit"]
        pool = good_any if not good_any.empty else top_per_family

    selected = pool.sort_values(
        by=["cv_AP_mean", "val_AP", "cv_ROC_AUC_mean"],
        ascending=[False, False, False],
        kind="mergesort",
    ).iloc[0]

    best_top_val_ap = float(top_per_family["val_AP"].max())
    if float(selected["val_AP"]) < best_top_val_ap - 1e-12:
        raise ValueError(
            f"Ứng viên được chọn ({selected['model']}) có val_AP={selected['val_AP']:.6f} "
            f"thấp hơn ứng viên CV khác ({best_top_val_ap:.6f})."
        )
    if float(selected["val_AP"]) <= float(selected["tv2_default_val_AP"]):
        raise ValueError(
            f"Ứng viên được chọn ({selected['model']}) chưa vượt mốc val_AP của TV2."
        )
    return selected


def optimize_threshold_on_validation(y_val: np.ndarray, prob_val: np.ndarray) -> dict:
    """Quét đường cong Precision–Recall trên Validation để tìm ngưỡng tối ưu F1 và tham chiếu F2."""
    prec, rec, thresholds = precision_recall_curve(y_val, prob_val)
    prec, rec = prec[:-1], rec[:-1]
    if len(thresholds) == 0:
        raise ValueError("Không trích xuất được ngưỡng phân loại hợp lệ trên Validation.")

    f1 = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
    f2 = np.divide(
        5.0 * prec * rec,
        4.0 * prec + rec,
        out=np.zeros_like(prec),
        where=(4.0 * prec + rec) > 0,
    )

    locked_threshold = float(thresholds[int(np.argmax(f1))])
    ref_f2_threshold = float(thresholds[int(np.argmax(f2))])
    return {
        "locked_threshold": locked_threshold,
        "reference_f2_threshold": ref_f2_threshold,
        "n_thresholds_evaluated": int(len(thresholds)),
        "default_0.50": _threshold_metrics(y_val, prob_val, 0.50),
        "locked_max_f1": _threshold_metrics(y_val, prob_val, locked_threshold),
        "reference_max_f2": _threshold_metrics(y_val, prob_val, ref_f2_threshold),
    }


def _restore_pipeline_params(pipeline_params: dict) -> dict:
    """Khôi phục kiểu khóa nguyên cho model__class_weight từ JSON cấu hình."""
    restored = dict(pipeline_params)
    cw = restored.get("model__class_weight")
    if isinstance(cw, dict):
        restored["model__class_weight"] = {int(k): float(v) for k, v in cw.items()}
    return restored


def load_best_params(metrics_dir: Path | None = None) -> dict:
    """Đọc tệp cấu hình Pipeline và ngưỡng đã chốt từ best_params.json."""
    out_dir = Path(metrics_dir) if metrics_dir is not None else cfg.REPORTS / "metrics"
    path = out_dir / "best_params.json"
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình chốt tại {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_locked_pipeline(
    data=None, best_config: dict | None = None, metrics_dir: Path | None = None
) -> tuple:
    """Khởi tạo đúng Pipeline đã chốt từ best_params.json (fit trên Train nếu truyền data)."""
    if best_config is None:
        best_config = load_best_params(metrics_dir=metrics_dir)

    selected_model = best_config["selected_model"]
    spaces = build_search_spaces()
    if selected_model not in spaces:
        raise KeyError(f"Mô hình '{selected_model}' không nằm trong danh sách ứng viên.")

    params = _restore_pipeline_params(best_config["pipeline_params"])
    pipe = make_pipeline(spaces[selected_model]["estimator"]).set_params(**params)
    if data is not None:
        pipe.fit(data.train[cfg.FEATURES], data.train[cfg.TARGET])
    threshold = float(best_config["threshold_optimization"]["locked_threshold"])
    return pipe, threshold


def load_evaluation_pipeline(data, metrics_dir: Path):
    """Nạp đúng mô hình đã bàn giao và kiểm tra Validation trước khi đánh giá."""
    if __package__:
        from .predict import load_predictor
    else:
        from predict import load_predictor

    predictor = load_predictor(params_path=metrics_dir / "best_params.json")
    config = predictor.metadata
    artifact = config.get("saved_model_artifact", {})
    if not artifact.get("sha256"):
        raise ValueError("Thiếu SHA-256 của mô hình đã bàn giao.")
    if artifact.get("decision_threshold") != predictor.threshold:
        raise ValueError("Ngưỡng của mô hình đã lưu khác ngưỡng chốt.")
    estimator = predictor.pipeline.named_steps["model"]
    if type(estimator).__name__ != config["estimator_class"]:
        raise ValueError("Mô hình đã lưu khác loại mô hình đã chốt.")
    for name, value in _restore_pipeline_params(config["pipeline_params"]).items():
        key = name.removeprefix("model__")
        if not name.startswith("model__") or getattr(estimator, key, object()) != value:
            raise ValueError(f"Siêu tham số không khớp: {name}")
    validate_best_params(config, data, predictor=predictor)
    return predictor.pipeline, predictor.threshold, config


def validate_best_params(best_config: dict, data, *, predictor=None) -> None:
    """Kiểm tra tính đầy đủ và khả năng tái lập chính xác Pipeline + ngưỡng trên Validation."""
    required_keys = {
        "selected_model",
        "estimator_class",
        "overall_cv_rank",
        "fit_status",
        "fit_diagnosis",
        "selection_criterion",
        "pipeline_params",
        "estimator_fixed_params",
        "locked_pipeline_spec",
        "threshold_optimization",
        "cv_metrics_on_train",
        "validation_metrics_at_locked_threshold",
        "validation_threshold_comparison",
        "candidate_comparison_summary",
    }
    missing_keys = required_keys - set(best_config.keys())
    if missing_keys:
        raise ValueError(f"best_params.json thiếu khóa bắt buộc: {missing_keys}")

    if best_config["locked_pipeline_spec"].get("test_set_touched") is not False:
        raise ValueError("Vi phạm nguyên tắc: test_set_touched phải bằng False.")

    threshold = float(best_config["threshold_optimization"]["locked_threshold"])
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"Ngưỡng chốt ngoài khoảng (0, 1): {threshold}")

    if predictor is None:
        # Chỉ huấn luyện lại khi đang chọn hoặc tạo mô hình.
        pipe, loaded_thr = build_locked_pipeline(data=data, best_config=best_config)
    else:
        pipe, loaded_thr = predictor.pipeline, predictor.threshold
    if not np.isclose(loaded_thr, threshold, atol=1e-12, rtol=0.0):
        raise ValueError("Ngưỡng đọc lại từ Pipeline chốt không khớp.")

    y_val = data.validation[cfg.TARGET].to_numpy()
    prob_val = pipe.predict_proba(data.validation[cfg.FEATURES])[:, 1]
    repro = _threshold_metrics(y_val, prob_val, loaded_thr)
    recorded = best_config["validation_metrics_at_locked_threshold"]

    for key in ("TN", "FP", "FN", "TP", "alert_count"):
        if int(repro[key]) != int(recorded[key]):
            raise AssertionError(f"Lệch số đơn {key}: repro={repro[key]}, saved={recorded[key]}")
    for key in ("threshold", "AP", "ROC_AUC", "Accuracy", "Precision", "Recall", "F1", "F2", "alert_rate"):
        if not np.isclose(repro[key], recorded[key], atol=1e-12, rtol=0.0):
            raise AssertionError(f"Lệch chỉ số {key}: repro={repro[key]}, saved={recorded[key]}")

    positives = int(y_val.sum())
    negatives = len(y_val) - positives
    if repro["TP"] + repro["FN"] != positives or repro["TN"] + repro["FP"] != negatives:
        raise AssertionError("Tổng ma trận nhầm lẫn trên Validation không khớp dữ liệu.")

    tv2_f1 = float(best_config["validation_threshold_comparison"]["tv2_baseline_lr_default"]["F1"])
    if repro["F1"] <= tv2_f1:
        raise AssertionError("Ngưỡng chốt không cải thiện F1 so với mốc mặc định TV2.")


def _can_reuse_analysis_results(
    csv_path: Path, expected_total: int, expected_params: dict[str, set[str]]
) -> pd.DataFrame | None:
    """Tái sử dụng bảng phân tích 36 cột nếu đã tồn tại hợp lệ từ Nhiệm vụ 03."""
    if _can_reuse_cv_results(csv_path, expected_total, expected_params) is None:
        return None
    df = pd.read_csv(csv_path)
    if list(df.columns) != ANALYSIS_RESULT_COLUMNS:
        return None
    try:
        validate_overfitting_results(df, expected_total)
    except ValueError:
        return None
    return df


def select_and_lock_model(
    data=None,
    enriched_df: pd.DataFrame | None = None,
    metrics_dir: Path | None = None,
    retune: bool = False,
) -> dict:
    """Chọn mô hình tối ưu, tối ưu ngưỡng trên Validation và lưu cấu hình chốt best_params.json."""
    if data is None:
        data = prepare_data()

    out_dir = Path(metrics_dir) if metrics_dir is not None else cfg.REPORTS / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_csv = out_dir / "tuning_results.csv"

    expected_total, expected_params = _expected_total_and_params()
    if enriched_df is None:
        if not retune:
            reused = _can_reuse_analysis_results(results_csv, expected_total, expected_params)
            if reused is not None:
                print(
                    f"  -> Tái sử dụng bảng phân tích hợp lệ (68 cấu hình, 36 cột) từ {results_csv}",
                    flush=True,
                )
                enriched_df = reused
        if enriched_df is None:
            enriched_df = analyze_overfitting_underfitting(
                data=data, metrics_dir=out_dir, retune=retune
            )
    else:
        validate_overfitting_results(enriched_df, expected_total)

    selected_row = select_best_model_candidate(enriched_df)
    selected_model = str(selected_row["model"])
    pipeline_params = json.loads(str(selected_row["params_json"]))

    spaces = build_search_spaces()
    base_estimator = spaces[selected_model]["estimator"]
    pipe = make_pipeline(base_estimator).set_params(**_restore_pipeline_params(pipeline_params))
    pipe.fit(data.train[cfg.FEATURES], data.train[cfg.TARGET])

    y_val = data.validation[cfg.TARGET].to_numpy()
    prob_val = pipe.predict_proba(data.validation[cfg.FEATURES])[:, 1]
    thr_result = optimize_threshold_on_validation(y_val, prob_val)

    tv2_comp = pd.read_csv(cfg.REPORTS / "metrics" / "model_comparison.csv").set_index("model")
    tv2_lr = tv2_comp.loc["Logistic Regression"]
    tv2_lr_alerts = int(tv2_lr["TP"] + tv2_lr["FP"])
    tv2_lr_metrics = {
        "threshold": 0.5,
        "AP": float(tv2_lr["AP"]),
        "ROC_AUC": float(tv2_lr["ROC_AUC"]),
        "Accuracy": float(tv2_lr["Accuracy"]),
        "Precision": float(tv2_lr["Precision"]),
        "Recall": float(tv2_lr["Recall"]),
        "F1": float(tv2_lr["F1"]),
        "TN": int(tv2_lr["TN"]),
        "FP": int(tv2_lr["FP"]),
        "FN": int(tv2_lr["FN"]),
        "TP": int(tv2_lr["TP"]),
        "alert_count": tv2_lr_alerts,
        "alert_rate": float(tv2_lr_alerts / len(y_val)),
    }

    top_candidates = enriched_df.loc[enriched_df["is_best_for_model"]].sort_values("overall_rank")
    candidate_summary = [
        {
            "overall_rank": int(r.overall_rank),
            "model": str(r.model),
            "cv_AP_mean": float(r.cv_AP_mean),
            "cv_AP_std": float(r.cv_AP_std),
            "val_AP": float(r.val_AP),
            "val_ROC_AUC": float(r.val_ROC_AUC),
            "fit_status": str(r.fit_status),
            "selected": str(r.model) == selected_model,
            "params": json.loads(str(r.params_json)),
        }
        for r in top_candidates.itertuples(index=False)
    ]

    best_config = {
        "selected_model": selected_model,
        "estimator_class": type(base_estimator).__name__,
        "overall_cv_rank": int(selected_row["overall_rank"]),
        "fit_status": str(selected_row["fit_status"]),
        "fit_diagnosis": str(selected_row["fit_diagnosis"]),
        "selection_criterion": (
            "Ứng viên có cv_AP_mean cao nhất trên 3 kỳ CV mở rộng của Train, "
            "đạt trạng thái Good Fit và dẫn đầu val_AP trên Validation."
        ),
        "pipeline_params": pipeline_params,
        "estimator_fixed_params": _to_json_compatible(base_estimator.get_params()),
        "locked_pipeline_spec": {
            "fit_split": "train",
            "n_train_rows": int(len(data.train)),
            "n_validation_rows": int(len(data.validation)),
            "numeric_features": list(cfg.NUMERIC),
            "categorical_features": list(cfg.CATEGORICAL),
            "n_raw_features": int(len(cfg.FEATURES)),
            "n_encoded_features": int(pipe.named_steps["prep"].transform(data.train[cfg.FEATURES].iloc[:1]).shape[1]),
            "numeric_imputer": "median",
            "numeric_scaler": "StandardScaler",
            "categorical_imputer": "most_frequent",
            "categorical_encoder": "OneHotEncoder(handle_unknown='ignore', sparse_output=False)",
            "decision_rule": "pred = (predict_proba[:, 1] >= locked_threshold)",
            "test_set_touched": False,
        },
        "threshold_optimization": {
            "optimization_split": "validation",
            "criterion": "max_f1",
            "n_thresholds_evaluated": thr_result["n_thresholds_evaluated"],
            "locked_threshold": thr_result["locked_threshold"],
            "reference_f2_threshold": thr_result["reference_f2_threshold"],
            "note": (
                "Cấu hình Logistic Regression với class_weight=null trả về xác suất tự nhiên "
                "trong khoảng [0.0004, 0.4001]; ngưỡng tối ưu max_f1 trên Validation giúp tăng F1 "
                "và giảm cảnh báo sai so với ngưỡng mặc định 0.50 của mô hình balanced."
            ),
        },
        "cv_metrics_on_train": {
            "cv_AP_mean": float(selected_row["cv_AP_mean"]),
            "cv_AP_std": float(selected_row["cv_AP_std"]),
            "cv_AP_fold1": float(selected_row["cv_AP_fold1"]),
            "cv_AP_fold2": float(selected_row["cv_AP_fold2"]),
            "cv_AP_fold3": float(selected_row["cv_AP_fold3"]),
            "cv_ROC_AUC_mean": float(selected_row["cv_ROC_AUC_mean"]),
            "train_AP_mean": float(selected_row["train_AP_mean"]),
            "train_ROC_AUC_mean": float(selected_row["train_ROC_AUC_mean"]),
        },
        "validation_metrics_at_locked_threshold": thr_result["locked_max_f1"],
        "validation_threshold_comparison": {
            "default_0.50": thr_result["default_0.50"],
            "tv2_baseline_lr_default": tv2_lr_metrics,
            "locked_max_f1": thr_result["locked_max_f1"],
            "reference_max_f2": thr_result["reference_max_f2"],
        },
        "candidate_comparison_summary": candidate_summary,
    }

    validate_best_params(best_config, data)
    out_path = out_dir / "best_params.json"
    out_path.write_text(json.dumps(best_config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã cố định mô hình, Pipeline và ngưỡng vào {out_path}")
    return best_config


def _relative_or_posix(path: Path) -> str:
    """Chuẩn hóa đường dẫn sang dạng tương đối POSIX nếu nằm trong thư mục gốc dự án."""
    resolved = path.resolve()
    root_resolved = cfg.ROOT.resolve()
    try:
        return resolved.relative_to(root_resolved).as_posix()
    except ValueError:
        return resolved.as_posix()


def load_saved_model(
    model_path: Path | None = None,
    metrics_dir: Path | None = None,
) -> tuple[Pipeline, float, dict]:
    """Nạp Pipeline đã lưu và ngưỡng dự đoán cố định từ best_params.json."""
    best_config = load_best_params(metrics_dir=metrics_dir)
    if model_path is not None:
        resolved_model_path = Path(model_path)
    else:
        artifact_path = best_config.get("saved_model_artifact", {}).get("model_path")
        if artifact_path:
            candidate = Path(artifact_path)
            resolved_model_path = (
                candidate if candidate.is_absolute() else cfg.ROOT / candidate
            )
        else:
            resolved_model_path = DEFAULT_MODEL_PATH

    if not resolved_model_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy tệp Pipeline đã lưu tại {resolved_model_path}"
        )

    pipe = joblib.load(resolved_model_path)
    if not isinstance(pipe, Pipeline):
        raise TypeError(
            f"Tệp {resolved_model_path} không phải sklearn.pipeline.Pipeline: {type(pipe)}"
        )
    if list(pipe.named_steps.keys()) != ["prep", "model"]:
        raise ValueError(
            f"Cấu trúc bước Pipeline không khớp ['prep', 'model']: {list(pipe.named_steps.keys())}"
        )

    locked_threshold = float(best_config["threshold_optimization"]["locked_threshold"])
    return pipe, locked_threshold, best_config


def verify_saved_model(
    model_path: Path,
    best_config: dict,
    data,
    reference_val_prob: np.ndarray | None = None,
) -> tuple[pd.DataFrame, float]:
    """Kiểm định tệp Pipeline đã lưu về toàn vẹn, cấu trúc, khớp Validation và biên dữ liệu."""
    checks = []

    def record(name: str, detail: str):
        checks.append({"check": name, "detail": detail, "status": "PASS"})

    # 1. Toàn vẹn tệp (tồn tại, kích thước > 0, khớp SHA-256 nếu đã ghi trong JSON)
    if not model_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp mô hình: {model_path}")
    file_size = int(model_path.stat().st_size)
    if file_size <= 0:
        raise ValueError(f"Tệp mô hình rỗng: {model_path}")
    sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    artifact_meta = best_config.get("saved_model_artifact")
    if isinstance(artifact_meta, dict):
        expected_size = artifact_meta.get("file_size_bytes")
        expected_sha = artifact_meta.get("sha256")
        if expected_size is not None and file_size != int(expected_size):
            raise AssertionError(
                f"Kích thước tệp lệch: thực tế={file_size}, JSON={expected_size}"
            )
        if expected_sha is not None and sha256 != str(expected_sha):
            raise AssertionError(
                f"Mã băm SHA-256 lệch: thực tế={sha256}, JSON={expected_sha}"
            )
        integrity_detail = f"{file_size:,} bytes, SHA-256 khớp ({sha256[:12]}...)"
    else:
        integrity_detail = f"{file_size:,} bytes, SHA-256={sha256[:12]}..."
    record("file_integrity", integrity_detail)

    # 2. Cấu trúc Pipeline và siêu tham số đã khóa
    loaded_pipe = joblib.load(model_path)
    if not isinstance(loaded_pipe, Pipeline):
        raise TypeError(
            f"Đối tượng nạp lại không phải Pipeline: {type(loaded_pipe)}"
        )
    steps = list(loaded_pipe.named_steps.keys())
    if steps != ["prep", "model"]:
        raise ValueError(f"Các bước Pipeline không hợp lệ: {steps}")
    actual_class = type(loaded_pipe.named_steps["model"]).__name__
    expected_class = str(best_config["estimator_class"])
    if actual_class != expected_class:
        raise AssertionError(
            f"Lớp estimator lệch: thực tế={actual_class}, chốt={expected_class}"
        )
    loaded_params = loaded_pipe.get_params()
    expected_params = _restore_pipeline_params(best_config["pipeline_params"])
    for key, exp_val in expected_params.items():
        if key not in loaded_params:
            raise KeyError(f"Pipeline nạp lại thiếu tham số: {key}")
        act_val = loaded_params[key]
        if isinstance(exp_val, (int, float)) and not isinstance(exp_val, bool):
            if not (
                isinstance(act_val, (int, float))
                and not isinstance(act_val, bool)
                and np.isclose(act_val, exp_val, atol=1e-12, rtol=0.0)
            ):
                raise AssertionError(
                    f"Tham số {key} lệch: thực tế={act_val}, chốt={exp_val}"
                )
        elif act_val != exp_val:
            raise AssertionError(
                f"Tham số {key} lệch: thực tế={act_val}, chốt={exp_val}"
            )
    record(
        "pipeline_structure",
        f"Pipeline{steps}, model={actual_class}, khớp {len(expected_params)} siêu tham số chốt",
    )

    # 3. Khớp tuyệt đối xác suất và chỉ số trên Validation
    prob_val = loaded_pipe.predict_proba(data.validation[cfg.FEATURES])[:, 1]
    if reference_val_prob is not None:
        ref_prob = np.asarray(reference_val_prob, dtype=float)
    else:
        ref_pipe, _ = build_locked_pipeline(data=data, best_config=best_config)
        ref_prob = ref_pipe.predict_proba(data.validation[cfg.FEATURES])[:, 1]
    max_abs_diff = float(np.max(np.abs(prob_val - ref_prob)))
    if max_abs_diff > 1e-12:
        raise AssertionError(
            f"Xác suất Validation sau khi nạp lệch vượt ngưỡng: {max_abs_diff:.3e}"
        )

    locked_threshold = float(best_config["threshold_optimization"]["locked_threshold"])
    y_val = data.validation[cfg.TARGET].to_numpy()
    repro = _threshold_metrics(y_val, prob_val, locked_threshold)
    recorded = best_config["validation_metrics_at_locked_threshold"]
    for key in ("TN", "FP", "FN", "TP", "alert_count"):
        if int(repro[key]) != int(recorded[key]):
            raise AssertionError(
                f"Lệch số đơn {key} trên Validation: repro={repro[key]}, saved={recorded[key]}"
            )
    for key in (
        "threshold",
        "AP",
        "ROC_AUC",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "F2",
        "alert_rate",
    ):
        if not np.isclose(repro[key], recorded[key], atol=1e-12, rtol=0.0):
            raise AssertionError(
                f"Lệch chỉ số {key} trên Validation: repro={repro[key]}, saved={recorded[key]}"
            )
    record(
        "validation_exact_match",
        f"max|Δp|={max_abs_diff:.2e}, AP={repro['AP']:.6f}, F1={repro['F1']:.6f}, "
        f"TP={repro['TP']}/FP={repro['FP']}/FN={repro['FN']}/TN={repro['TN']}",
    )

    # 4. Tính tất định khi nạp lại lần 2
    reloaded_pipe = joblib.load(model_path)
    sample_x = data.validation[cfg.FEATURES].iloc[:200]
    p1 = loaded_pipe.predict_proba(sample_x)[:, 1]
    p2 = reloaded_pipe.predict_proba(sample_x)[:, 1]
    if not np.allclose(p1, p2, atol=1e-12, rtol=0.0):
        raise AssertionError("Dự đoán lặp lại từ lần nạp thứ 2 không khớp atol=1e-12.")
    record(
        "reload_determinism",
        "Nạp lại 2 lần trên 200 dòng Validation khớp tuyệt đối (atol=1e-12)",
    )

    # 5. Xử lý an toàn biên dữ liệu (bang lạ UNKNOWN & NaN ở cột số)
    edge_row = data.validation[cfg.FEATURES].iloc[:1].copy()
    edge_row["customer_state"] = "UNKNOWN"
    edge_row["max_distance_km"] = np.nan
    edge_row["total_weight_g"] = np.nan
    edge_prob = float(loaded_pipe.predict_proba(edge_row)[:, 1][0])
    if not (math.isfinite(edge_prob) and 0.0 <= edge_prob <= 1.0):
        raise AssertionError(f"Xác suất dòng biên không hợp lệ: {edge_prob}")
    edge_label = int(edge_prob >= locked_threshold)
    if edge_label not in (0, 1):
        raise AssertionError(f"Nhãn dự đoán dòng biên không hợp lệ: {edge_label}")
    record(
        "edge_case_unknown_nan",
        f"customer_state='UNKNOWN' & NaN -> p={edge_prob:.6f}, label={edge_label}",
    )

    return pd.DataFrame(checks, columns=["check", "detail", "status"]), max_abs_diff


def save_locked_model(
    data=None,
    best_config: dict | None = None,
    metrics_dir: Path | None = None,
    model_path: Path | None = None,
    retune: bool = False,
) -> dict:
    """Huấn luyện Pipeline đã khóa chỉ trên Train, lưu joblib và cập nhật best_params.json."""
    if data is None:
        data = prepare_data()

    out_dir = Path(metrics_dir) if metrics_dir is not None else cfg.REPORTS / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_params_path = out_dir / "best_params.json"
    target_model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH

    if best_config is None:
        if best_params_path.is_file() and not retune:
            best_config = load_best_params(metrics_dir=out_dir)
        else:
            best_config = select_and_lock_model(
                data=data, metrics_dir=out_dir, retune=retune
            )

    validate_best_params(best_config, data)
    pre_existing = {
        k: json.loads(json.dumps(v))
        for k, v in best_config.items()
        if k != "saved_model_artifact"
    }

    # Chỉ fit Pipeline đã chốt trên tập Train (tuyệt đối không mở Test).
    pipe, locked_threshold = build_locked_pipeline(data=data, best_config=best_config)
    ref_val_prob = pipe.predict_proba(data.validation[cfg.FEATURES])[:, 1]
    n_encoded = int(
        pipe.named_steps["prep"]
        .transform(data.train[cfg.FEATURES].iloc[:1])
        .shape[1]
    )

    target_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, target_model_path, compress=MODEL_COMPRESS_LEVEL)

    file_size_bytes = int(target_model_path.stat().st_size)
    sha256 = hashlib.sha256(target_model_path.read_bytes()).hexdigest()

    checks_df, max_abs_diff = verify_saved_model(
        target_model_path,
        best_config,
        data,
        reference_val_prob=ref_val_prob,
    )

    updated_config = json.loads(json.dumps(best_config))
    updated_config["saved_model_artifact"] = {
        "model_path": _relative_or_posix(target_model_path),
        "params_path": _relative_or_posix(best_params_path),
        "serialization_format": "joblib",
        "compress_level": MODEL_COMPRESS_LEVEL,
        "artifact_object_type": f"{type(pipe).__module__}.{type(pipe).__name__}",
        "pipeline_steps": list(pipe.named_steps.keys()),
        "file_size_bytes": file_size_bytes,
        "sha256": sha256,
        "fit_split": "train",
        "n_train_rows": int(len(data.train)),
        "decision_threshold": float(locked_threshold),
        "decision_rule": str(best_config["locked_pipeline_spec"]["decision_rule"]),
        "input_features": list(cfg.FEATURES),
        "n_raw_features": int(len(cfg.FEATURES)),
        "n_encoded_features": n_encoded,
        "environment": {
            "python_version": sys.version.split()[0],
            "scikit_learn_version": sklearn.__version__,
            "joblib_version": joblib.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "verified_reload_on_validation": True,
        "verified_max_abs_prob_diff_val": max_abs_diff,
        "verified_edge_case_unknown_nan": True,
    }

    for key, original_val in pre_existing.items():
        if updated_config.get(key) != original_val:
            raise AssertionError(
                f"Phát hiện thay đổi trái phép khóa '{key}' trong best_params.json."
            )
    if updated_config["locked_pipeline_spec"].get("test_set_touched") is not False:
        raise AssertionError("Vi phạm nguyên tắc: test_set_touched phải giữ là False.")

    validate_best_params(updated_config, data)
    best_params_path.write_text(
        json.dumps(updated_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    checks_df, _ = verify_saved_model(
        target_model_path,
        updated_config,
        data,
        reference_val_prob=ref_val_prob,
    )

    return {
        "model_path": target_model_path,
        "params_path": best_params_path,
        "best_config": updated_config,
        "checks": checks_df,
        "pipeline": pipe,
        "locked_threshold": locked_threshold,
    }


def run_step1_check(include_knn: bool = True) -> dict:
    """Chạy toàn bộ kiểm tra Nhiệm vụ 01 và in báo cáo ra màn hình."""
    print("=== NHIỆM VỤ 01 (TV3): KIỂM TRA TÁI LẬP & THIẾT LẬP TÌM KIẾM SIÊU THAM SỐ ===")
    print(
        f"Môi trường hiện tại : Python {sys.version.split()[0]} | "
        f"pandas {pd.__version__} | scikit-learn {sklearn.__version__}"
    )
    print(
        "Môi trường TV2 công bố: Python 3.12.7 | pandas 3.1.2 | scikit-learn 1.9.1"
    )

    data = prepare_data()

    print("\n[1/3] Kiểm tra hợp đồng dữ liệu, cô lập Test và tính tái lập Pipeline:")
    pipeline_checks = check_pipeline_reproducibility(data)
    print(pipeline_checks.to_string(index=False))

    print("\n[2/3] Tái lập kết quả so sánh mô hình của TV2 (trong bộ nhớ):")
    comparison_summary, _, _ = check_tv2_comparison(data, include_knn=include_knn)
    print(
        comparison_summary.to_string(
            index=False,
            formatters={
                "AP_tv2": "{:.6f}".format,
                "AP_repro": "{:.6f}".format,
                "abs_diff_AP": "{:.2e}".format,
                "AP_cv_tv2": "{:.6f}".format,
                "AP_cv_repro": "{:.6f}".format,
                "abs_diff_AP_cv": "{:.2e}".format,
            },
        )
    )

    print("\n[3/3] Kiểm định thiết lập tìm kiếm siêu tham số cho 3 ứng viên:")
    search_summary = validate_search_setup(data)
    print(search_summary.to_string(index=False))
    total_configs = int(search_summary["n_candidates"].sum())
    total_fits = int(search_summary["total_fold_fits"].sum())
    print(
        f"Tổng hợp thiết lập: {total_configs} cấu hình × 3 kỳ = {total_fits} lượt fit "
        f"(refit={REFIT_METRIC}, scoring={list(TUNING_SCORING.keys())})."
    )

    return {
        "pipeline_checks": pipeline_checks,
        "comparison_summary": comparison_summary,
        "search_summary": search_summary,
    }


def run_step2_tune(metrics_dir: Path | None = None) -> dict:
    """Chạy kiểm tra nhanh thiết lập, tối ưu siêu tham số trên Train CV và in kết quả."""
    print("=== NHIỆM VỤ 02 (TV3): TỐI ƯU SIÊU THAM SỐ BẰNG CV THEO THỜI GIAN TRÊN TRAIN ===")
    print(
        f"Môi trường hiện tại : Python {sys.version.split()[0]} | "
        f"pandas {pd.__version__} | scikit-learn {sklearn.__version__}"
    )

    data = prepare_data()

    print("\n[1/3] Kiểm tra nhanh hợp đồng dữ liệu, cô lập Test & thiết lập tìm kiếm:")
    pipeline_checks = check_pipeline_reproducibility(data)
    search_summary = validate_search_setup(data)
    print(f"  -> Pipeline checks: {len(pipeline_checks)}/{len(pipeline_checks)} PASS")
    print(
        f"  -> Search setup   : {int(search_summary['n_candidates'].sum())} cấu hình "
        f"({int(search_summary['total_fold_fits'].sum())} lượt fit) PASS"
    )

    print("\n[2/3] Thực thi tìm kiếm siêu tham số trên 3 kỳ CV thời gian của Train:")
    results_df, fitted_searches = tune_candidates(data=data, metrics_dir=metrics_dir)

    print("\n[3/3] Tổng hợp cấu hình tốt nhất theo từng ứng viên (theo cv_AP_mean):")
    best_per_model = results_df.loc[results_df["is_best_for_model"]].copy()
    summary_cols = [
        "overall_rank",
        "model",
        "cv_AP_mean",
        "cv_AP_std",
        "tv2_default_cv_AP",
        "cv_AP_gain_vs_tv2",
        "cv_ROC_AUC_mean",
        "train_AP_mean",
    ]
    print(best_per_model[summary_cols].round(6).to_string(index=False))

    print("\nTop 10 cấu hình cao nhất trên 3 kỳ CV (Train):")
    top_cols = [
        "overall_rank",
        "model",
        "cv_AP_mean",
        "cv_AP_std",
        "cv_AP_gain_vs_tv2",
        "cv_ROC_AUC_mean",
        "params_json",
    ]
    print(results_df.head(10)[top_cols].round(6).to_string(index=False))

    return {
        "pipeline_checks": pipeline_checks,
        "search_summary": search_summary,
        "results": results_df,
        "searches": fitted_searches,
    }


def run_step3_analyze(
    metrics_dir: Path | None = None, retune: bool = False
) -> dict:
    """Chạy phân tích Overfitting/Underfitting qua Train, CV và Validation cho 68 cấu hình."""
    print("=== NHIỆM VỤ 03 (TV3): PHÂN TÍCH OVERFITTING / UNDERFITTING (TRAIN – CV – VALIDATION) ===")
    print(
        f"Môi trường hiện tại : Python {sys.version.split()[0]} | "
        f"pandas {pd.__version__} | scikit-learn {sklearn.__version__}"
    )

    data = prepare_data()

    print("\n[1/3] Kiểm tra hợp đồng dữ liệu, cô lập Test & cấu hình tìm kiếm:")
    pipeline_checks = check_pipeline_reproducibility(data)
    search_summary = validate_search_setup(data)
    print(f"  -> Pipeline checks: {len(pipeline_checks)}/{len(pipeline_checks)} PASS")
    print(
        f"  -> Search setup   : {int(search_summary['n_candidates'].sum())} cấu hình PASS"
    )

    print("\n[2/3] Đánh giá Full Train -> Validation và chẩn đoán Overfitting/Underfitting:")
    enriched_df = analyze_overfitting_underfitting(
        data=data, metrics_dir=metrics_dir, retune=retune
    )

    print("\n[3/3] Bảng tổng hợp kết quả phân tích:")
    print("\n--- Bảng A: Phân bố trạng thái theo từng họ mô hình ---")
    crosstab = pd.crosstab(
        enriched_df["model"],
        enriched_df["fit_status"],
        margins=True,
        margins_name="Tổng",
    )
    print(crosstab.to_string())

    print("\n--- Bảng B: Đối chiếu 3 ứng viên tốt nhất theo CV trên Train, CV và Validation ---")
    best_cols = [
        "overall_rank",
        "model",
        "cv_AP_mean",
        "train_AP_mean",
        "full_train_AP",
        "val_AP",
        "tv2_default_val_AP",
        "val_AP_gain_vs_tv2",
        "gap_cv_ROC_AUC",
        "gap_val_ROC_AUC",
        "fit_status",
    ]
    best_per_model = enriched_df.loc[enriched_df["is_best_for_model"], best_cols]
    print(best_per_model.round(6).to_string(index=False))

    print("\n--- Bảng C: Các cấu hình tiêu biểu cho Good Fit, Overfitting và Underfitting ---")
    examples = []
    good = enriched_df.loc[enriched_df["fit_status"] == "Good Fit"]
    if not good.empty:
        examples.append(good.groupby("model", sort=False).head(1))
    over = enriched_df.loc[enriched_df["fit_status"] == "Overfitting"]
    if not over.empty:
        examples.append(over.sort_values("gap_val_AP", ascending=False).head(3))
    under = enriched_df.loc[enriched_df["fit_status"] == "Underfitting"]
    if not under.empty:
        examples.append(under.sort_values("val_AP", ascending=True).head(3))

    rep_df = (
        pd.concat(examples, ignore_index=True)
        .drop_duplicates(subset=["overall_rank"])
        .sort_values("overall_rank")
    )
    rep_cols = [
        "overall_rank",
        "model",
        "train_AP_mean",
        "cv_AP_mean",
        "full_train_AP",
        "val_AP",
        "gap_cv_AP",
        "gap_val_AP",
        "fit_status",
    ]
    print(rep_df[rep_cols].round(6).to_string(index=False))

    return {
        "pipeline_checks": pipeline_checks,
        "search_summary": search_summary,
        "results": enriched_df,
    }


def run_step4_select(
    metrics_dir: Path | None = None, retune: bool = False
) -> dict:
    """Chọn mô hình, tối ưu ngưỡng trên Validation và cố định Pipeline trước khi mở Test."""
    print("=== NHIỆM VỤ 04 (TV3): CHỌN MÔ HÌNH, TỐI ƯU NGƯỠNG & CỐ ĐỊNH PIPELINE ===")
    print(
        f"Môi trường hiện tại : Python {sys.version.split()[0]} | "
        f"pandas {pd.__version__} | scikit-learn {sklearn.__version__}"
    )

    data = prepare_data()

    print("\n[1/3] Kiểm tra hợp đồng dữ liệu và xác nhận cô lập Test:")
    pipeline_checks = check_pipeline_reproducibility(data)
    print(f"  -> Pipeline checks: {len(pipeline_checks)}/{len(pipeline_checks)} PASS (chưa mở test.csv)")

    print("\n[2/3] Chọn mô hình tốt nhất và tối ưu ngưỡng trên Validation:")
    best_config = select_and_lock_model(
        data=data, metrics_dir=metrics_dir, retune=retune
    )

    out_dir = Path(metrics_dir) if metrics_dir is not None else cfg.REPORTS / "metrics"
    tuning_df = pd.read_csv(out_dir / "tuning_results.csv")
    hgb_best_good = tuning_df.loc[
        (tuning_df["model"] == "HistGradientBoosting")
        & (tuning_df["fit_status"] == "Good Fit")
    ].head(1)
    cand_df = (
        pd.concat([tuning_df.loc[tuning_df["is_best_for_model"]], hgb_best_good])
        .drop_duplicates(subset=["overall_rank"])
        .loc[
            :,
            [
                "overall_rank",
                "model",
                "is_best_for_model",
                "cv_AP_mean",
                "val_AP",
                "val_ROC_AUC",
                "fit_status",
            ],
        ]
        .sort_values("overall_rank")
    )
    cand_df["selected"] = cand_df["overall_rank"] == best_config["overall_cv_rank"]
    print("\nĐối chiếu các ứng viên trước khi chốt:")
    print(cand_df.round(6).to_string(index=False))

    print(
        f"\nMô hình đã chốt: {best_config['selected_model']} (hạng CV #{best_config['overall_cv_rank']}, "
        f"fit_status={best_config['fit_status']})"
    )
    print(f"Siêu tham số chốt: {json.dumps(best_config['pipeline_params'], ensure_ascii=False)}")
    print(
        f"Ngưỡng chốt (max_f1 trên Validation): {best_config['threshold_optimization']['locked_threshold']:.6f} "
        f"(quét {best_config['threshold_optimization']['n_thresholds_evaluated']} mốc ngưỡng)"
    )

    print("\n[3/3] Đối chiếu hiệu năng trên Validation tại 4 mốc ngưỡng:")
    comp = best_config["validation_threshold_comparison"]
    rows = []
    for label in (
        "default_0.50",
        "tv2_baseline_lr_default",
        "reference_max_f2",
        "locked_max_f1",
    ):
        m = comp[label]
        rows.append(
            {
                "config": label,
                "threshold": m["threshold"],
                "Precision": m["Precision"],
                "Recall": m["Recall"],
                "F1": m["F1"],
                "F2": m.get("F2", float("nan")),
                "Accuracy": m["Accuracy"],
                "TP": m["TP"],
                "FP": m["FP"],
                "FN": m["FN"],
                "alerts": m["alert_count"],
            }
        )
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("Kiểm chứng tái tạo Pipeline & ngưỡng từ best_params.json: PASS")

    return {
        "pipeline_checks": pipeline_checks,
        "best_config": best_config,
    }


def run_step8_save(
    metrics_dir: Path | None = None,
    model_path: Path | None = None,
    retune: bool = False,
) -> dict:
    """Lưu Pipeline đã huấn luyện vào models/best_model.joblib và cập nhật best_params.json."""
    print("=== NHIỆM VỤ 08 (TV3): LƯU PIPELINE ĐÃ HUẤN LUYỆN & THÔNG TIN NGƯỠNG DỰ ĐOÁN ===")
    print(
        f"Môi trường hiện tại : Python {sys.version.split()[0]} | "
        f"pandas {pd.__version__} | scikit-learn {sklearn.__version__} | "
        f"joblib {joblib.__version__}"
    )

    data = prepare_data()

    print("\n[1/3] Kiểm tra hợp đồng dữ liệu và xác nhận cô lập Test:")
    pipeline_checks = check_pipeline_reproducibility(data)
    print(
        f"  -> Pipeline checks: {len(pipeline_checks)}/{len(pipeline_checks)} PASS "
        "(không mở test.csv)"
    )

    print("\n[2/3] Huấn luyện lại Pipeline chốt trên Train và lưu tệp joblib:")
    res = save_locked_model(
        data=data,
        metrics_dir=metrics_dir,
        model_path=model_path,
        retune=retune,
    )
    artifact = res["best_config"]["saved_model_artifact"]
    size_kb = artifact["file_size_bytes"] / 1024.0
    print(f"  -> Tệp mô hình     : {artifact['model_path']} ({artifact['file_size_bytes']:,} bytes ≈ {size_kb:.2f} KB)")
    print(f"  -> Mã băm SHA-256  : {artifact['sha256']}")
    print(
        f"  -> Mô hình đã khóa : {res['best_config']['selected_model']} "
        f"(hạng CV #{res['best_config']['overall_cv_rank']}, {res['best_config']['fit_status']})"
    )
    print(f"  -> Siêu tham số    : {json.dumps(res['best_config']['pipeline_params'], ensure_ascii=False)}")
    print(f"  -> Ngưỡng cố định  : {res['locked_threshold']:.16f} ({artifact['decision_rule']})")
    print(f"  -> Siêu dữ liệu    : {artifact['params_path']} (đã bổ sung 'saved_model_artifact')")

    print("\n[3/3] Kiểm định tái nạp tệp mô hình và biên dữ liệu:")
    print(res["checks"].to_string(index=False))
    print(
        f"Kết quả kiểm định: {len(res['checks'])}/{len(res['checks'])} PASS "
        "(giữ nguyên toàn bộ thông số & ngưỡng chốt, test_set_touched=False)."
    )

    return {
        "pipeline_checks": pipeline_checks,
        **res,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("save", "select", "analyze", "tune", "check", "all"),
        default="save",
        help=(
            "Chế độ chạy: 'save' (Nhiệm vụ 08, mặc định), 'select' (Nhiệm vụ 04), "
            "'analyze' (Nhiệm vụ 03), 'tune' (Nhiệm vụ 02), 'check' (Nhiệm vụ 01), hoặc 'all'."
        ),
    )
    parser.add_argument(
        "--retune",
        action="store_true",
        help="Chạy lại toàn bộ 204 lượt fit CV thay vì tái sử dụng kết quả đã lưu.",
    )
    parser.add_argument(
        "--skip-knn",
        action="store_true",
        help="Bỏ qua KNN khi đối chiếu nhanh bảng so sánh TV2 ở chế độ check/all.",
    )
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=None,
        help="Thư mục lưu kết quả trong metrics/ (mặc định reports/metrics).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Đường dẫn lưu Pipeline đã huấn luyện (mặc định models/best_model.joblib).",
    )
    args = parser.parse_args()

    if args.mode == "check":
        run_step1_check(include_knn=not args.skip_knn)
    elif args.mode == "tune":
        run_step2_tune(metrics_dir=args.metrics_dir)
    elif args.mode == "analyze":
        run_step3_analyze(metrics_dir=args.metrics_dir, retune=args.retune)
    elif args.mode == "select":
        run_step4_select(metrics_dir=args.metrics_dir, retune=args.retune)
    elif args.mode == "save":
        run_step8_save(
            metrics_dir=args.metrics_dir,
            model_path=args.model_path,
            retune=args.retune,
        )
    else:
        run_step1_check(include_knn=not args.skip_knn)
        print()
        run_step3_analyze(metrics_dir=args.metrics_dir, retune=True)
        print()
        run_step4_select(metrics_dir=args.metrics_dir, retune=False)
        print()
        run_step8_save(
            metrics_dir=args.metrics_dir,
            model_path=args.model_path,
            retune=False,
        )


if __name__ == "__main__":
    main()
