"""Đánh giá cuối cùng trên tập Test và xuất kết quả đánh giá, Confusion Matrix, dự đoán.

Nhiệm vụ 05 (Thành viên 3 – Tuần 3):
- Nạp cấu hình đã khóa từ `reports/metrics/best_params.json`.
- Chỉ huấn luyện Pipeline trên tập Train (`63.476` đơn), giữ nguyên ngưỡng
  đã chọn trên Validation (`locked_threshold`).
- Mở tập Test (`14.265` đơn) một lần duy nhất để đánh giá cuối cùng;
  tuyệt đối không sử dụng Test để chỉnh mô hình hay ngưỡng.

Nhiệm vụ 06 (Thành viên 3 – Tuần 3):
- Xuất và kiểm định chéo 3 bảng kết quả chuẩn trong `reports/metrics/`:
  `final_metrics.csv`, `confusion_matrix.csv`, `predictions.csv`.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

if __package__:
    from . import config as cfg
    from .baseline import make_baseline
    from .model_tuning import (
        _threshold_metrics,
        build_locked_pipeline,
        load_best_params,
        validate_best_params,
    )
    from .preprocessing import make_pipeline, make_preprocessor, prepare_data
else:
    import config as cfg
    from baseline import make_baseline
    from model_tuning import (
        _threshold_metrics,
        build_locked_pipeline,
        load_best_params,
        validate_best_params,
    )
    from preprocessing import make_pipeline, make_preprocessor, prepare_data


FINAL_METRICS_COLUMNS = [
    "split",
    "model",
    "is_final_test",
    "n_orders",
    "positive_count",
    "positive_rate",
    "threshold",
    "AP",
    "ROC_AUC",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "F2",
    "TN",
    "FP",
    "FN",
    "TP",
    "alert_count",
    "alert_rate",
    "ap_lift_vs_base",
    "precision_lift_vs_base",
]

CONFUSION_MATRIX_COLUMNS = [
    "split",
    "actual_label",
    "actual_name",
    "predicted_label",
    "predicted_name",
    "outcome",
    "is_correct",
    "count",
    "percent_of_total",
    "percent_of_actual",
    "percent_of_predicted",
]

PREDICTIONS_COLUMNS = [
    "order_id",
    "customer_id",
    "late_delivery",
    "predicted_probability",
    "predicted_label",
    "threshold",
    "outcome",
    "is_correct",
    "error_type",
    "risk_rank",
]


def verify_test_data(data, test_df: pd.DataFrame) -> pd.DataFrame:
    """Kiểm tra hợp đồng dữ liệu, tách biệt thời gian và khả dụng nhãn của tập Test."""
    checks = []

    def record(name: str, detail: str):
        checks.append({"check": name, "detail": detail, "status": "PASS"})

    # 1. Cấu trúc cột và phân tập
    if test_df.empty or not test_df.columns.equals(data.train.columns):
        raise ValueError("Cấu trúc cột của test.csv không khớp với train.csv.")
    if not test_df["split"].eq("test").all():
        raise ValueError("test.csv chứa dòng không thuộc split == 'test'.")
    record(
        "schema_and_split",
        f"{len(test_df):,} dòng × {test_df.shape[1]} cột, 100% split='test'",
    )

    # 2. Khóa định danh và nhãn mục tiêu
    for key in ("order_id", "customer_id"):
        if test_df[key].isna().any():
            raise ValueError(f"test.csv thiếu khóa {key}.")
    if not test_df["order_id"].is_unique:
        raise ValueError("test.csv có order_id bị trùng lặp.")
    if set(test_df[cfg.TARGET]) != {0, 1}:
        raise ValueError("Nhãn late_delivery trên Test không hợp lệ.")
    pos_count = int(test_df[cfg.TARGET].sum())
    pos_rate = 100.0 * pos_count / len(test_df)
    record(
        "keys_and_labels",
        f"order_id duy nhất, {pos_count} đơn trễ ({pos_rate:.2f}%)",
    )

    # 3. Không trùng đơn hàng với Train hoặc Validation
    train_overlap = int(test_df["order_id"].isin(data.train["order_id"]).sum())
    val_overlap = int(test_df["order_id"].isin(data.validation["order_id"]).sum())
    if train_overlap != 0 or val_overlap != 0:
        raise ValueError(
            f"Phát hiện đơn trùng trên Test: train={train_overlap}, val={val_overlap}"
        )
    record("disjoint_orders", "Trùng đơn với Train=0, Validation=0")

    # 4. Kiểu số, giá trị vô hạn và giá trị thiếu
    if test_df[cfg.NUMERIC].select_dtypes("number").shape[1] != len(cfg.NUMERIC):
        raise ValueError("Số cột số trên Test không khớp cấu hình.")
    if np.isinf(test_df[cfg.NUMERIC].to_numpy()).any():
        raise ValueError("Dữ liệu số trên Test chứa giá trị vô hạn.")
    missing_counts = test_df[cfg.FEATURES].isna().sum()
    missing_summary = ", ".join(
        f"{col}:{int(cnt)}" for col, cnt in missing_counts.items() if cnt > 0
    )
    record(
        "numeric_and_missing",
        f"19 biến số hợp lệ, 0 Inf | ô thiếu xử lý bằng median Train ({missing_summary})",
    )

    # 5. Ranh giới thời gian nghiêm ngặt: Validation giao xong trước khi Test xác nhận
    dates = [cfg.APPROVED, cfg.DELIVERED]
    orders = pd.read_csv(cfg.ORDERS, usecols=["order_id", *dates], parse_dates=dates)
    val_meta = data.validation[["order_id"]].merge(
        orders, how="left", on="order_id", validate="one_to_one", sort=False
    )
    test_meta = test_df[["order_id"]].merge(
        orders, how="left", on="order_id", validate="one_to_one", sort=False
    )
    if (
        test_meta[dates].isna().any().any()
        or (test_meta[cfg.DELIVERED] < test_meta[cfg.APPROVED]).any()
    ):
        raise ValueError("test.csv chứa thời gian xác nhận/giao hàng không hợp lệ.")
    last_val_delivery = val_meta[cfg.DELIVERED].max()
    first_test_approval = test_meta[cfg.APPROVED].min()
    if last_val_delivery >= first_test_approval:
        raise ValueError(
            f"Vi phạm ranh giới thời gian: {last_val_delivery} >= {first_test_approval}"
        )
    record(
        "temporal_boundary",
        f"last_val_delivery ({last_val_delivery}) < first_test_approval ({first_test_approval})",
    )

    # 6. Biến đổi qua Preprocessor chỉ học từ Train
    prep = make_preprocessor().fit(data.train[cfg.FEATURES])
    test_matrix = prep.transform(test_df[cfg.FEATURES])
    expected_width = len(cfg.NUMERIC) + data.train["customer_state"].nunique()
    if test_matrix.shape != (len(test_df), expected_width) or not np.isfinite(test_matrix).all():
        raise ValueError("Ma trận Test sau tiền xử lý sai kích thước hoặc chứa NaN/Inf.")
    record(
        "preprocessor_transform",
        f"Test={test_matrix.shape}, 100% hữu hạn (fit chỉ từ Train)",
    )

    return pd.DataFrame(checks, columns=["check", "detail", "status"])


def verify_immutability_guard(snapshot_bytes: bytes, best_params_path: Path) -> None:
    """Bảo đảm cấu hình đã khóa trong best_params.json không bị sửa đổi sau khi mở Test."""
    if best_params_path.read_bytes() != snapshot_bytes:
        raise AssertionError(
            f"Vi phạm quy trình: {best_params_path} đã bị thay đổi sau khi mở Test."
        )


def _validate_test_math(metrics: dict, y_true: np.ndarray) -> None:
    """Đối chiếu chéo các chỉ số với ma trận nhầm lẫn trên Test."""
    positives = int(y_true.sum())
    negatives = len(y_true) - positives
    tn, fp, fn, tp = metrics["TN"], metrics["FP"], metrics["FN"], metrics["TP"]
    if tp + fn != positives or tn + fp != negatives:
        raise AssertionError("Tổng số đơn ma trận nhầm lẫn trên Test không khớp thực tế.")

    expected_acc = (tp + tn) / len(y_true)
    expected_prec = tp / max(1, tp + fp)
    expected_rec = tp / positives
    expected_f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    if not np.allclose(
        [metrics["Accuracy"], metrics["Precision"], metrics["Recall"], metrics["F1"]],
        [expected_acc, expected_prec, expected_rec, expected_f1],
        atol=1e-12,
        rtol=0.0,
    ):
        raise AssertionError("Chỉ số đánh giá trên Test không khớp với ma trận nhầm lẫn.")


def evaluate_on_test(data=None, metrics_dir: Path | None = None) -> dict:
    """Chạy đánh giá cuối cùng một lần trên Test với mô hình và ngưỡng đã khóa."""
    if data is None:
        data = prepare_data()

    resolved_dir = Path(metrics_dir) if metrics_dir is not None else cfg.REPORTS / "metrics"
    best_params_path = resolved_dir / "best_params.json"
    snapshot_bytes = best_params_path.read_bytes()

    best_config = load_best_params(metrics_dir=resolved_dir)
    validate_best_params(best_config, data)

    test_df = pd.read_csv(cfg.PROCESSED / "test.csv")
    test_checks = verify_test_data(data, test_df)

    # Chỉ fit Pipeline đã chốt trên Train; giữ cố định hoàn toàn ngưỡng từ Validation.
    pipe, locked_threshold = build_locked_pipeline(data=data, best_config=best_config)
    selected_model = str(best_config["selected_model"])

    y_train = data.train[cfg.TARGET].to_numpy()
    prob_train = pipe.predict_proba(data.train[cfg.FEATURES])[:, 1]
    train_metrics = _threshold_metrics(y_train, prob_train, locked_threshold)

    y_val = data.validation[cfg.TARGET].to_numpy()
    prob_val = pipe.predict_proba(data.validation[cfg.FEATURES])[:, 1]
    val_metrics = _threshold_metrics(y_val, prob_val, locked_threshold)

    y_test = test_df[cfg.TARGET].to_numpy()
    prob_test = pipe.predict_proba(test_df[cfg.FEATURES])[:, 1]
    pred_test = (prob_test >= locked_threshold).astype(int)
    test_metrics = _threshold_metrics(y_test, prob_test, locked_threshold)
    _validate_test_math(test_metrics, y_test)

    # Đối chiếu thêm Dummy Baseline trên Test để đo mức cải thiện thực tế.
    dummy_pipe = make_pipeline(make_baseline()).fit(
        data.train[cfg.FEATURES], data.train[cfg.TARGET]
    )
    dummy_prob_test = dummy_pipe.predict_proba(test_df[cfg.FEATURES])[:, 1]
    dummy_test_metrics = _threshold_metrics(y_test, dummy_prob_test, 0.50)

    for metric_name in ("AP", "ROC_AUC", "Precision", "Recall", "F1"):
        if test_metrics[metric_name] <= dummy_test_metrics[metric_name]:
            raise AssertionError(
                f"Mô hình chốt không vượt Dummy Baseline ở chỉ số {metric_name} trên Test."
            )

    split_rows = []
    for split_label, model_label, is_final, frame_y, metrics in [
        ("train", selected_model, False, y_train, train_metrics),
        ("validation", selected_model, False, y_val, val_metrics),
        ("test", selected_model, True, y_test, test_metrics),
        ("test", f"{cfg.BASELINE} (Baseline)", False, y_test, dummy_test_metrics),
    ]:
        pos = int(frame_y.sum())
        pos_rate = float(pos / len(frame_y))
        split_rows.append(
            {
                "split": split_label,
                "model": model_label,
                "is_final_test": bool(is_final),
                "n_orders": int(len(frame_y)),
                "positive_count": pos,
                "positive_rate": pos_rate,
                **metrics,
                "ap_lift_vs_base": float(metrics["AP"] / pos_rate) if pos_rate > 0 else 0.0,
                "precision_lift_vs_base": (
                    float(metrics["Precision"] / pos_rate) if pos_rate > 0 else 0.0
                ),
            }
        )
    split_comparison = pd.DataFrame(split_rows, columns=FINAL_METRICS_COLUMNS)

    n_test = len(y_test)
    neg_test = n_test - int(y_test.sum())
    pos_test = int(y_test.sum())
    pred_0_total = int(test_metrics["TN"] + test_metrics["FN"])
    pred_1_total = int(test_metrics["FP"] + test_metrics["TP"])
    cm_specs = [
        (0, "Đúng hạn / sớm", 0, "Đúng hạn / sớm", "TN", True, test_metrics["TN"], neg_test, pred_0_total),
        (0, "Đúng hạn / sớm", 1, "Cảnh báo trễ", "FP", False, test_metrics["FP"], neg_test, pred_1_total),
        (1, "Giao trễ", 0, "Đúng hạn / sớm", "FN", False, test_metrics["FN"], pos_test, pred_0_total),
        (1, "Giao trễ", 1, "Cảnh báo trễ", "TP", True, test_metrics["TP"], pos_test, pred_1_total),
    ]
    confusion_df = pd.DataFrame(
        [
            {
                "split": "test",
                "actual_label": a_lbl,
                "actual_name": a_name,
                "predicted_label": p_lbl,
                "predicted_name": p_name,
                "outcome": outcome,
                "is_correct": is_correct,
                "count": int(cnt),
                "percent_of_total": 100.0 * cnt / n_test,
                "percent_of_actual": 100.0 * cnt / actual_tot if actual_tot > 0 else 0.0,
                "percent_of_predicted": 100.0 * cnt / pred_tot if pred_tot > 0 else 0.0,
            }
            for a_lbl, a_name, p_lbl, p_name, outcome, is_correct, cnt, actual_tot, pred_tot in cm_specs
        ],
        columns=CONFUSION_MATRIX_COLUMNS,
    )

    outcomes = np.where(
        (y_test == 1) & (pred_test == 1),
        "TP",
        np.where(
            (y_test == 0) & (pred_test == 1),
            "FP",
            np.where((y_test == 1) & (pred_test == 0), "FN", "TN"),
        ),
    )
    error_map = {
        "TN": "Correct (TN)",
        "TP": "Correct (TP)",
        "FP": "False Positive (FP)",
        "FN": "False Negative (FN)",
    }
    predictions_df = pd.DataFrame(
        {
            "order_id": test_df["order_id"],
            "customer_id": test_df["customer_id"],
            "late_delivery": y_test.astype(int),
            "predicted_probability": prob_test.astype(float),
            "predicted_label": pred_test.astype(int),
            "threshold": float(locked_threshold),
            "outcome": outcomes,
            "is_correct": (pred_test == y_test).astype(int),
            "error_type": pd.Series(outcomes).map(error_map).to_numpy(),
            "risk_rank": pd.Series(-prob_test).rank(method="first").astype(int).to_numpy(),
        },
        columns=PREDICTIONS_COLUMNS,
    )

    verify_immutability_guard(snapshot_bytes, best_params_path)

    return {
        "test_checks": test_checks,
        "best_config": best_config,
        "test_metrics": test_metrics,
        "dummy_test_metrics": dummy_test_metrics,
        "split_comparison": split_comparison,
        "confusion_matrix": confusion_df,
        "predictions": predictions_df,
        "test_df": test_df,
        "pipeline": pipe,
        "locked_threshold": locked_threshold,
    }


def validate_exported_test_files(out_dir: Path, test_df: pd.DataFrame) -> pd.DataFrame:
    """Đọc lại và kiểm tra chéo 3 tệp CSV vừa xuất: final_metrics, confusion_matrix, predictions."""
    fm_path = out_dir / "final_metrics.csv"
    cm_path = out_dir / "confusion_matrix.csv"
    pred_path = out_dir / "predictions.csv"

    fm = pd.read_csv(fm_path)
    if len(fm) != 4 or list(fm.columns) != FINAL_METRICS_COLUMNS:
        raise ValueError("final_metrics.csv sai số dòng hoặc cấu trúc cột.")
    final_rows = fm.loc[fm["is_final_test"].astype(bool)]
    if len(final_rows) != 1:
        raise ValueError("final_metrics.csv phải có đúng 1 dòng is_final_test == True.")
    final_row = final_rows.iloc[0]
    if int(final_row["n_orders"]) != len(test_df) or int(final_row["positive_count"]) != int(
        test_df[cfg.TARGET].sum()
    ):
        raise ValueError("Số đơn trên dòng Test của final_metrics.csv không khớp test.csv.")

    cm = pd.read_csv(cm_path)
    if (
        len(cm) != 4
        or list(cm.columns) != CONFUSION_MATRIX_COLUMNS
        or set(cm["outcome"]) != {"TN", "FP", "FN", "TP"}
    ):
        raise ValueError("confusion_matrix.csv sai cấu trúc 4 ô TN/FP/FN/TP.")
    if int(cm["count"].sum()) != len(test_df) or not np.isclose(
        cm["percent_of_total"].sum(), 100.0, atol=1e-9, rtol=0.0
    ):
        raise ValueError("Tổng số đơn hoặc tổng phần trăm của confusion_matrix.csv sai.")
    cm_counts = cm.set_index("outcome")["count"].to_dict()
    for key in ("TN", "FP", "FN", "TP"):
        if int(cm_counts[key]) != int(final_row[key]):
            raise AssertionError(
                f"Ô {key} lệch giữa confusion_matrix.csv ({cm_counts[key]}) và final_metrics.csv ({final_row[key]})."
            )

    preds = pd.read_csv(pred_path)
    if len(preds) != len(test_df) or list(preds.columns) != PREDICTIONS_COLUMNS:
        raise ValueError("predictions.csv sai số dòng hoặc cấu trúc cột.")
    if preds.isna().any().any():
        raise ValueError("predictions.csv chứa giá trị thiếu.")
    if not np.isfinite(preds["predicted_probability"].to_numpy(dtype=float)).all():
        raise ValueError("predictions.csv chứa xác suất không hữu hạn.")
    if not preds["order_id"].equals(test_df["order_id"]) or not preds["late_delivery"].equals(
        test_df[cfg.TARGET].astype(int)
    ):
        raise ValueError("Thứ tự order_id hoặc nhãn trong predictions.csv không khớp test.csv.")
    expected_labels = (preds["predicted_probability"] >= preds["threshold"]).astype(int)
    if not expected_labels.equals(preds["predicted_label"]):
        raise ValueError("predicted_label trong predictions.csv không khớp ngưỡng threshold.")
    pred_outcomes = preds["outcome"].value_counts().to_dict()
    for key in ("TN", "FP", "FN", "TP"):
        if int(pred_outcomes.get(key, 0)) != int(cm_counts[key]):
            raise AssertionError(
                f"Số lượng {key} lệch giữa predictions.csv và confusion_matrix.csv."
            )
    if set(preds["risk_rank"]) != set(range(1, len(test_df) + 1)):
        raise ValueError("risk_rank trong predictions.csv không liên tục từ 1..N.")
    if not preds.sort_values("risk_rank")["predicted_probability"].is_monotonic_decreasing:
        raise ValueError("predicted_probability không giảm dần theo risk_rank.")

    return pd.DataFrame(
        [
            {"file": "final_metrics.csv", "rows_x_cols": f"{fm.shape[0]}×{fm.shape[1]}", "status": "PASS"},
            {"file": "confusion_matrix.csv", "rows_x_cols": f"{cm.shape[0]}×{cm.shape[1]}", "status": "PASS"},
            {"file": "predictions.csv", "rows_x_cols": f"{preds.shape[0]}×{preds.shape[1]}", "status": "PASS"},
        ]
    )


def export_test_results(
    eval_result: dict,
    test_df: pd.DataFrame | None = None,
    metrics_dir: Path | None = None,
) -> pd.DataFrame:
    """Xuất final_metrics.csv, confusion_matrix.csv, predictions.csv và kiểm tra chéo."""
    out_dir = Path(metrics_dir) if metrics_dir is not None else cfg.REPORTS / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    if test_df is None:
        test_df = eval_result.get("test_df")
    if test_df is None:
        test_df = pd.read_csv(cfg.PROCESSED / "test.csv")

    eval_result["split_comparison"].to_csv(out_dir / "final_metrics.csv", index=False)
    eval_result["confusion_matrix"].to_csv(out_dir / "confusion_matrix.csv", index=False)
    eval_result["predictions"].to_csv(out_dir / "predictions.csv", index=False)

    return validate_exported_test_files(out_dir, test_df)


def run_evaluate(metrics_dir: Path | None = None, export: bool = True) -> dict:
    """Thực thi Nhiệm vụ 05–06: đánh giá trên Test, xuất và kiểm tra chéo 3 tệp CSV."""
    print("=== NHIỆM VỤ 05–06 (TV3): ĐÁNH GIÁ TEST & XUẤT BẢNG KẾT QUẢ CUỐI CÙNG ===")
    print(
        f"Môi trường hiện tại : Python {sys.version.split()[0]} | "
        f"pandas {pd.__version__} | scikit-learn {sklearn.__version__}"
    )

    res = evaluate_on_test(metrics_dir=metrics_dir)
    best_cfg = res["best_config"]

    print("\n[1/5] Kiểm tra hợp đồng dữ liệu và ranh giới thời gian tập Test:")
    print(res["test_checks"].to_string(index=False))

    print("\n[2/5] Cấu hình mô hình, Pipeline & ngưỡng đã khóa từ best_params.json:")
    print(
        f"  -> Mô hình đã chốt : {best_cfg['selected_model']} "
        f"(hạng CV #{best_cfg['overall_cv_rank']}, {best_cfg['fit_status']})"
    )
    print(f"  -> Siêu tham số    : {best_cfg['pipeline_params']}")
    print(f"  -> Ngưỡng cố định  : {res['locked_threshold']:.6f} (tối ưu max_f1 trên Validation)")

    print("\n[3/5] Đối chiếu hiệu năng qua Train, Validation và Test:")
    cols = [
        "split",
        "model",
        "is_final_test",
        "n_orders",
        "positive_rate",
        "threshold",
        "AP",
        "ROC_AUC",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "F2",
        "alert_count",
    ]
    print(res["split_comparison"][cols].round(6).to_string(index=False))

    tm = res["test_metrics"]
    dm = res["dummy_test_metrics"]
    ap_lift = tm["AP"] / dm["AP"]
    prec_lift = tm["Precision"] / float(
        res["split_comparison"].loc[res["split_comparison"]["is_final_test"], "positive_rate"].iloc[0]
    )
    print(
        f"\nMức cải thiện trên Test so với Baseline ngẫu nhiên (4,33%): "
        f"AP={tm['AP']:.4f} (gấp {ap_lift:.2f}× Dummy {dm['AP']:.4f}), "
        f"Precision={tm['Precision']:.2%} (Lift {prec_lift:.2f}×), ROC-AUC={tm['ROC_AUC']:.4f}."
    )

    print("\n[4/5] Ma trận nhầm lẫn trên tập Test (14.265 đơn):")
    print(res["confusion_matrix"].round(2).to_string(index=False))

    if export:
        out_dir = Path(metrics_dir) if metrics_dir is not None else cfg.REPORTS / "metrics"
        export_checks = export_test_results(res, test_df=res["test_df"], metrics_dir=out_dir)
        res["export_checks"] = export_checks
        print(f"\n[5/5] Kiểm tra chéo 3 tệp CSV vừa xuất tại {out_dir}:")
        print(export_checks.to_string(index=False))
    else:
        print("\n[5/5] Chế độ --no-export: chỉ chạy kiểm tra trong bộ nhớ, không ghi CSV.")
    print("Kiểm chứng bất biến best_params.json sau khi mở Test: PASS")

    return res


def run_step5_evaluate(metrics_dir: Path | None = None, export: bool = True) -> dict:
    """Bí danh tương thích ngược cho run_evaluate."""
    return run_evaluate(metrics_dir=metrics_dir, export=export)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=None,
        help="Thư mục chứa best_params.json và xuất CSV (mặc định reports/metrics).",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Chỉ chạy đánh giá trên Test trong bộ nhớ, không ghi 3 tệp CSV.",
    )
    args = parser.parse_args()
    run_evaluate(metrics_dir=args.metrics_dir, export=not args.no_export)


if __name__ == "__main__":
    main()
