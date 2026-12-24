"""Giải thích Feature Importance, phân tích lỗi và tạo báo cáo Word cho Thành viên 3.

Nhiệm vụ 07 (Thành viên 3 – Tuần 3):
1. Giải thích mức độ quan trọng của đặc trưng qua hệ số chuẩn hóa (Odds Ratio)
   của mô hình Logistic Regression đã khóa và Permutation Importance.
2. Phân tích lỗi chuyên sâu (FP, FN, TP, TN) theo ngưỡng hứa giao, tuyến vận chuyển,
   bang khách hàng và hiện tượng dịch chuyển phân phối theo thời gian trên Test.
3. Tổng hợp nhận xét, hạn chế và xuất báo cáo `reports/report_tv3.docx` kế thừa
   định dạng chuẩn của nhóm (không dùng Test để tối ưu lại mô hình hay ngưỡng).
"""

import argparse
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

if __package__:
    from . import config as cfg
    from .model_tuning import build_locked_pipeline, load_best_params
    from .preprocessing import prepare_data
else:
    import config as cfg
    from model_tuning import build_locked_pipeline, load_best_params
    from preprocessing import prepare_data


DEFAULT_EVAL_FIGURES_DIR = cfg.REPORTS / "evaluation"
CHART_COLORS = {
    "primary": "#1D6FD1",
    "danger": "#D94848",
    "success": "#1E9E7A",
    "warning": "#E89B2D",
    "navy": "#0F2A44",
    "muted": "#64748B",
    "grid": "#CBD5E1",
}
EVAL_CHART_FILES = (
    "01_tuning_overfitting_comparison.png",
    "02_validation_threshold_optimization.png",
    "03_final_test_evaluation.png",
    "04_feature_importance.png",
    "05_error_analysis_and_drift.png",
)


FEATURE_GROUPS = {
    "approval_hours": "Thời gian",
    "promised_days": "Thời gian",
    "approval_dayofweek": "Thời gian",
    "approval_hour": "Thời gian",
    "is_weekend": "Thời gian",
    "total_items": "Sản phẩm",
    "unique_products": "Sản phẩm",
    "total_price": "Sản phẩm",
    "total_freight": "Sản phẩm",
    "total_weight_g": "Sản phẩm",
    "total_volume_cm3": "Sản phẩm",
    "total_sellers": "Sản phẩm",
    "customer_state": "Địa lý",
    "max_distance_km": "Địa lý",
    "mean_distance_km": "Địa lý",
    "same_state_ratio": "Địa lý",
    "total_payment": "Thanh toán",
    "payment_count": "Thanh toán",
    "payment_type_count": "Thanh toán",
    "max_installments": "Thanh toán",
}

FEATURE_IMPORTANCE_COLUMNS = [
    "importance_rank",
    "encoded_feature",
    "source_feature",
    "feature_group",
    "coefficient",
    "abs_coefficient",
    "importance_share_pct",
    "odds_ratio",
    "direction",
    "source_perm_ap_drop_val",
    "source_perm_ap_std_val",
    "source_perm_ap_drop_test",
    "source_perm_ap_std_test",
    "description",
]

ERROR_ANALYSIS_COLUMNS = [
    "analysis_type",
    "segment",
    "n_orders",
    "share_pct",
    "TP",
    "FP",
    "FN",
    "TN",
    "actual_late_rate_pct",
    "predicted_alert_rate_pct",
    "precision_pct",
    "recall_pct",
    "error_rate_pct",
    "mean_predicted_prob",
    "mean_promised_days",
    "median_promised_days",
    "mean_max_distance_km",
    "mean_same_state_ratio",
    "mean_total_freight",
    "insight",
]

PROTECTED_ARTIFACTS = (
    "best_params.json",
    "tuning_results.csv",
    "final_metrics.csv",
    "confusion_matrix.csv",
    "predictions.csv",
)


def snapshot_protected_files(metrics_dir: Path) -> dict[str, bytes]:
    """Chụp bản sao byte các tệp đã chốt để đảm bảo không bị sửa ngược theo Test."""
    snapshots = {}
    for name in PROTECTED_ARTIFACTS:
        path = metrics_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu tệp kết quả tiên quyết từ bước trước: {path}")
        snapshots[name] = path.read_bytes()
    return snapshots


def verify_no_test_retuning(metrics_dir: Path, snapshots: dict[str, bytes]) -> None:
    """Xác nhận toàn bộ tệp mô hình, ngưỡng và kết quả Test không bị thay đổi."""
    for name, before_bytes in snapshots.items():
        after_bytes = (metrics_dir / name).read_bytes()
        if after_bytes != before_bytes:
            raise AssertionError(
                f"Vi phạm nguyên tắc không tối ưu lại theo Test: {metrics_dir / name} đã thay đổi."
            )


def compute_feature_importance(
    data, test_df: pd.DataFrame, pipe
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tính tầm quan trọng theo trọng số chuẩn hóa Logistic Regression và Permutation Importance."""
    dict_df = pd.read_csv(cfg.PROCESSED / "data_dictionary.csv")
    desc_map = dict_df.set_index("column_name")["description"].to_dict()

    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["model"]
    cat_encoder = prep.named_transformers_["cat"].named_steps["encode"]
    cat_names = cat_encoder.get_feature_names_out(cfg.CATEGORICAL).tolist()
    encoded_names = list(cfg.NUMERIC) + cat_names

    coefs = np.asarray(clf.coef_[0], dtype=float)
    if len(coefs) != len(encoded_names):
        raise ValueError(
            f"Số hệ số ({len(coefs)}) không khớp số đặc trưng mã hóa ({len(encoded_names)})."
        )

    perm_val = permutation_importance(
        pipe,
        data.validation[cfg.FEATURES],
        data.validation[cfg.TARGET],
        scoring="average_precision",
        n_repeats=10,
        random_state=cfg.SEED,
        n_jobs=1,
    )
    perm_test = permutation_importance(
        pipe,
        test_df[cfg.FEATURES],
        test_df[cfg.TARGET],
        scoring="average_precision",
        n_repeats=10,
        random_state=cfg.SEED,
        n_jobs=1,
    )

    raw_perm_df = pd.DataFrame(
        {
            "source_feature": cfg.FEATURES,
            "feature_group": [FEATURE_GROUPS[f] for f in cfg.FEATURES],
            "perm_ap_drop_val": perm_val.importances_mean,
            "perm_ap_std_val": perm_val.importances_std,
            "perm_ap_drop_test": perm_test.importances_mean,
            "perm_ap_std_test": perm_test.importances_std,
            "description": [str(desc_map.get(f, "")) for f in cfg.FEATURES],
        }
    ).sort_values("perm_ap_drop_val", ascending=False, kind="mergesort").reset_index(drop=True)
    raw_perm_map = raw_perm_df.set_index("source_feature").to_dict(orient="index")

    abs_coefs = np.abs(coefs)
    total_abs = float(abs_coefs.sum())
    rows = []
    for enc_name, coef_val, abs_val in zip(encoded_names, coefs, abs_coefs):
        src = enc_name if enc_name in cfg.NUMERIC else "customer_state"
        if coef_val > 0:
            direction = "Tăng nguy cơ trễ (+)"
        elif coef_val < 0:
            direction = "Giảm nguy cơ trễ (-)"
        else:
            direction = "Trung tính (0)"
        perm_info = raw_perm_map[src]
        base_desc = str(desc_map.get(src, ""))
        if src == "customer_state":
            state_code = enc_name.replace("customer_state_", "", 1)
            desc = f"{base_desc} (Mã hóa one-hot cho bang {state_code})"
        else:
            desc = base_desc

        rows.append(
            {
                "importance_rank": 0,
                "encoded_feature": enc_name,
                "source_feature": src,
                "feature_group": FEATURE_GROUPS[src],
                "coefficient": float(coef_val),
                "abs_coefficient": float(abs_val),
                "importance_share_pct": float(100.0 * abs_val / total_abs) if total_abs > 0 else 0.0,
                "odds_ratio": float(np.exp(coef_val)),
                "direction": direction,
                "source_perm_ap_drop_val": float(perm_info["perm_ap_drop_val"]),
                "source_perm_ap_std_val": float(perm_info["perm_ap_std_val"]),
                "source_perm_ap_drop_test": float(perm_info["perm_ap_drop_test"]),
                "source_perm_ap_std_test": float(perm_info["perm_ap_std_test"]),
                "description": desc,
            }
        )

    fi_df = (
        pd.DataFrame(rows)
        .sort_values(by=["abs_coefficient", "encoded_feature"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )
    fi_df["importance_rank"] = np.arange(1, len(fi_df) + 1)
    fi_df = fi_df[FEATURE_IMPORTANCE_COLUMNS]

    if len(fi_df) != len(encoded_names):
        raise ValueError("Số dòng feature_importance.csv không khớp số đặc trưng mã hóa.")
    if not np.isclose(fi_df["importance_share_pct"].sum(), 100.0, atol=1e-9, rtol=0.0):
        raise ValueError("Tổng tỷ trọng importance_share_pct không bằng 100%.")

    return fi_df, raw_perm_df


def _safe_mean(series: pd.Series) -> float:
    clean = series.dropna()
    return float(clean.mean()) if not clean.empty else 0.0


def _safe_median(series: pd.Series) -> float:
    clean = series.dropna()
    return float(clean.median()) if not clean.empty else 0.0


def _summarize_segment(
    df_sub: pd.DataFrame,
    total_n: int,
    analysis_type: str,
    segment: str,
    insight: str,
) -> dict:
    """Tổng hợp thống kê phân loại và đặc trưng cho một phân khúc dữ liệu."""
    n = int(len(df_sub))
    if n == 0:
        return {
            "analysis_type": analysis_type,
            "segment": segment,
            "n_orders": 0,
            "share_pct": 0.0,
            "TP": 0,
            "FP": 0,
            "FN": 0,
            "TN": 0,
            "actual_late_rate_pct": 0.0,
            "predicted_alert_rate_pct": 0.0,
            "precision_pct": 0.0,
            "recall_pct": 0.0,
            "error_rate_pct": 0.0,
            "mean_predicted_prob": 0.0,
            "mean_promised_days": 0.0,
            "median_promised_days": 0.0,
            "mean_max_distance_km": 0.0,
            "mean_same_state_ratio": 0.0,
            "mean_total_freight": 0.0,
            "insight": insight,
        }

    tp = int((df_sub["outcome"] == "TP").sum())
    fp = int((df_sub["outcome"] == "FP").sum())
    fn = int((df_sub["outcome"] == "FN").sum())
    tn = int((df_sub["outcome"] == "TN").sum())
    actual_pos = tp + fn
    alerts = tp + fp

    return {
        "analysis_type": analysis_type,
        "segment": str(segment),
        "n_orders": n,
        "share_pct": float(100.0 * n / total_n),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "actual_late_rate_pct": float(100.0 * actual_pos / n),
        "predicted_alert_rate_pct": float(100.0 * alerts / n),
        "precision_pct": float(100.0 * tp / alerts) if alerts > 0 else 0.0,
        "recall_pct": float(100.0 * tp / actual_pos) if actual_pos > 0 else 0.0,
        "error_rate_pct": float(100.0 * (fp + fn) / n),
        "mean_predicted_prob": _safe_mean(df_sub["predicted_probability"]),
        "mean_promised_days": _safe_mean(df_sub["promised_days"]),
        "median_promised_days": _safe_median(df_sub["promised_days"]),
        "mean_max_distance_km": _safe_mean(df_sub["max_distance_km"]),
        "mean_same_state_ratio": _safe_mean(df_sub["same_state_ratio"]),
        "mean_total_freight": _safe_mean(df_sub["total_freight"]),
        "insight": insight,
    }


def _attach_outcomes(df: pd.DataFrame, prob: np.ndarray, threshold: float) -> pd.DataFrame:
    """Gắn nhãn dự đoán và outcome (TP/FP/FN/TN) cho một tập dữ liệu bất kỳ."""
    y = df[cfg.TARGET].to_numpy(dtype=int)
    pred = (prob >= threshold).astype(int)
    outcomes = np.where(
        (y == 1) & (pred == 1),
        "TP",
        np.where(
            (y == 0) & (pred == 1),
            "FP",
            np.where((y == 1) & (pred == 0), "FN", "TN"),
        ),
    )
    out = df.copy()
    out["predicted_probability"] = prob.astype(float)
    out["predicted_label"] = pred
    out["outcome"] = outcomes
    return out


def compute_error_analysis(
    data, test_df: pd.DataFrame, predictions_df: pd.DataFrame, pipe, locked_threshold: float
) -> pd.DataFrame:
    """Phân tích đa chiều lỗi dự đoán trên Test và hiện tượng dịch chuyển phân phối theo thời gian."""
    merged = test_df.merge(
        predictions_df[["order_id", "predicted_probability", "predicted_label", "outcome"]],
        on="order_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(test_df):
        raise ValueError("Không thể ghép đủ 14.265 đơn giữa test.csv và predictions.csv.")

    n_test = len(merged)
    rows = []

    # 1. Hồ sơ 4 nhóm kết quả (outcome_profile)
    outcome_insights = {
        "TP": "Đơn trễ phát hiện đúng: hạn giao ngắn (TB ~13,0 ngày), liên bang xa (~876,7 km), cước cao.",
        "FP": "Cảnh báo sai: đơn liên bang xa (~944,0 km, nội bang rất thấp 7,5%) có hạn giao TB 17,6 ngày nhưng thực tế vẫn giao kịp.",
        "FN": "Đơn trễ bị bỏ sót: tập trung ở đơn nội bang gần (82,8% cùng bang, trung vị ~82,3 km) với SLA rất gấp (trung vị 8,0 ngày).",
        "TN": "Đơn đúng hạn nhận diện đúng: hạn giao rộng rãi (TB ~19,5 ngày), xác suất trễ trung bình thấp (6,5%).",
    }
    for outcome in ("TP", "FP", "FN", "TN"):
        sub = merged.loc[merged["outcome"] == outcome]
        rows.append(
            _summarize_segment(
                sub, n_test, "outcome_profile", outcome, outcome_insights[outcome]
            )
        )

    # 2. Theo nhóm số ngày hứa giao (by_promised_days_bin)
    bins = [-np.inf, 10, 15, 22, np.inf]
    labels = ["<=10 ngày (gấp)", "11-15 ngày", "16-22 ngày", ">22 ngày (rộng)"]
    merged["promised_bin"] = pd.cut(merged["promised_days"], bins=bins, labels=labels)
    for lbl in labels:
        sub = merged.loc[merged["promised_bin"] == lbl]
        if lbl == "<=10 ngày (gấp)":
            insight = "Nhóm SLA gấp: chứa nhiều đơn nội bang cự ly gần, tập trung lượng lớn FN bỏ sót khi rủi ro đột xuất tại chặng cuối."
        elif lbl == "11-15 ngày":
            insight = "Nhóm trung bình ngắn: xác suất dự đoán thường vượt ngưỡng 0,1153 tạo nhiều cảnh báo."
        elif lbl == "16-22 ngày":
            insight = "Nhóm trung bình dài: tỷ lệ trễ thực tế thấp hơn Train quá khứ nhưng đơn liên bang vẫn bị gắn cờ FP."
        else:
            insight = "Nhóm SLA rộng (>22 ngày): xác suất trễ rất thấp, ít phát sinh cảnh báo sai."
        rows.append(_summarize_segment(sub, n_test, "by_promised_days_bin", lbl, insight))

    # 3. Theo tuyến vận chuyển (by_shipping_route)
    route = np.where(
        merged["same_state_ratio"] == 1.0,
        "Nội bang (same_state=1)",
        np.where(
            merged["max_distance_km"].isna(),
            "Liên bang thiếu tọa độ",
            np.where(
                merged["max_distance_km"] < 500.0,
                "Liên bang gần (<500km)",
                "Liên bang xa (>=500km)",
            ),
        ),
    )
    merged["shipping_route"] = route
    route_order = [
        ("Nội bang (same_state=1)", "Nội bang: ít phát sinh FP nhưng đóng góp phần lớn số đơn bị bỏ sót (FN) do hệ số nội bang làm giảm điểm rủi ro."),
        ("Liên bang gần (<500km)", "Liên bang cự ly gần: cân bằng tương đối giữa cảnh báo và tỷ lệ trễ thực tế."),
        ("Liên bang xa (>=500km)", "Liên bang cự ly xa: nguồn gốc chính gây FP khi hạn giao trên Test rút ngắn nhưng vận chuyển thực tế đã nhanh hơn."),
        ("Liên bang thiếu tọa độ", "Đơn liên bang thiếu tọa độ địa lý: được điền median từ Train nên xác suất chịu ảnh hưởng chủ yếu bởi bang và SLA."),
    ]
    for r_name, r_insight in route_order:
        sub = merged.loc[merged["shipping_route"] == r_name]
        if not sub.empty:
            rows.append(_summarize_segment(sub, n_test, "by_shipping_route", r_name, r_insight))

    # 4. Theo từng bang khách hàng (by_customer_state)
    state_groups = []
    for state, sub in merged.groupby("customer_state"):
        fp_cnt = int((sub["outcome"] == "FP").sum())
        fn_cnt = int((sub["outcome"] == "FN").sum())
        tp_cnt = int((sub["outcome"] == "TP").sum())
        late_pct = 100.0 * (tp_cnt + fn_cnt) / len(sub)
        alert_pct = 100.0 * (tp_cnt + fp_cnt) / len(sub)
        insight = (
            f"Bang {state}: trễ thực tế {late_pct:.1f}%, tỷ lệ cảnh báo {alert_pct:.1f}% "
            f"(FP={fp_cnt}, FN={fn_cnt})."
        )
        rec = _summarize_segment(sub, n_test, "by_customer_state", state, insight)
        rec["_err_total"] = fp_cnt + fn_cnt
        state_groups.append(rec)
    state_groups.sort(key=lambda r: (-r["_err_total"], -r["n_orders"], r["segment"]))
    for rec in state_groups:
        rec.pop("_err_total", None)
        rows.append(rec)

    # 5. Dịch chuyển phân phối theo thời gian qua Train / Validation / Test (temporal_drift_split)
    for split_name, frame, prob in [
        ("train", data.train, pipe.predict_proba(data.train[cfg.FEATURES])[:, 1]),
        ("validation", data.validation, pipe.predict_proba(data.validation[cfg.FEATURES])[:, 1]),
        ("test", merged, merged["predicted_probability"].to_numpy(dtype=float)),
    ]:
        with_out = _attach_outcomes(frame, prob, locked_threshold)
        if split_name == "train":
            insight = "Tập Train: tỷ lệ trễ 6,67%, promised_days TB 24,69 ngày; tỷ lệ cảnh báo tại ngưỡng 0,1153 là 13,44%."
        elif split_name == "validation":
            insight = "Tập Validation: tỷ lệ trễ giảm còn 4,37%, promised_days TB 24,22 ngày; tỷ lệ cảnh báo 10,63% (nơi chốt ngưỡng)."
        else:
            insight = "Tập Test: promised_days TB rút mạnh từ 24,22 xuống 18,78 ngày (-22,5%) làm điểm xác suất tăng, kéo cảnh báo lên 23,19% dù trễ thực tế chỉ 4,33%."
        rows.append(
            _summarize_segment(
                with_out, len(with_out), "temporal_drift_split", split_name, insight
            )
        )

    ea_df = pd.DataFrame(rows, columns=ERROR_ANALYSIS_COLUMNS)

    # Kiểm tra toàn vẹn số liệu giữa các lát cắt trên Test
    for atype in ("outcome_profile", "by_promised_days_bin", "by_shipping_route", "by_customer_state"):
        sub = ea_df.loc[ea_df["analysis_type"] == atype]
        if (
            int(sub["n_orders"].sum()) != n_test
            or int(sub["TP"].sum()) != int((merged["outcome"] == "TP").sum())
            or int(sub["FP"].sum()) != int((merged["outcome"] == "FP").sum())
            or int(sub["FN"].sum()) != int((merged["outcome"] == "FN").sum())
            or int(sub["TN"].sum()) != int((merged["outcome"] == "TN").sum())
        ):
            raise AssertionError(f"Tổng cộng lát cắt {atype} không khớp 14.265 đơn trên Test.")

    return ea_df


def _fmt_vi(val: float, decimals: int = 4) -> str:
    """Định dạng số thập phân theo chuẩn dấu phẩy tiếng Việt."""
    return f"{val:,.{decimals}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def _fmt_int(val: int) -> str:
    return f"{int(val):,}".replace(",", ".")


def _xml_paragraph(text: str, style: str | None = None, bold: bool = False) -> str:
    p_pr = f"<w:pPr><w:pStyle w:val=\"{escape(style)}\"/></w:pPr>" if style else "<w:pPr/>"
    r_pr = "<w:rPr><w:b/></w:rPr>" if bold else ""
    lines = text.split("\n")
    runs = []
    for idx, line in enumerate(lines):
        if idx > 0:
            runs.append("<w:r><w:br/></w:r>")
        runs.append(f"<w:r>{r_pr}<w:t xml:space=\"preserve\">{escape(line)}</w:t></w:r>")
    return f"<w:p>{p_pr}{''.join(runs)}</w:p>"


def _xml_table(
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[int],
    alignments: list[str] | None = None,
    highlight_rows: set[int] | None = None,
) -> str:
    """Tạo bảng OpenXML kế thừa thiết kế bảng của Nhóm 5 (màu #28475E và style Column/Data)."""
    if alignments is None:
        alignments = ["left"] * len(headers)
    if highlight_rows is None:
        highlight_rows = set()

    grid_cols = "".join(f"<w:gridCol w:w=\"{w}\"/>" for w in col_widths)
    tbl_pr = (
        "<w:tblPr>"
        "<w:tblW w:type=\"auto\" w:w=\"0\"/>"
        "<w:jc w:val=\"center\"/>"
        "<w:tblLayout w:type=\"fixed\"/>"
        "<w:tblLook w:firstColumn=\"1\" w:firstRow=\"1\" w:lastColumn=\"0\" "
        "w:lastRow=\"0\" w:noHBand=\"0\" w:noVBand=\"1\" w:val=\"04A0\"/>"
        "<w:tblBorders>"
        "<w:top w:val=\"single\" w:sz=\"4\" w:color=\"D9D9D9\"/>"
        "<w:bottom w:val=\"single\" w:sz=\"4\" w:color=\"D9D9D9\"/>"
        "<w:left w:val=\"single\" w:sz=\"4\" w:color=\"D9D9D9\"/>"
        "<w:right w:val=\"single\" w:sz=\"4\" w:color=\"D9D9D9\"/>"
        "<w:insideH w:val=\"single\" w:sz=\"4\" w:color=\"D9D9D9\"/>"
        "<w:insideV w:val=\"single\" w:sz=\"4\" w:color=\"D9D9D9\"/>"
        "</w:tblBorders>"
        "<w:tblCellMar>"
        "<w:top w:w=\"64\" w:type=\"dxa\"/><w:bottom w:w=\"64\" w:type=\"dxa\"/>"
        "<w:left w:w=\"85\" w:type=\"dxa\"/><w:right w:w=\"85\" w:type=\"dxa\"/>"
        "</w:tblCellMar>"
        "</w:tblPr>"
    )

    header_cells = []
    for h_text, width, align in zip(headers, col_widths, alignments):
        header_cells.append(
            f"<w:tc><w:tcPr><w:tcW w:type=\"dxa\" w:w=\"{width}\"/>"
            f"<w:vAlign w:val=\"center\"/><w:shd w:fill=\"28475E\"/></w:tcPr>"
            f"<w:p><w:pPr><w:pStyle w:val=\"Column\"/><w:keepNext/><w:jc w:val=\"{align}\"/></w:pPr>"
            f"<w:r><w:rPr><w:sz w:val=\"20\"/></w:rPr>"
            f"<w:t xml:space=\"preserve\">{escape(str(h_text))}</w:t></w:r></w:p></w:tc>"
        )
    tr_header = f"<w:tr><w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>{''.join(header_cells)}</w:tr>"

    body_trs = []
    for r_idx, row in enumerate(rows):
        if r_idx in highlight_rows:
            fill = "E4F0F3"
        elif r_idx % 2 == 1:
            fill = "F1F5F7"
        else:
            fill = "FFFFFF"
        cells = []
        for val, width, align in zip(row, col_widths, alignments):
            bold_tag = "<w:b/>" if r_idx in highlight_rows else ""
            cells.append(
                f"<w:tc><w:tcPr><w:tcW w:type=\"dxa\" w:w=\"{width}\"/>"
                f"<w:vAlign w:val=\"center\"/><w:shd w:fill=\"{fill}\"/></w:tcPr>"
                f"<w:p><w:pPr><w:pStyle w:val=\"Data\"/><w:keepNext w:val=\"0\"/><w:jc w:val=\"{align}\"/></w:pPr>"
                f"<w:r><w:rPr>{bold_tag}<w:sz w:val=\"20\"/></w:rPr>"
                f"<w:t xml:space=\"preserve\">{escape(str(val))}</w:t></w:r></w:p></w:tc>"
            )
        body_trs.append(f"<w:tr><w:trPr><w:cantSplit/></w:trPr>{''.join(cells)}</w:tr>")

    return f"<w:tbl>{tbl_pr}<w:tblGrid>{grid_cols}</w:tblGrid>{tr_header}{''.join(body_trs)}</w:tbl>"


def validate_docx_file(docx_path: Path, expected_tables: int) -> None:
    """Kiểm định tính toàn vẹn gói OpenXML và XML của tệp báo cáo Word."""
    with zipfile.ZipFile(docx_path, "r") as zf:
        bad_entry = zf.testzip()
        if bad_entry is not None:
            raise zipfile.BadZipFile(f"Tệp ZIP trong {docx_path} bị lỗi tại {bad_entry}")
        for xml_part in ("word/document.xml", "word/header1.xml", "word/footer1.xml", "docProps/core.xml"):
            ET.fromstring(zf.read(xml_part))
        doc_root = ET.fromstring(zf.read("word/document.xml"))
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        tables = doc_root.findall(".//w:body/w:tbl", ns)
        paragraphs = doc_root.findall(".//w:body/w:p", ns)
        if len(tables) != expected_tables or len(paragraphs) < 20:
            raise AssertionError(
                f"Cấu trúc báo cáo Word không đạt: {len(paragraphs)} đoạn văn, {len(tables)} bảng."
            )


def generate_report_tv3_docx(
    report_path: Path,
    template_path: Path,
    best_config: dict,
    tuning_df: pd.DataFrame,
    final_metrics_df: pd.DataFrame,
    confusion_df: pd.DataFrame,
    fi_df: pd.DataFrame,
    raw_perm_df: pd.DataFrame,
    ea_df: pd.DataFrame,
    author: str = "Đỗ Thành Trực – Thành viên 3",
    mssv: str = "2451062043",
) -> Path:
    """Sinh báo cáo Word `reports/report_tv3.docx` kế thừa style từ `report_tv2.docx`."""
    if not template_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp mẫu định dạng {template_path}")

    with zipfile.ZipFile(template_path, "r") as tpl_zip:
        tpl_entries = {name: tpl_zip.read(name) for name in tpl_zip.namelist()}

    tpl_doc = tpl_entries["word/document.xml"].decode("utf-8")
    body_start = tpl_doc.find("<w:body>")
    sect_start = tpl_doc.find("<w:sectPr")
    sect_end = tpl_doc.find("</w:sectPr>", sect_start) + len("</w:sectPr>")
    doc_preamble = tpl_doc[: body_start + len("<w:body>")]
    sect_pr_xml = tpl_doc[sect_start:sect_end]

    locked_thr = float(best_config["threshold_optimization"]["locked_threshold"])
    val_m = best_config["validation_metrics_at_locked_threshold"]
    test_row = final_metrics_df.loc[final_metrics_df["is_final_test"]].iloc[0]
    dummy_row = final_metrics_df.loc[
        (final_metrics_df["split"] == "test") & (~final_metrics_df["is_final_test"])
    ].iloc[0]

    body = []
    body.append(_xml_paragraph("Dự đoán giao hàng trễ trên Olist – Tối ưu và Đánh giá mô hình", style="Title"))
    body.append(
        _xml_paragraph(
            f"Báo cáo tổng hợp giai đoạn Tuần 3 của Thành viên 3. Trên cơ sở bàn giao của Thành viên 1 và Thành viên 2, "
            f"mô hình Logistic Regression (C=0,1; L2) đạt trạng thái Good Fit được chốt cùng ngưỡng cảnh báo "
            f"{_fmt_vi(locked_thr, 4)} (tối ưu F1 trên Validation đạt {_fmt_vi(val_m['F1'], 4)}). "
            f"Đánh giá một lần duy nhất trên 14.265 đơn Test cho Average Precision = {_fmt_vi(test_row['AP'], 4)} "
            f"(gấp {_fmt_vi(test_row['AP'] / dummy_row['AP'], 2)} lần Dummy Baseline), ROC-AUC = {_fmt_vi(test_row['ROC_AUC'], 4)}, "
            f"phát hiện 228/617 đơn giao trễ (Recall = {_fmt_vi(100 * test_row['Recall'], 2)}%, Precision = {_fmt_vi(100 * test_row['Precision'], 2)}%)."
        )
    )

    # Mục 1
    body.append(_xml_paragraph("1. Thông tin sinh viên và phạm vi phụ trách", style="Heading1"))
    student_line = f"{author}" + (f" (MSSV: {mssv})" if mssv else "")
    header_parts = [student_line]
    if "nhóm 5" not in student_line.lower():
        header_parts.append("Nhóm 5")
    header_parts.append("Môn Máy học")
    header_prefix = " · ".join(header_parts)
    body.append(
        _xml_paragraph(
            f"{header_prefix} · Đề tài: Dự đoán khả năng giao hàng trễ của đơn hàng thương mại điện tử Olist. "
            f"Phụ trách Tuần 3 (Optimization & Evaluation): kiểm tra tái lập Pipeline, tối ưu siêu tham số theo thời gian trên Train, "
            f"phân tích Overfitting/Underfitting, chốt mô hình và ngưỡng trên Validation, đánh giá cuối cùng trên Test, "
            f"giải thích mô hình, phân tích lỗi, lưu Pipeline, xây dựng chức năng dự đoán và hoàn thiện tài liệu, kiểm chứng khả năng chạy lại dự án."
        )
    )

    # Mục 2
    body.append(_xml_paragraph("2. Kiểm tra tái lập Pipeline và bàn giao từ Thành viên 2", style="Heading1"))
    body.append(
        _xml_paragraph(
            "Trước khi tối ưu, toàn bộ 6 điều kiện hợp đồng dữ liệu (input_checks, class_balance, 3 kỳ CV mở rộng, "
            "cô lập tuyệt đối test.csv, đầu ra Preprocessor 46 cột an toàn với bang lạ/NaN và tính tất định atol=1e-12) "
            "đều đạt PASS. Thứ hạng Average Precision của 6 mô hình do TV2 công bố được tái lập chính xác 100%: "
            "Logistic Regression (0,1207) > HistGradientBoosting (0,1114) > Random Forest (0,0977) > KNN (0,0534) > Decision Tree (0,0494) > Dummy (0,0437)."
        )
    )

    # Mục 3
    body.append(_xml_paragraph("3. Tối ưu siêu tham số và phân tích Overfitting / Underfitting", style="Heading1"))
    body.append(_xml_paragraph("3.1. Kết quả tối ưu theo CV thời gian trên Train (68 cấu hình × 3 kỳ)", style="Heading2"))
    body.append(
        _xml_paragraph(
            "Toàn bộ 68 cấu hình thuộc 3 ứng viên hàng đầu (40 cấu hình GridSearchCV của Logistic Regression; "
            "16 cấu hình RandomizedSearchCV của HistGradientBoosting; 12 cấu hình RandomizedSearchCV của Random Forest) "
            "được đánh giá qua 3 kỳ CV mở rộng trên Train (204 lượt huấn luyện), giữ nguyên quy tắc mỗi kỳ chỉ học tiền xử lý "
            "trên các đơn đã giao xong trước khi kỳ kiểm định bắt đầu."
        )
    )

    best_rows = []
    best_subset = tuning_df.loc[tuning_df["is_best_for_model"]].sort_values("overall_rank")
    for r in best_subset.itertuples(index=False):
        best_rows.append([
            str(r.overall_rank),
            str(r.model),
            _fmt_vi(r.cv_AP_mean, 4),
            _fmt_vi(r.tv2_default_cv_AP, 4),
            f"+{_fmt_vi(r.cv_AP_gain_vs_tv2, 4)}",
            _fmt_vi(r.train_AP_mean, 4),
            _fmt_vi(r.val_AP, 4),
            str(r.fit_status),
        ])
    body.append(
        _xml_table(
            ["Hạng CV", "Mô hình", "CV AP", "Mốc TV2", "Mức tăng", "Train AP", "Val AP", "Trạng thái"],
            best_rows,
            [860, 1940, 1040, 1040, 1100, 1080, 1080, 1220],
            ["center", "left", "right", "right", "right", "right", "right", "center"],
            highlight_rows={0},
        )
    )
    body.append(_xml_paragraph("Nguồn: reports/metrics/tuning_results.csv (cấu hình hạng #1: Logistic Regression với C=0,1, lbfgs, L2, class_weight=null).", style="Small"))

    body.append(_xml_paragraph("3.2. Phân tích Overfitting / Underfitting và chọn mô hình – ngưỡng", style="Heading2"))
    counts_ct = pd.crosstab(tuning_df["model"], tuning_df["fit_status"])
    fit_rows = []
    for m_name in ("Logistic Regression", "HistGradientBoosting", "Random Forest"):
        gf = int(counts_ct.loc[m_name].get("Good Fit", 0))
        ov = int(counts_ct.loc[m_name].get("Overfitting", 0))
        un = int(counts_ct.loc[m_name].get("Underfitting", 0))
        fit_rows.append([m_name, str(gf), str(ov), str(un), str(gf + ov + un)])
    fit_rows.append([
        "Tổng cộng",
        str(int((tuning_df["fit_status"] == "Good Fit").sum())),
        str(int((tuning_df["fit_status"] == "Overfitting").sum())),
        str(int((tuning_df["fit_status"] == "Underfitting").sum())),
        str(len(tuning_df)),
    ])
    body.append(
        _xml_table(
            ["Họ mô hình", "Good Fit", "Overfitting", "Underfitting", "Tổng cấu hình"],
            fit_rows,
            [3360, 1400, 1500, 1500, 1600],
            ["left", "right", "right", "right", "right"],
            highlight_rows={3},
        )
    )
    body.append(
        _xml_paragraph(
            "Logistic Regression duy trì tổng quát hóa ổn định (34/40 cấu hình Good Fit, 0 Overfitting, 6 Underfitting khi C <= 0,01). "
            "Ngược lại, Random Forest (max_depth=16) đạt Train AP tới 0,6590–0,8938 nhưng tụt còn 0,1255–0,1290 trên CV (Overfitting nặng); "
            "HistGradientBoosting với cây sâu cũng xuất hiện 8/16 cấu hình Overfitting. Do đó nhóm chốt Logistic Regression hạng #1 (C=0,1, L2) "
            "và quét 12.236 mốc ngưỡng trên Validation để chọn ngưỡng tối ưu F1 = 0,115349 trước khi mở tập Test."
        )
    )

    comp = best_config["validation_threshold_comparison"]
    thr_rows = []
    for label, name_vi in [
        ("default_0.50", "Mô hình chốt @ 0,50 mặc định"),
        ("tv2_baseline_lr_default", "TV2 Logistic Regression (balanced, 0,50)"),
        ("reference_max_f2", "Tham chiếu max_F2 trên Validation"),
        ("locked_max_f1", "Ngưỡng chốt chính thức (max_F1)"),
    ]:
        m = comp[label]
        thr_rows.append([
            name_vi,
            _fmt_vi(m["threshold"], 4),
            f"{_fmt_vi(100 * m['Precision'], 2)}%",
            f"{_fmt_vi(100 * m['Recall'], 2)}%",
            _fmt_vi(m["F1"], 4),
            _fmt_int(m["TP"]),
            _fmt_int(m["FP"]),
            _fmt_int(m["alert_count"]),
        ])
    body.append(
        _xml_table(
            ["Cấu hình trên Validation", "Ngưỡng", "Precision", "Recall", "F1", "TP", "FP", "Cảnh báo"],
            thr_rows,
            [2760, 960, 1020, 940, 880, 840, 920, 1040],
            ["left", "right", "right", "right", "right", "right", "right", "right"],
            highlight_rows={3},
        )
    )
    body.append(_xml_paragraph("So với cấu hình mặc định của TV2, F1 trên Validation tăng từ 0,1621 lên 0,2135 (+0,0514) và số cảnh báo sai giảm 70,0% (từ 3.684 xuống 1.105 đơn).", style="Small"))

    # Mục 4
    body.append(_xml_paragraph("4. Kết quả đánh giá cuối cùng trên tập Test (14.265 đơn)", style="Heading1"))
    body.append(
        _xml_paragraph(
            "Pipeline chốt chỉ được huấn luyện trên tập Train (63.476 đơn), giữ nguyên siêu tham số và ngưỡng 0,115349 "
            "khi mở tập Test một lần duy nhất (ranh giới thời gian kiểm định: đơn Validation cuối giao xong ngày 19/06/2018 02:44:33, "
            "trước đơn Test đầu tiên xác nhận lúc 19/06/2018 04:17:07). Bảng dưới đối chiếu kết quả trên cả 3 tập và Dummy Baseline:"
        )
    )

    fm_rows = []
    for r in final_metrics_df.itertuples(index=False):
        fm_rows.append([
            str(r.split),
            str(r.model),
            _fmt_int(r.n_orders),
            _fmt_vi(r.AP, 4),
            _fmt_vi(r.ROC_AUC, 4),
            f"{_fmt_vi(100 * r.Precision, 2)}%",
            f"{_fmt_vi(100 * r.Recall, 2)}%",
            _fmt_vi(r.F1, 4),
            _fmt_int(r.alert_count),
        ])
    body.append(
        _xml_table(
            ["Tập", "Mô hình", "Số đơn", "AP", "ROC-AUC", "Precision", "Recall", "F1", "Cảnh báo"],
            fm_rows,
            [920, 1780, 920, 880, 960, 1020, 960, 880, 1040],
            ["left", "left", "right", "right", "right", "right", "right", "right", "right"],
            highlight_rows={2},
        )
    )

    cm_rows = []
    for r in confusion_df.itertuples(index=False):
        cm_rows.append([
            str(r.outcome),
            str(r.actual_name),
            str(r.predicted_name),
            _fmt_int(r.count),
            f"{_fmt_vi(r.percent_of_total, 2)}%",
            f"{_fmt_vi(r.percent_of_actual, 2)}%",
        ])
    body.append(
        _xml_table(
            ["Nhóm", "Thực tế", "Dự đoán", "Số đơn", "Tỷ lệ tổng Test", "Tỷ lệ theo lớp thực tế"],
            cm_rows,
            [900, 1960, 1960, 1200, 1540, 1800],
            ["center", "left", "left", "right", "right", "right"],
            highlight_rows={3},
        )
    )
    body.append(_xml_paragraph("Nguồn: reports/metrics/final_metrics.csv và confusion_matrix.csv. Kết quả Test vượt Dummy Baseline trên cả AP (gấp 1,88 lần), ROC-AUC (0,6687 vs 0,5000) và Precision Lift (1,59 lần).", style="Small"))

    # Mục 5
    body.append(_xml_paragraph("5. Giải thích mô hình và phân tích lỗi trên tập Test", style="Heading1"))
    body.append(_xml_paragraph("5.1. Feature Importance (Trọng số chuẩn hóa & Permutation Importance)", style="Heading2"))
    body.append(
        _xml_paragraph(
            "Do tất cả 19 biến số đã qua StandardScaler và biến customer_state được mã hóa one-hot, độ lớn tuyệt đối của hệ số β "
            "phản ánh trực tiếp mức tác động vào log-odds giao trễ, kết hợp cùng Permutation Importance (mức sụt giảm AP khi hoán vị đặc trưng trên Validation và Test):"
        )
    )

    fi_rows = []
    for r in fi_df.head(10).itertuples(index=False):
        fi_rows.append([
            str(r.importance_rank),
            str(r.encoded_feature),
            str(r.feature_group),
            _fmt_vi(r.coefficient, 4),
            _fmt_vi(r.odds_ratio, 3),
            str(r.direction),
        ])
    body.append(
        _xml_table(
            ["Hạng", "Đặc trưng (sau mã hóa)", "Nhóm", "Hệ số β", "Odds Ratio", "Chiều tác động"],
            fi_rows,
            [700, 2400, 1200, 1200, 1300, 2560],
            ["center", "left", "center", "right", "right", "left"],
        )
    )

    top_perm = raw_perm_df.head(5)
    perm_text = "; ".join(
        f"{r.source_feature} (ΔAP Val={_fmt_vi(r.perm_ap_drop_val, 4)}, Test={_fmt_vi(r.perm_ap_drop_test, 4)})"
        for r in top_perm.itertuples(index=False)
    )
    body.append(
        _xml_paragraph(
            f"Theo Permutation Importance ở cấp 20 đặc trưng gốc, 5 yếu tố quyết định chất lượng xếp hạng rủi ro của mô hình gồm: {perm_text}. "
            f"Đặc biệt, promised_days (β = -0,6246; Odds Ratio = 0,535) là biến số mạnh nhất (thời gian hứa giao càng dài thì xác suất trễ càng giảm), "
            f"tiếp theo là vị trí bang khách hàng (AL, RJ, MA làm tăng rủi ro; PR, MG, SP, DF làm giảm rủi ro) và tỷ lệ giao nội bang same_state_ratio (β = -0,3081)."
        )
    )

    body.append(_xml_paragraph("5.2. Phân tích lỗi dự đoán trên tập Test (3.080 FP và 389 FN)", style="Heading2"))
    ea_rows = []
    ea_sub = ea_df.loc[ea_df["analysis_type"].isin(["outcome_profile", "by_shipping_route"])]
    for r in ea_sub.itertuples(index=False):
        ea_rows.append([
            str(r.segment),
            _fmt_int(r.n_orders),
            f"{_fmt_vi(r.share_pct, 1)}%",
            _fmt_int(r.FP),
            _fmt_int(r.FN),
            _fmt_vi(r.mean_promised_days, 1),
            _fmt_vi(r.mean_max_distance_km, 1),
            _fmt_vi(100 * r.mean_same_state_ratio, 1) + "%",
        ])
    body.append(
        _xml_table(
            ["Phân khúc (Outcome / Tuyến)", "Số đơn", "Tỷ trọng", "FP", "FN", "SLA TB (ngày)", "Cự ly TB (km)", "Nội bang TB"],
            ea_rows,
            [2560, 960, 960, 880, 840, 1080, 1080, 1000],
            ["left", "right", "right", "right", "right", "right", "right", "right"],
            highlight_rows={1, 2},
        )
    )
    body.append(
        _xml_paragraph(
            "Hai cơ chế sinh lỗi chính trên Test được xác định rõ: "
            "(1) Lỗi False Positive (3.080 đơn): tập trung ở tuyến liên bang xa (cự ly TB 944,0 km, nội bang chỉ 7,5%). "
            "Do chính sách hứa giao của Olist trên Test rút ngắn mạnh (promised_days TB giảm 22,5% từ 24,22 ngày ở Validation xuống 18,78 ngày ở Test), "
            "mô hình tuyến tính tự động đẩy xác suất rủi ro lên vượt ngưỡng 0,1153, kéo tỷ lệ phát cảnh báo từ 10,63% lên 23,19% dù thực tế vận hành giai đoạn cuối vẫn giao kịp. "
            "(2) Lỗi False Negative (389 đơn trễ bị bỏ sót): tập trung ở các đơn nội bang cự ly rất gần (tỷ lệ cùng bang TB 82,8%, trung vị khoảng cách 82,3 km) "
            "có hạn giao rất gấp (trung vị promised_days chỉ 8,0 ngày); hệ số âm mạnh của same_state_ratio và các bang lớn như SP làm xác suất dự đoán bị kéo xuống dưới ngưỡng (TB chỉ 0,081). "
            "Theo đúng kỷ luật khoa học, nhóm ghi nhận kết quả này và tuyệt đối không chỉnh lại siêu tham số hay ngưỡng dựa trên tập Test."
        )
    )

    # Mục 6
    body.append(_xml_paragraph("6. Nhận xét tổng hợp, hạn chế và hướng cải tiến", style="Heading1"))
    body.append(
        _xml_paragraph(
            "Nhận xét chung: Quy trình Tuần 3 đã tái lập đầy đủ chuỗi xử lý từ TV1–TV2, cải thiện chất lượng xếp hạng trên CV và Validation "
            "(AP Validation tăng từ 0,1207 lên 0,1250; F1 tăng từ 0,1621 lên 0,2135; cắt giảm 70,0% cảnh báo sai trên Validation) và chứng minh năng lực "
            "phát hiện rủi ro vượt trội Baseline trên tập Test (Recall giữ vững 36,95%, AP gấp 1,88 lần ngẫu nhiên).\n"
            "Bốn hạn chế chính của mô hình hiện tại gồm:\n"
            "1. Dịch chuyển phân phối theo thời gian (Covariate/Concept Drift): chính sách rút ngắn promised_days và cải thiện tốc độ vận hành ở giai đoạn cuối (06–08/2018) làm giảm ROC-AUC từ 0,7689 xuống 0,6687 và nhân đôi tỷ lệ cảnh báo FP khi dùng ngưỡng tĩnh.\n"
            "2. Giả định cộng tính tuyến tính của Logistic Regression: chưa nắm bắt được tương tác phi tuyến (ví dụ đơn nội bang nhưng SLA siêu ngắn <=10 ngày vẫn dễ trễ do chặng giao cuối hoặc quá tải nhà bán).\n"
            "3. Giới hạn dữ liệu tại thời điểm xác nhận đơn (order_approved_at): thiếu thông tin năng lực xử lý đơn tồn đọng của từng người bán/đơn vị vận chuyển, đồng thời vẫn phụ thuộc 5 giả định khả dụng đặc trưng đã ghi nhận ở leakage_checks.csv.\n"
            "4. Xác suất dự đoán chưa qua hiệu chỉnh hậu nghiệm (Probability Calibration) và chưa tách theo chi phí nghiệp vụ riêng của từng khu vực/bang.\n"
            "Đề xuất phát triển tiếp: bổ sung đặc trưng tương tác (promised_days / max_distance_km, tỷ trọng tồn đọng đơn của seller), hiệu chỉnh xác suất (Isotonic/Platt trên Validation), và tái huấn luyện định kỳ theo cửa sổ trượt để thích nghi khi SLA sàn thương mại điện tử thay đổi."
        )
    )
    body.append(
        _xml_paragraph(
            "Tổng hợp sản phẩm bàn giao Tuần 3 (Nhiệm vụ 01–10; hạng mục Dashboard Power BI lược bỏ theo yêu cầu Nhóm trưởng): "
            "scripts/model_tuning.py, scripts/evaluate.py, scripts/model_interpretation.py, scripts/predict.py, "
            "tests/test_predict.py (13/13 kiểm thử đạt; toàn dự án 32/32 đạt), models/best_model.joblib, "
            "reports/metrics/{tuning_results.csv, best_params.json, final_metrics.csv, confusion_matrix.csv, "
            "predictions.csv, feature_importance.csv, error_analysis.csv}, "
            "reports/evaluation/{01_tuning_overfitting_comparison.png, 02_validation_threshold_optimization.png, "
            "03_final_test_evaluation.png, 04_feature_importance.png, 05_error_analysis_and_drift.png}, "
            "reports/report_tv3.docx, reports/project_checklist.md, bao_cao_thanh_vien_3.md, README.md và requirements.txt.",
            style="Small",
        )
    )

    new_doc_xml = f"{doc_preamble}{''.join(body)}{sect_pr_xml}</w:body></w:document>"

    # Cập nhật header, footer và metadata core.xml
    new_header_xml = (
        "<?xml version='1.0' encoding='UTF-8' standalone='yes'?>"
        "<w:hdr xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">"
        "<w:p><w:pPr><w:pStyle w:val=\"Running\"/><w:tabs><w:tab w:pos=\"9360\" w:val=\"right\"/></w:tabs></w:pPr>"
        "<w:r><w:rPr><w:b/></w:rPr><w:t xml:space=\"preserve\">MÁY HỌC     /     NHÓM 5</w:t></w:r>"
        "<w:r><w:tab/></w:r><w:r><w:t>Báo cáo thành viên 3</w:t></w:r></w:p></w:hdr>"
    )
    new_footer_xml = (
        "<?xml version='1.0' encoding='UTF-8' standalone='yes'?>"
        "<w:ftr xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">"
        "<w:p><w:pPr><w:pStyle w:val=\"Running\"/><w:tabs><w:tab w:pos=\"9360\" w:val=\"right\"/></w:tabs></w:pPr>"
        "<w:r><w:t>Olist, giai đoạn tối ưu và đánh giá mô hình</w:t></w:r>"
        "<w:r><w:tab/></w:r><w:r><w:t xml:space=\"preserve\">Trang </w:t></w:r>"
        "<w:fldSimple w:instr=\"PAGE\"/><w:r><w:t xml:space=\"preserve\"> / </w:t></w:r>"
        "<w:fldSimple w:instr=\"NUMPAGES\"/></w:p></w:ftr>"
    )
    new_core_xml = (
        "<?xml version='1.0' encoding='UTF-8' standalone='yes'?>"
        "<cp:coreProperties xmlns:cp=\"http://schemas.openxmlformats.org/package/2006/metadata/core-properties\" "
        "xmlns:dc=\"http://purl.org/dc/elements/1.1/\" xmlns:dcterms=\"http://purl.org/dc/terms/\" "
        "xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">"
        "<dc:title>Dự đoán giao hàng trễ trên Olist – Báo cáo Thành viên 3</dc:title>"
        "<dc:subject>Máy học, nhóm 5, báo cáo thành viên 3</dc:subject>"
        f"<dc:creator>{escape(author)}</dc:creator>"
        "<cp:revision>1</cp:revision>"
        "</cp:coreProperties>"
    )

    tpl_entries["word/document.xml"] = new_doc_xml.encode("utf-8")
    tpl_entries["word/header1.xml"] = new_header_xml.encode("utf-8")
    tpl_entries["word/footer1.xml"] = new_footer_xml.encode("utf-8")
    tpl_entries["docProps/core.xml"] = new_core_xml.encode("utf-8")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(report_path, "w", compression=zipfile.ZIP_DEFLATED) as out_zip:
        for name, payload in tpl_entries.items():
            out_zip.writestr(name, payload)

    validate_docx_file(report_path, expected_tables=7)
    return report_path


def _configure_plot_style() -> None:
    """Thiết lập phong cách biểu đồ thống nhất, hỗ trợ đầy đủ tiếng Việt."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.titlesize": 12.2,
        "axes.titleweight": "bold",
        "axes.titlecolor": CHART_COLORS["navy"],
        "axes.labelsize": 10.2,
        "axes.labelcolor": CHART_COLORS["navy"],
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#E2E8F0",
        "legend.fontsize": 9.0,
        "savefig.dpi": 180,
        "savefig.facecolor": "#FFFFFF",
    })


def _style_axis(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.65, color=CHART_COLORS["grid"], alpha=0.75)
    ax.set_axisbelow(True)


def _derive_raw_perm_from_fi(fi_df: pd.DataFrame) -> pd.DataFrame:
    """Tái dựng bảng Permutation Importance cấp 20 đặc trưng gốc từ feature_importance.csv."""
    grouped = (
        fi_df.groupby("source_feature", as_index=False)
        .agg(
            feature_group=("feature_group", "first"),
            perm_ap_drop_val=("source_perm_ap_drop_val", "first"),
            perm_ap_std_val=("source_perm_ap_std_val", "first"),
            perm_ap_drop_test=("source_perm_ap_drop_test", "first"),
            perm_ap_std_test=("source_perm_ap_std_test", "first"),
        )
        .sort_values(by=["perm_ap_drop_val", "source_feature"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )
    return grouped


def plot_tuning_overfitting(tuning_df: pd.DataFrame, out_path: Path) -> Path:
    """Biểu đồ 1: So sánh Train/CV/Validation AP và phân bố 68 cấu hình theo trạng thái fit."""
    _configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.9), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A: Top cấu hình mỗi họ mô hình
    best = tuning_df.loc[tuning_df["is_best_for_model"]].sort_values("overall_rank").reset_index(drop=True)
    labels = [
        f"{r.model}\n(Hạng #{int(r.overall_rank)} · {r.fit_status})"
        for r in best.itertuples(index=False)
    ]
    x = np.arange(len(best))
    w = 0.255

    bars_tr = ax1.bar(
        x - w, best["full_train_AP"], width=w,
        color=CHART_COLORS["navy"], label="Full Train AP (63.476 đơn)",
    )
    bars_cv = ax1.bar(
        x, best["cv_AP_mean"], width=w,
        color=CHART_COLORS["primary"], label="CV AP trung bình (3 kỳ ± 1 std)",
        yerr=best["cv_AP_std"], capsize=4,
        error_kw={"elinewidth": 1.2, "ecolor": "#1E3A8A"},
    )
    bars_val = ax1.bar(
        x + w, best["val_AP"], width=w,
        color=CHART_COLORS["success"], label="Validation AP (12.237 đơn)",
    )

    for b in bars_tr:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.009, _fmt_vi(h, 4), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=CHART_COLORS["navy"])
    for b, std_val in zip(bars_cv, best["cv_AP_std"]):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + std_val + 0.012, f"{_fmt_vi(h, 4)}\n(±{_fmt_vi(std_val, 3)})", ha="center", va="bottom", fontsize=7.6, color="#1E3A8A")
    for b in bars_val:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.009, _fmt_vi(h, 4), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=CHART_COLORS["success"])

    ax1.set_title("A. Ứng viên tốt nhất của từng họ mô hình", pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.0)
    ax1.set_ylabel("Average Precision (AP)")
    ax1.set_ylim(0.0, 0.54)
    ax1.legend(loc="upper left")
    _style_axis(ax1, "y")

    # Panel B: Scatter 68 cấu hình (Full Train AP vs Validation AP)
    status_styles = [
        ("Good Fit", CHART_COLORS["success"], "o", 52),
        ("Overfitting", CHART_COLORS["danger"], "^", 62),
        ("Underfitting", CHART_COLORS["warning"], "s", 50),
    ]
    for status, color, marker, size in status_styles:
        sub = tuning_df.loc[tuning_df["fit_status"] == status]
        ax2.scatter(
            sub["full_train_AP"], sub["val_AP"],
            c=color, marker=marker, s=size, alpha=0.82,
            edgecolors="#FFFFFF", linewidths=0.5,
            label=f"{status} ({len(sub)} cấu hình)",
        )

    diag_max = 0.24
    ax2.plot([0.04, diag_max], [0.04, diag_max], linestyle="--", linewidth=1.2, color=CHART_COLORS["muted"], label="Đường chuẩn y = x (Gap = 0)")

    top1 = tuning_df.loc[tuning_df["overall_rank"] == 1].iloc[0]
    ax2.scatter(
        [top1["full_train_AP"]], [top1["val_AP"]],
        marker="*", s=240, color="#FACC15", edgecolors=CHART_COLORS["navy"], linewidths=1.0, zorder=5,
        label="Cấu hình chốt (#1 LR, C=0,1)",
    )
    ax2.annotate(
        "Chốt #1: Logistic Regression\n(C=0,1 · Val AP=0,1250)",
        xy=(top1["full_train_AP"], top1["val_AP"]),
        xytext=(0.24, 0.132),
        fontsize=8.6,
        color=CHART_COLORS["navy"],
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FEF9C3", "edgecolor": "#CA8A04", "linewidth": 0.9},
        arrowprops={"arrowstyle": "->", "color": CHART_COLORS["navy"], "linewidth": 1.1},
    )

    ax2.set_title("B. Phân bố 68 cấu hình: Full Train AP vs Validation AP", pad=12)
    ax2.set_xlabel("Full Train AP (đo trên 63.476 đơn Train)")
    ax2.set_ylabel("Validation AP (đo trên 12.237 đơn Validation)")
    ax2.set_xlim(0.05, 0.62)
    ax2.set_ylim(0.055, 0.145)
    ax2.legend(loc="lower right", fontsize=8.3)
    _style_axis(ax2, "both")

    fig.suptitle(
        "So sánh tối ưu siêu tham số và chẩn đoán Overfitting / Underfitting (Train CV · Full Train · Validation)",
        fontsize=13.6, fontweight="bold", color=CHART_COLORS["navy"], y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_threshold_optimization(
    y_val: np.ndarray,
    prob_val: np.ndarray,
    best_config: dict,
    out_path: Path,
) -> Path:
    """Biểu đồ 2: Đường cong tối ưu ngưỡng (Precision, Recall, F1, F2) trên tập Validation."""
    _configure_plot_style()
    precision, recall, thresholds = precision_recall_curve(y_val, prob_val)
    p = precision[:-1]
    r = recall[:-1]
    t = thresholds

    f1_denom = p + r
    f1 = np.divide(2.0 * p * r, f1_denom, out=np.zeros_like(f1_denom), where=f1_denom > 0)
    f2_denom = 4.0 * p + r
    f2 = np.divide(5.0 * p * r, f2_denom, out=np.zeros_like(f2_denom), where=f2_denom > 0)

    locked_thr = float(best_config["threshold_optimization"]["locked_threshold"])
    ref_f2_thr = float(best_config["threshold_optimization"]["reference_f2_threshold"])
    vm = best_config["validation_metrics_at_locked_threshold"]
    f2_m = best_config["validation_threshold_comparison"]["reference_max_f2"]

    fig, ax = plt.subplots(figsize=(11.8, 6.1))
    ax.plot(t, p, color=CHART_COLORS["primary"], linewidth=2.0, label="Precision")
    ax.plot(t, r, color=CHART_COLORS["success"], linewidth=2.0, label="Recall")
    ax.plot(t, f1, color=CHART_COLORS["danger"], linewidth=2.4, label="F1-score (tiêu chí chốt)")
    ax.plot(t, f2, color=CHART_COLORS["warning"], linewidth=2.0, linestyle="--", label="F2-score (tham chiếu)")

    ax.axvline(
        locked_thr, color=CHART_COLORS["danger"], linestyle="--", linewidth=1.6,
        label=f"Ngưỡng chốt max F1 = {locked_thr:.6f}",
    )
    ax.axvline(
        ref_f2_thr, color=CHART_COLORS["warning"], linestyle=":", linewidth=1.5,
        label=f"Tham chiếu max F2 = {ref_f2_thr:.6f}",
    )

    for metric_val, color in [
        (vm["Precision"], CHART_COLORS["primary"]),
        (vm["Recall"], CHART_COLORS["success"]),
        (vm["F1"], CHART_COLORS["danger"]),
        (vm["F2"], CHART_COLORS["warning"]),
    ]:
        ax.scatter([locked_thr], [metric_val], color=color, s=58, edgecolors="#FFFFFF", linewidths=0.9, zorder=5)

    info_text = (
        f"Ngưỡng chốt: {locked_thr:.6f} (max F1)\n"
        f"• Precision = {_fmt_vi(100 * vm['Precision'], 2)}% ({_fmt_int(vm['TP'])} / {_fmt_int(vm['alert_count'])} cảnh báo)\n"
        f"• Recall      = {_fmt_vi(100 * vm['Recall'], 2)}% ({_fmt_int(vm['TP'])} / {_fmt_int(int(y_val.sum()))} đơn trễ)\n"
        f"• F1-score  = {_fmt_vi(vm['F1'], 4)}  |  F2-score = {_fmt_vi(vm['F2'], 4)}\n"
        f"• Cảnh báo: {_fmt_int(vm['alert_count'])} / {_fmt_int(len(y_val))} đơn ({_fmt_vi(100 * vm['alert_rate'], 2)}%)\n"
        f"• Giảm 70,0% FP so với TV2 mặc định (3.684 → 1.105)"
    )
    ax.text(
        0.215, 0.56, info_text,
        fontsize=8.9, color=CHART_COLORS["navy"], va="center",
        bbox={"boxstyle": "round,pad=0.55", "facecolor": "#F8FAFC", "edgecolor": CHART_COLORS["danger"], "linewidth": 1.0},
    )
    ax.annotate(
        f"max F2 = {_fmt_vi(f2_m['F2'], 4)}",
        xy=(ref_f2_thr, f2_m["F2"]),
        xytext=(0.014, 0.45),
        fontsize=8.2, color="#B45309", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": CHART_COLORS["warning"], "linewidth": 1.0},
    )

    ax.set_title(
        "Đường cong tối ưu ngưỡng phân loại trên tập Validation (12.237 đơn · Logistic Regression)",
        pad=12, fontsize=13.0,
    )
    ax.set_xlabel("Ngưỡng xác suất dự đoán – Threshold (phạm vi xác suất Val: 0,0004 – 0,4001)")
    ax.set_ylabel("Giá trị chỉ số (tỷ lệ 0 – 1)")
    ax.set_xlim(0.0, 0.42)
    ax.set_ylim(0.0, 1.03)
    ax.legend(loc="upper right", fontsize=8.8)
    _style_axis(ax, "both")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_final_test_evaluation(
    predictions_df: pd.DataFrame,
    confusion_df: pd.DataFrame,
    final_metrics_df: pd.DataFrame,
    locked_threshold: float,
    out_path: Path,
) -> Path:
    """Biểu đồ 3: 3 hình ghép đánh giá cuối cùng trên Test (Confusion Matrix, ROC, PR)."""
    _configure_plot_style()
    y_test = predictions_df["late_delivery"].to_numpy(dtype=int)
    prob_test = predictions_df["predicted_probability"].to_numpy(dtype=float)

    cm_counts = confusion_df.set_index("outcome")["count"].to_dict()
    cm_pct = confusion_df.set_index("outcome")["percent_of_total"].to_dict()
    tn, fp, fn, tp = int(cm_counts["TN"]), int(cm_counts["FP"]), int(cm_counts["FN"]), int(cm_counts["TP"])
    test_row = final_metrics_df.loc[final_metrics_df["is_final_test"].astype(bool)].iloc[0]
    dummy_row = final_metrics_df.loc[
        (final_metrics_df["split"] == "test") & (~final_metrics_df["is_final_test"].astype(bool))
    ].iloc[0]

    auc_val = float(roc_auc_score(y_test, prob_test))
    ap_val = float(average_precision_score(y_test, prob_test))
    base_ap = float(dummy_row["AP"])
    op_fpr = fp / (fp + tn)
    op_tpr = tp / (tp + fn)
    op_prec = tp / (tp + fp)

    fig, (ax_cm, ax_roc, ax_pr) = plt.subplots(1, 3, figsize=(16.8, 5.6))

    # Panel 1: Confusion Matrix
    matrix = np.array([[tn, fp], [fn, tp]], dtype=float)
    im = ax_cm.imshow(matrix, cmap="Blues", vmin=0, vmax=max(matrix.ravel()) * 1.08)
    cbar = fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
    cbar.set_label("Số đơn hàng (đơn)", fontsize=9.0, color=CHART_COLORS["navy"])
    cell_specs = [
        (0, 0, "TN", tn, cm_pct["TN"]),
        (0, 1, "FP", fp, cm_pct["FP"]),
        (1, 0, "FN", fn, cm_pct["FN"]),
        (1, 1, "TP", tp, cm_pct["TP"]),
    ]
    threshold_color = matrix.max() * 0.5
    for r_idx, c_idx, tag, cnt, pct in cell_specs:
        txt_color = "#FFFFFF" if matrix[r_idx, c_idx] > threshold_color else CHART_COLORS["navy"]
        ax_cm.text(
            c_idx, r_idx,
            f"{tag}\n{_fmt_int(cnt)}\n({_fmt_vi(pct, 2)}%)",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color=txt_color,
        )
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Đúng hạn / sớm\n(0)", "Cảnh báo trễ\n(1)"])
    ax_cm.set_yticklabels(["Đúng hạn / sớm\n(0)", "Giao trễ\n(1)"])
    ax_cm.set_xlabel("Nhãn dự đoán (Predicted Label)")
    ax_cm.set_ylabel("Nhãn thực tế (Actual Label)")
    ax_cm.set_title("A. Ma trận nhầm lẫn trên Test", pad=12)

    # Panel 2: ROC Curve
    fpr, tpr, _ = roc_curve(y_test, prob_test)
    ax_roc.plot(fpr, tpr, color=CHART_COLORS["primary"], linewidth=2.2, label=f"Logistic Regression (AUC = {_fmt_vi(auc_val, 4)})")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", linewidth=1.3, color=CHART_COLORS["muted"], label="Dummy Baseline (AUC = 0,5000)")
    ax_roc.scatter([op_fpr], [op_tpr], marker="*", s=180, color=CHART_COLORS["danger"], edgecolors="#FFFFFF", linewidths=0.8, zorder=5, label=f"Ngưỡng khóa ({locked_threshold:.4f})")
    ax_roc.annotate(
        f"FPR = {_fmt_vi(100 * op_fpr, 2)}%\nTPR = {_fmt_vi(100 * op_tpr, 2)}%",
        xy=(op_fpr, op_tpr), xytext=(op_fpr + 0.14, op_tpr - 0.12),
        fontsize=8.4, color=CHART_COLORS["danger"], fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": CHART_COLORS["danger"], "linewidth": 1.0},
    )
    ax_roc.set_xlim(-0.01, 1.01)
    ax_roc.set_ylim(-0.01, 1.02)
    ax_roc.set_xlabel("Tỷ lệ dương giả – FPR (False Positive Rate)")
    ax_roc.set_ylabel("Tỷ lệ dương thật – TPR / Recall")
    ax_roc.set_title("B. Đường cong ROC", pad=12)
    ax_roc.legend(loc="lower right", fontsize=8.4)
    _style_axis(ax_roc, "both")

    # Panel 3: Precision–Recall Curve
    prec, rec, _ = precision_recall_curve(y_test, prob_test)
    ap_lift = ap_val / base_ap if base_ap > 0 else 0.0
    ax_pr.plot(rec, prec, color=CHART_COLORS["primary"], linewidth=2.2, label=f"Logistic Regression (AP = {_fmt_vi(ap_val, 4)}; {ap_lift:.2f}×)")
    ax_pr.axhline(base_ap, linestyle="--", linewidth=1.3, color=CHART_COLORS["muted"], label=f"Dummy Baseline (AP = {_fmt_vi(base_ap, 4)})")
    ax_pr.scatter([op_tpr], [op_prec], marker="*", s=180, color=CHART_COLORS["danger"], edgecolors="#FFFFFF", linewidths=0.8, zorder=5, label=f"Ngưỡng khóa ({locked_threshold:.4f})")
    ax_pr.annotate(
        f"Recall = {_fmt_vi(100 * op_tpr, 2)}%\nPrecision = {_fmt_vi(100 * op_prec, 2)}%",
        xy=(op_tpr, op_prec), xytext=(op_tpr + 0.10, op_prec + 0.11),
        fontsize=8.4, color=CHART_COLORS["danger"], fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": CHART_COLORS["danger"], "linewidth": 1.0},
    )
    ax_pr.set_xlim(-0.01, 1.01)
    ax_pr.set_ylim(0.0, 0.45)
    ax_pr.set_xlabel("Recall (độ bao phủ đơn trễ)")
    ax_pr.set_ylabel("Precision (tỷ lệ cảnh báo đúng; thang 0 – 0,45)")
    ax_pr.set_title("C. Đường cong Precision–Recall", pad=12)
    ax_pr.legend(loc="upper right", fontsize=8.4)
    _style_axis(ax_pr, "both")

    fig.suptitle(
        f"Đánh giá cuối cùng trên tập Test ({_fmt_int(len(y_test))} đơn · {int(y_test.sum())} đơn trễ = {_fmt_vi(100 * float(test_row['positive_rate']), 2)}% · Ngưỡng khóa = {locked_threshold:.6f})",
        fontsize=13.5, fontweight="bold", color=CHART_COLORS["navy"], y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_feature_importance(
    fi_df: pd.DataFrame,
    raw_perm_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Biểu đồ 4: Top 12 đặc trưng theo hệ số chuẩn hóa β (kèm OR) và Top 10 Permutation Importance."""
    _configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.4, 6.8), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A: Top 12 theo |coefficient|
    top_coef = fi_df.head(12).iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(top_coef))
    bar_colors = [CHART_COLORS["danger"] if c > 0 else CHART_COLORS["success"] for c in top_coef["coefficient"]]
    ax1.barh(y_pos, top_coef["coefficient"], height=0.66, color=bar_colors, edgecolor="#FFFFFF", linewidth=0.5)
    ax1.axvline(0, color=CHART_COLORS["navy"], linewidth=1.0)

    for i, r in enumerate(top_coef.itertuples(index=False)):
        coef = float(r.coefficient)
        label_txt = f"{_fmt_vi(coef, 2)} (OR {_fmt_vi(r.odds_ratio, 2)})"
        if coef >= 0:
            ax1.text(coef + 0.025, i, label_txt, va="center", ha="left", fontsize=8.3, color=CHART_COLORS["navy"])
        else:
            ax1.text(coef - 0.025, i, label_txt, va="center", ha="right", fontsize=8.3, color=CHART_COLORS["navy"])

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top_coef["encoded_feature"], fontsize=9.2)
    ax1.set_xlim(-1.12, 1.40)
    ax1.set_xlabel("Hệ số chuẩn hóa β (log-odds; kèm Odds Ratio trong ngoặc)")
    ax1.set_title("A. Top 12 đặc trưng mã hóa theo |β| (Logistic Regression)", pad=12)

    from matplotlib.patches import Patch
    ax1.legend(
        handles=[
            Patch(facecolor=CHART_COLORS["danger"], label="Tăng nguy cơ trễ (β > 0)"),
            Patch(facecolor=CHART_COLORS["success"], label="Giảm nguy cơ trễ (β < 0)"),
        ],
        loc="lower right", fontsize=8.6,
    )
    _style_axis(ax1, "x")

    # Panel B: Top 10 Permutation Importance (ΔAP trên Validation & Test)
    top_perm = raw_perm_df.head(10).iloc[::-1].reset_index(drop=True)
    y_perm = np.arange(len(top_perm))
    bh = 0.36
    ax2.barh(
        y_perm + bh / 2, top_perm["perm_ap_drop_val"], height=bh,
        color=CHART_COLORS["primary"], label="Validation (ΔAP ± std)",
        xerr=top_perm["perm_ap_std_val"], capsize=2.8,
        error_kw={"elinewidth": 0.95, "ecolor": "#1E3A8A"},
    )
    ax2.barh(
        y_perm - bh / 2, top_perm["perm_ap_drop_test"], height=bh,
        color=CHART_COLORS["warning"], label="Test (ΔAP ± std)",
        xerr=top_perm["perm_ap_std_test"], capsize=2.8,
        error_kw={"elinewidth": 0.95, "ecolor": "#92400E"},
    )
    ax2.axvline(0, color=CHART_COLORS["navy"], linewidth=1.0)

    for i, r in enumerate(top_perm.itertuples(index=False)):
        vv = float(r.perm_ap_drop_val)
        vs = float(r.perm_ap_std_val)
        tv = float(r.perm_ap_drop_test)
        ts = float(r.perm_ap_std_test)
        ax2.text(vv + vs + 0.0018, i + bh / 2, _fmt_vi(vv, 4), va="center", ha="left", fontsize=7.6, color="#1E3A8A", fontweight="bold")
        if tv >= 0:
            ax2.text(tv + ts + 0.0018, i - bh / 2, _fmt_vi(tv, 4), va="center", ha="left", fontsize=7.4, color="#92400E")
        else:
            ax2.text(tv - ts - 0.0018, i - bh / 2, _fmt_vi(tv, 4), va="center", ha="right", fontsize=7.4, color="#92400E")

    ax2.set_yticks(y_perm)
    ax2.set_yticklabels(top_perm["source_feature"], fontsize=9.2)
    ax2.set_xlim(-0.045, 0.076)
    ax2.set_xlabel("Mức sụt giảm Average Precision khi hoán vị đặc trưng (ΔAP)")
    ax2.set_title("B. Top 10 đặc trưng gốc theo Permutation Importance", pad=12)
    ax2.legend(loc="lower right", fontsize=8.6)
    _style_axis(ax2, "x")

    fig.suptitle(
        "Giải thích độ quan trọng đặc trưng (Trọng số chuẩn hóa β & Permutation Importance — promised_days đứng đầu)",
        fontsize=13.4, fontweight="bold", color=CHART_COLORS["navy"], y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_error_analysis_and_drift(
    ea_df: pd.DataFrame,
    train_days: pd.Series,
    val_days: pd.Series,
    test_days: pd.Series,
    out_path: Path,
) -> Path:
    """Biểu đồ 5: Phân bố FP/FN theo tuyến vận chuyển và dịch chuyển phân phối promised_days."""
    _configure_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.0), gridspec_kw={"width_ratios": [1.02, 1.05]})

    # Panel A: FP / FN theo tuyến vận chuyển
    routes = ea_df.loc[ea_df["analysis_type"] == "by_shipping_route"].reset_index(drop=True)
    route_labels = [
        str(s).replace(" (", "\n(").replace(" thiếu tọa độ", "\nthiếu tọa độ")
        for s in routes["segment"]
    ]
    x = np.arange(len(routes))
    w = 0.36
    total_fp = int(routes["FP"].sum())
    total_fn = int(routes["FN"].sum())

    b_fp = ax1.bar(x - w / 2, routes["FP"], width=w, color=CHART_COLORS["danger"], label=f"FP – Cảnh báo sai ({_fmt_int(total_fp)} đơn)")
    b_fn = ax1.bar(x + w / 2, routes["FN"], width=w, color=CHART_COLORS["warning"], label=f"FN – Bỏ sót đơn trễ ({_fmt_int(total_fn)} đơn)")

    for b in b_fp:
        h = int(round(b.get_height()))
        pct = 100.0 * h / total_fp if total_fp > 0 else 0.0
        txt = f"{_fmt_int(h)}\n({_fmt_vi(pct, 1)}%)" if h >= 50 else f"{_fmt_int(h)}"
        ax1.text(b.get_x() + b.get_width() / 2, h + 38, txt, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#991B1B")
    for b in b_fn:
        h = int(round(b.get_height()))
        pct = 100.0 * h / total_fn if total_fn > 0 else 0.0
        txt = f"{_fmt_int(h)}\n({_fmt_vi(pct, 1)}%)" if h >= 40 else f"{_fmt_int(h)}"
        ax1.text(b.get_x() + b.get_width() / 2, h + 38, txt, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#92400E")

    ax1.set_xticks(x)
    ax1.set_xticklabels(route_labels, fontsize=8.9)
    ax1.set_ylim(0, 2480)
    ax1.set_ylabel("Số đơn hàng dự đoán sai (đơn)")
    ax1.set_title("A. Phân bố lỗi FP / FN theo tuyến vận chuyển (Test)", pad=12)
    ax1.legend(loc="upper left", fontsize=8.8)
    _style_axis(ax1, "y")

    # Panel B: Dịch chuyển phân phối promised_days giữa Train / Validation / Test
    grid = np.linspace(0, 60, 400)
    series_specs = [
        ("Train", train_days.dropna().to_numpy(dtype=float), CHART_COLORS["primary"]),
        ("Validation", val_days.dropna().to_numpy(dtype=float), CHART_COLORS["success"]),
        ("Test", test_days.dropna().to_numpy(dtype=float), CHART_COLORS["danger"]),
    ]
    means = {}
    for name, values, color in series_specs:
        mean_val = float(np.mean(values))
        means[name] = mean_val
        clipped = values[(values >= 0) & (values <= 60)]
        kde = gaussian_kde(clipped, bw_method=0.28)
        density = kde(grid)
        ax2.plot(grid, density, color=color, linewidth=2.2, label=f"{name} (n={_fmt_int(len(values))}, TB = {_fmt_vi(mean_val, 2)} ngày)")
        ax2.fill_between(grid, density, color=color, alpha=0.10)
        ax2.axvline(mean_val, color=color, linestyle="--", linewidth=1.35, alpha=0.9)

    drift_pct = 100.0 * (means["Test"] - means["Validation"]) / means["Validation"]
    ax2.annotate(
        "",
        xy=(means["Test"], 0.0565),
        xytext=(means["Validation"], 0.0565),
        arrowprops={"arrowstyle": "<->", "color": CHART_COLORS["danger"], "linewidth": 1.6},
    )
    ax2.annotate(
        f"Test − Validation:\n{_fmt_vi(drift_pct, 1)}% ({_fmt_vi(means['Test'] - means['Validation'], 2)} ngày)",
        xy=((means["Test"] + means["Validation"]) / 2.0, 0.057),
        xytext=(31.0, 0.0535),
        fontsize=8.7, fontweight="bold", color=CHART_COLORS["danger"],
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#FEF2F2", "edgecolor": CHART_COLORS["danger"], "linewidth": 0.9},
        arrowprops={"arrowstyle": "->", "color": CHART_COLORS["danger"], "linewidth": 1.1, "connectionstyle": "arc3,rad=0.12"},
    )
    ax2.set_xlim(0, 60)
    ax2.set_ylim(0, 0.072)
    ax2.set_xlabel("Thời hạn hứa giao – promised_days (ngày; hiển thị 0–60 ngày, >99,7% dữ liệu)")
    ax2.set_ylabel("Mật độ xác suất (Density)")
    ax2.set_title("B. Dịch chuyển phân phối promised_days theo thời gian", pad=12)
    ax2.legend(loc="upper right", fontsize=8.4)
    _style_axis(ax2, "both")

    fig.suptitle(
        "Phân tích lỗi dự đoán trên tập Test và hiện tượng dịch chuyển phân phối (Temporal Drift)",
        fontsize=13.5, fontweight="bold", color=CHART_COLORS["navy"], y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_evaluation_charts(
    data=None,
    test_df: pd.DataFrame | None = None,
    best_config: dict | None = None,
    pipe=None,
    tuning_df: pd.DataFrame | None = None,
    final_metrics_df: pd.DataFrame | None = None,
    confusion_df: pd.DataFrame | None = None,
    predictions_df: pd.DataFrame | None = None,
    fi_df: pd.DataFrame | None = None,
    raw_perm_df: pd.DataFrame | None = None,
    ea_df: pd.DataFrame | None = None,
    metrics_dir: Path | None = None,
    eval_dir: Path | None = None,
) -> list[Path]:
    """Sinh và kiểm tra đầy đủ 5 biểu đồ PNG Giai đoạn 3 vào reports/evaluation/."""
    resolved_metrics = Path(metrics_dir) if metrics_dir is not None else cfg.REPORTS / "metrics"
    out_dir = Path(eval_dir) if eval_dir is not None else DEFAULT_EVAL_FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if data is None:
        data = prepare_data()
    if test_df is None:
        test_df = pd.read_csv(cfg.PROCESSED / "test.csv")
    if best_config is None:
        best_config = load_best_params(metrics_dir=resolved_metrics)
    if pipe is None:
        pipe, locked_threshold = build_locked_pipeline(data=data, best_config=best_config)
    else:
        locked_threshold = float(best_config["threshold_optimization"]["locked_threshold"])

    if tuning_df is None:
        tuning_df = pd.read_csv(resolved_metrics / "tuning_results.csv")
    if final_metrics_df is None:
        final_metrics_df = pd.read_csv(resolved_metrics / "final_metrics.csv")
    if confusion_df is None:
        confusion_df = pd.read_csv(resolved_metrics / "confusion_matrix.csv")
    if predictions_df is None:
        predictions_df = pd.read_csv(resolved_metrics / "predictions.csv")
    if fi_df is None:
        fi_df = pd.read_csv(resolved_metrics / "feature_importance.csv")
    if raw_perm_df is None:
        raw_perm_df = _derive_raw_perm_from_fi(fi_df)
    if ea_df is None:
        ea_df = pd.read_csv(resolved_metrics / "error_analysis.csv")

    y_val = data.validation[cfg.TARGET].to_numpy(dtype=int)
    prob_val = pipe.predict_proba(data.validation[cfg.FEATURES])[:, 1]

    paths = [
        plot_tuning_overfitting(tuning_df, out_dir / EVAL_CHART_FILES[0]),
        plot_threshold_optimization(y_val, prob_val, best_config, out_dir / EVAL_CHART_FILES[1]),
        plot_final_test_evaluation(predictions_df, confusion_df, final_metrics_df, locked_threshold, out_dir / EVAL_CHART_FILES[2]),
        plot_feature_importance(fi_df, raw_perm_df, out_dir / EVAL_CHART_FILES[3]),
        plot_error_analysis_and_drift(
            ea_df,
            data.train["promised_days"],
            data.validation["promised_days"],
            test_df["promised_days"],
            out_dir / EVAL_CHART_FILES[4],
        ),
    ]

    for p in paths:
        if not p.is_file() or p.stat().st_size < 20_000:
            raise AssertionError(f"Biểu đồ không hợp lệ hoặc quá nhỏ: {p}")
    return paths


def run_interpretation(
    metrics_dir: Path | None = None,
    report_path: Path | None = None,
    eval_dir: Path | None = None,
    charts_only: bool = False,
    author: str = "Đỗ Thành Trực – Thành viên 3",
    mssv: str = "2451062043",
) -> dict:
    """Chạy toàn bộ Nhiệm vụ 07: Feature Importance, Error Analysis, 5 biểu đồ PNG và báo cáo Word."""
    print("=== NHIỆM VỤ 07 (TV3): GIẢI THÍCH MÔ HÌNH, PHÂN TÍCH LỖI, BIỂU ĐỒ & BÁO CÁO WORD ===")
    print(
        f"Môi trường hiện tại : Python {sys.version.split()[0]} | "
        f"pandas {pd.__version__} | scikit-learn {sklearn.__version__}"
    )

    resolved_dir = Path(metrics_dir) if metrics_dir is not None else cfg.REPORTS / "metrics"
    out_report = Path(report_path) if report_path is not None else cfg.REPORTS / "report_tv3.docx"
    out_eval = Path(eval_dir) if eval_dir is not None else DEFAULT_EVAL_FIGURES_DIR

    snapshots = snapshot_protected_files(resolved_dir)
    data = prepare_data()
    best_config = load_best_params(metrics_dir=resolved_dir)
    pipe, locked_threshold = build_locked_pipeline(data=data, best_config=best_config)

    test_df = pd.read_csv(cfg.PROCESSED / "test.csv")
    tuning_df = pd.read_csv(resolved_dir / "tuning_results.csv")
    final_metrics_df = pd.read_csv(resolved_dir / "final_metrics.csv")
    confusion_df = pd.read_csv(resolved_dir / "confusion_matrix.csv")
    predictions_df = pd.read_csv(resolved_dir / "predictions.csv")

    if charts_only:
        print(f"\n[Chế độ --charts-only] Vẽ lại 5 biểu đồ PNG vào {out_eval}:")
        chart_paths = generate_evaluation_charts(
            data=data,
            test_df=test_df,
            best_config=best_config,
            pipe=pipe,
            tuning_df=tuning_df,
            final_metrics_df=final_metrics_df,
            confusion_df=confusion_df,
            predictions_df=predictions_df,
            metrics_dir=resolved_dir,
            eval_dir=out_eval,
        )
        for cp in chart_paths:
            print(f"  -> {cp.name} ({cp.stat().st_size:,} bytes)")
        verify_no_test_retuning(resolved_dir, snapshots)
        print("Kiểm chứng bất biến 5 tệp khóa: PASS")
        return {"chart_paths": chart_paths}

    print("\n[1/5] Tính Feature Importance (trọng số chuẩn hóa & Permutation Importance):")
    fi_df, raw_perm_df = compute_feature_importance(data, test_df, pipe)
    fi_path = resolved_dir / "feature_importance.csv"
    fi_df.to_csv(fi_path, index=False)
    print(f"  -> Đã lưu {len(fi_df)} đặc trưng mã hóa vào {fi_path}")
    print("\nTop 10 đặc trưng sau mã hóa theo |coefficient|:")
    print(
        fi_df.head(10)[
            ["importance_rank", "encoded_feature", "feature_group", "coefficient", "odds_ratio", "direction"]
        ].round(4).to_string(index=False)
    )
    print("\nTop 8 đặc trưng gốc theo Permutation Importance (AP trên Validation & Test):")
    print(raw_perm_df.head(8).drop(columns=["description"]).round(5).to_string(index=False))

    print("\n[2/5] Phân tích lỗi đa chiều trên tập Test & dịch chuyển phân phối:")
    ea_df = compute_error_analysis(data, test_df, predictions_df, pipe, locked_threshold)
    ea_path = resolved_dir / "error_analysis.csv"
    ea_df.to_csv(ea_path, index=False)
    print(f"  -> Đã lưu {len(ea_df)} dòng phân tích lỗi vào {ea_path}")

    show_cols = [
        "analysis_type",
        "segment",
        "n_orders",
        "TP",
        "FP",
        "FN",
        "actual_late_rate_pct",
        "predicted_alert_rate_pct",
        "mean_promised_days",
        "mean_max_distance_km",
        "mean_same_state_ratio",
    ]
    print(
        ea_df.loc[
            ea_df["analysis_type"].isin(["outcome_profile", "by_shipping_route", "temporal_drift_split"]),
            show_cols,
        ].round(2).to_string(index=False)
    )

    print(f"\n[3/5] Vẽ và kiểm tra 5 biểu đồ PNG Giai đoạn 3 tại {out_eval}:")
    chart_paths = generate_evaluation_charts(
        data=data,
        test_df=test_df,
        best_config=best_config,
        pipe=pipe,
        tuning_df=tuning_df,
        final_metrics_df=final_metrics_df,
        confusion_df=confusion_df,
        predictions_df=predictions_df,
        fi_df=fi_df,
        raw_perm_df=raw_perm_df,
        ea_df=ea_df,
        metrics_dir=resolved_dir,
        eval_dir=out_eval,
    )
    for cp in chart_paths:
        print(f"  -> {cp.name} ({cp.stat().st_size:,} bytes)")

    print("\n[4/5] Tạo và kiểm định báo cáo Word reports/report_tv3.docx:")
    generate_report_tv3_docx(
        report_path=out_report,
        template_path=cfg.REPORTS / "report_tv2.docx",
        best_config=best_config,
        tuning_df=tuning_df,
        final_metrics_df=final_metrics_df,
        confusion_df=confusion_df,
        fi_df=fi_df,
        raw_perm_df=raw_perm_df,
        ea_df=ea_df,
        author=author,
        mssv=mssv,
    )
    print(f"  -> Đã xuất và kiểm định XML thành công: {out_report} ({out_report.stat().st_size:,} bytes)")

    print("\n[5/5] Kiểm chứng bất biến (không tối ưu lại theo Test):")
    verify_no_test_retuning(resolved_dir, snapshots)
    print("  -> Toàn bộ 5 tệp chốt (best_params.json, tuning_results, final_metrics, confusion_matrix, predictions): PASS")

    return {
        "feature_importance": fi_df,
        "raw_permutation": raw_perm_df,
        "error_analysis": ea_df,
        "chart_paths": chart_paths,
        "report_path": out_report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=None,
        help="Thư mục chứa các tệp metrics và xuất CSV (mặc định reports/metrics).",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=None,
        help="Đường dẫn xuất báo cáo Word (mặc định reports/report_tv3.docx).",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=None,
        help="Thư mục xuất 5 biểu đồ PNG (mặc định reports/evaluation).",
    )
    parser.add_argument(
        "--charts-only",
        action="store_true",
        help="Chỉ vẽ lại 5 biểu đồ PNG từ kết quả đã lưu, không ghi đè CSV/DOCX.",
    )
    parser.add_argument(
        "--author",
        type=str,
        default="Đỗ Thành Trực – Thành viên 3",
        help="Tên tác giả hiển thị trong báo cáo Word.",
    )
    parser.add_argument(
        "--mssv",
        type=str,
        default="2451062043",
        help="Mã số sinh viên hiển thị trong báo cáo Word (nếu có).",
    )
    args = parser.parse_args()
    run_interpretation(
        metrics_dir=args.metrics_dir,
        report_path=args.report_path,
        eval_dir=args.eval_dir,
        charts_only=args.charts_only,
        author=args.author,
        mssv=args.mssv,
    )


if __name__ == "__main__":
    main()
