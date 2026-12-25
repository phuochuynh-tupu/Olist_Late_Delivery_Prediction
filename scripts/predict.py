"""Chức năng dự đoán giao hàng trễ trên dữ liệu mới theo ngưỡng đã chốt.

Nhiệm vụ 09 (Thành viên 3 – Tuần 3):
- Nạp Pipeline đã khóa (`models/best_model.joblib`) và ngưỡng dự đoán cố định
  (`reports/metrics/best_params.json`), có kiểm tra toàn vẹn mã băm SHA-256.
- Chuẩn hóa và kiểm tra hợp đồng 20 đặc trưng đầu vào (chống rò rỉ cột dư thừa,
  không phụ thuộc thứ tự cột, xử lý an toàn NaN/None/chuỗi rỗng/bang chưa gặp).
- Hỗ trợ dự đoán một đơn hàng (`predict_one`), theo lô DataFrame
  (`predict_dataframe`), qua tệp CSV (`predict_csv`), hoặc dòng lệnh CLI
  (`--demo`, `--input`, `--json`).
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

if __package__:
    from . import config as cfg
else:
    import config as cfg


DEFAULT_MODEL_PATH = cfg.ROOT / "models" / "best_model.joblib"
DEFAULT_PARAMS_PATH = cfg.ROOT / "reports" / "metrics" / "best_params.json"
ID_COLUMNS = ("order_id", "customer_id")
PREDICTION_OUTPUT_COLUMNS = [
    "predicted_probability",
    "predicted_label",
    "prediction_text",
    "threshold",
    "risk_level",
    "risk_rank",
]
LABEL_TEXT = {
    0: "Đúng hạn / sớm",
    1: "Cảnh báo giao trễ",
}


@dataclass(frozen=True)
class LoadedPredictor:
    """Thông tin Pipeline và ngưỡng dự đoán đã được xác thực."""

    pipeline: Pipeline
    threshold: float
    model_name: str
    model_path: Path
    params_path: Path
    features: tuple[str, ...]
    metadata: dict


def _validate_threshold(value: float) -> float:
    """Đảm bảo ngưỡng quyết định là số thực hữu hạn nằm trong khoảng (0, 1)."""
    thr = float(value)
    if not (math.isfinite(thr) and 0.0 < thr < 1.0):
        raise ValueError(f"Ngưỡng dự đoán không hợp lệ (cần thuộc (0, 1)): {value}")
    return thr


def load_predictor(
    model_path: Path | None = None,
    params_path: Path | None = None,
    verify_sha256: bool = True,
) -> LoadedPredictor:
    """Nạp Pipeline đã lưu và ngưỡng chốt từ best_params.json kèm kiểm tra toàn vẹn."""
    resolved_params_path = Path(params_path) if params_path is not None else DEFAULT_PARAMS_PATH
    if not resolved_params_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy tệp thông tin mô hình & ngưỡng: {resolved_params_path}"
        )

    metadata = json.loads(resolved_params_path.read_text(encoding="utf-8"))
    locked_threshold = _validate_threshold(
        metadata["threshold_optimization"]["locked_threshold"]
    )

    artifact_meta = metadata.get("saved_model_artifact", {})
    if model_path is not None:
        resolved_model_path = Path(model_path)
    elif artifact_meta.get("model_path"):
        candidate = Path(artifact_meta["model_path"])
        resolved_model_path = candidate if candidate.is_absolute() else cfg.ROOT / candidate
    else:
        resolved_model_path = DEFAULT_MODEL_PATH

    if not resolved_model_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp Pipeline đã lưu: {resolved_model_path}")

    expected_sha256 = artifact_meta.get("sha256")
    if verify_sha256 and expected_sha256:
        actual_sha256 = hashlib.sha256(resolved_model_path.read_bytes()).hexdigest()
        if actual_sha256 != str(expected_sha256):
            raise ValueError(
                f"Lỗi toàn vẹn SHA-256 cho {resolved_model_path}: "
                f"thực tế={actual_sha256}, kỳ vọng={expected_sha256}"
            )

    expected_features = artifact_meta.get("input_features")
    if expected_features is not None and list(expected_features) != list(cfg.FEATURES):
        raise ValueError(
            f"Danh sách đặc trưng trong JSON không khớp cấu hình: "
            f"JSON={expected_features}, config={list(cfg.FEATURES)}"
        )

    pipeline = joblib.load(resolved_model_path)
    if not isinstance(pipeline, Pipeline):
        raise TypeError(
            f"Tệp {resolved_model_path} không chứa sklearn.pipeline.Pipeline: {type(pipeline)}"
        )
    if list(pipeline.named_steps.keys()) != ["prep", "model"]:
        raise ValueError(
            f"Cấu trúc bước Pipeline không khớp ['prep', 'model']: "
            f"{list(pipeline.named_steps.keys())}"
        )

    model_name = str(
        metadata.get("selected_model", type(pipeline.named_steps["model"]).__name__)
    )
    return LoadedPredictor(
        pipeline=pipeline,
        threshold=locked_threshold,
        model_name=model_name,
        model_path=resolved_model_path,
        params_path=resolved_params_path,
        features=tuple(cfg.FEATURES),
        metadata=metadata,
    )


def validate_and_prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Kiểm tra hợp đồng và chuẩn hóa đúng 20 cột đặc trưng đầu vào cho Pipeline."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Dữ liệu đầu vào phải là pandas.DataFrame, nhận được {type(df)}")
    if len(df) == 0:
        raise ValueError("Dữ liệu đầu vào rỗng (0 dòng), không thể dự đoán.")

    missing_cols = [col for col in cfg.FEATURES if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Thiếu {len(missing_cols)} cột đặc trưng bắt buộc: {missing_cols}"
        )

    # Chỉ giữ đúng 20 đặc trưng theo đúng thứ tự cấu hình để chặn mọi cột dư/rò rỉ.
    features_df = df.loc[:, list(cfg.FEATURES)].copy()

    for col in cfg.NUMERIC:
        try:
            numeric_col = pd.to_numeric(features_df[col], errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Cột số '{col}' chứa giá trị không thể chuyển sang kiểu số: {exc}"
            ) from exc
        if np.isinf(numeric_col.to_numpy()).any():
            raise ValueError(f"Cột số '{col}' chứa giá trị vô hạn (inf/-inf).")
        features_df[col] = numeric_col

    # Chuẩn hóa None/NaN/chuỗi rỗng về np.nan với dtype=object để tương thích đồng nhất
    # giữa pandas 3.x và SimpleImputer(missing_values=np.nan) trong scikit-learn 1.9.1.
    for col in cfg.CATEGORICAL:
        normalized = []
        for value in features_df[col]:
            if pd.isna(value):
                normalized.append(np.nan)
            else:
                text = str(value).strip().upper()
                normalized.append(np.nan if text == "" else text)
        features_df[col] = pd.Series(normalized, index=features_df.index, dtype=object)

    return features_df


def predict_dataframe(
    df: pd.DataFrame,
    predictor: LoadedPredictor | None = None,
    *,
    model_path: Path | None = None,
    params_path: Path | None = None,
    threshold: float | None = None,
    verify_sha256: bool = True,
    include_input_features: bool = False,
) -> pd.DataFrame:
    """Dự đoán xác suất và nhãn giao hàng trễ cho một bảng DataFrame đơn hàng mới."""
    active_predictor = (
        predictor
        if predictor is not None
        else load_predictor(
            model_path=model_path,
            params_path=params_path,
            verify_sha256=verify_sha256,
        )
    )
    active_threshold = (
        active_predictor.threshold if threshold is None else _validate_threshold(threshold)
    )

    features_df = validate_and_prepare_features(df)
    probs = np.asarray(active_predictor.pipeline.predict_proba(features_df)[:, 1], dtype=float)
    if not np.isfinite(probs).all() or (probs < 0.0).any() or (probs > 1.0).any():
        raise AssertionError("Pipeline trả về xác suất không hợp lệ ngoài đoạn [0, 1].")

    labels = (probs >= active_threshold).astype(int)
    prediction_text = [LABEL_TEXT[int(lbl)] for lbl in labels]
    risk_level = np.where(
        labels == 0,
        "Thấp",
        np.where(probs >= 2.0 * active_threshold, "Cao", "Trung bình"),
    )
    risk_rank = pd.Series(-probs).rank(method="first").astype(int).to_numpy()

    out_cols: dict[str, object] = {}
    for id_col in ID_COLUMNS:
        if id_col in df.columns:
            out_cols[id_col] = df[id_col].to_numpy()

    out_cols["predicted_probability"] = probs
    out_cols["predicted_label"] = labels
    out_cols["prediction_text"] = prediction_text
    out_cols["threshold"] = np.full(len(df), active_threshold, dtype=float)
    out_cols["risk_level"] = risk_level
    out_cols["risk_rank"] = risk_rank

    result = pd.DataFrame(out_cols, index=df.index)
    if include_input_features:
        result = pd.concat([result, features_df], axis=1)
    return result


def predict_one(
    record: dict,
    predictor: LoadedPredictor | None = None,
    **kwargs,
) -> dict:
    """Dự đoán cho một đơn hàng đơn lẻ biểu diễn dưới dạng dict."""
    if not isinstance(record, dict):
        raise TypeError(f"Đơn hàng đầu vào phải là dict, nhận được {type(record)}")

    active_predictor = (
        predictor
        if predictor is not None
        else load_predictor(
            model_path=kwargs.get("model_path"),
            params_path=kwargs.get("params_path"),
            verify_sha256=kwargs.get("verify_sha256", True),
        )
    )
    result_df = predict_dataframe(
        pd.DataFrame([record]),
        predictor=active_predictor,
        threshold=kwargs.get("threshold"),
        include_input_features=kwargs.get("include_input_features", False),
    )
    row = result_df.iloc[0]

    output: dict[str, object] = {}
    for col in result_df.columns:
        val = row[col]
        if isinstance(val, (np.floating, float)):
            output[col] = float(val)
        elif isinstance(val, (np.integer, int)) and not isinstance(val, bool):
            output[col] = int(val)
        elif isinstance(val, np.bool_):
            output[col] = bool(val)
        elif pd.isna(val):
            output[col] = None
        else:
            output[col] = str(val)
    output["model_name"] = active_predictor.model_name
    return output


def predict_csv(
    input_path: Path,
    output_path: Path | None = None,
    predictor: LoadedPredictor | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Đọc CSV đơn hàng mới, thực hiện dự đoán và tùy chọn lưu kết quả ra CSV."""
    src_path = Path(input_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp CSV đầu vào: {src_path}")

    df = pd.read_csv(src_path)
    result = predict_dataframe(df, predictor=predictor, **kwargs)

    if output_path is not None:
        dst_path = Path(output_path)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(dst_path, index=False, encoding="utf-8")
    return result


def sample_new_orders() -> pd.DataFrame:
    """Tạo 3 đơn hàng mới giả lập để minh họa chạy dự đoán (không đọc test.csv)."""
    return pd.DataFrame(
        [
            {
                "order_id": "NEW_ORDER_LOW_RISK",
                "customer_id": "CUST_DEMO_01",
                "approval_hours": 0.5,
                "promised_days": 28,
                "approval_dayofweek": 1,
                "approval_hour": 10,
                "is_weekend": 0,
                "total_items": 1,
                "unique_products": 1,
                "total_price": 49.9,
                "total_freight": 12.0,
                "total_weight_g": 400.0,
                "total_volume_cm3": 2500.0,
                "total_sellers": 1,
                "max_distance_km": 25.0,
                "mean_distance_km": 25.0,
                "same_state_ratio": 1.0,
                "total_payment": 61.9,
                "payment_count": 1.0,
                "payment_type_count": 1.0,
                "max_installments": 1.0,
                "customer_state": "SP",
            },
            {
                "order_id": "NEW_ORDER_HIGH_RISK",
                "customer_id": "CUST_DEMO_02",
                "approval_hours": 18.0,
                "promised_days": 8,
                "approval_dayofweek": 4,
                "approval_hour": 22,
                "is_weekend": 0,
                "total_items": 2,
                "unique_products": 2,
                "total_price": 220.0,
                "total_freight": 65.0,
                "total_weight_g": 6500.0,
                "total_volume_cm3": 45000.0,
                "total_sellers": 2,
                "max_distance_km": 1200.0,
                "mean_distance_km": 1200.0,
                "same_state_ratio": 0.0,
                "total_payment": 285.0,
                "payment_count": 1.0,
                "payment_type_count": 1.0,
                "max_installments": 6.0,
                "customer_state": "RJ",
            },
            {
                "order_id": "NEW_ORDER_EDGE_CASE",
                "customer_id": "CUST_DEMO_03",
                "approval_hours": 1.2,
                "promised_days": 15,
                "approval_dayofweek": 6,
                "approval_hour": 14,
                "is_weekend": 1,
                "total_items": 1,
                "unique_products": 1,
                "total_price": 99.0,
                "total_freight": 18.5,
                "total_weight_g": np.nan,
                "total_volume_cm3": 8000.0,
                "total_sellers": 1,
                "max_distance_km": np.nan,
                "mean_distance_km": 320.0,
                "same_state_ratio": 0.0,
                "total_payment": 117.5,
                "payment_count": 1.0,
                "payment_type_count": 1.0,
                "max_installments": 2.0,
                "customer_state": "UNKNOWN",
            },
        ]
    )


def _load_json_payload(raw_arg: str) -> pd.DataFrame:
    """Đọc chuỗi JSON hoặc đường dẫn tệp .json thành DataFrame (1 hoặc nhiều đơn)."""
    candidate_path = Path(raw_arg)
    text = (
        candidate_path.read_text(encoding="utf-8")
        if candidate_path.is_file()
        else raw_arg
    )
    payload = json.loads(text)
    if isinstance(payload, dict):
        return pd.DataFrame([payload])
    if isinstance(payload, list):
        if not all(isinstance(item, dict) for item in payload):
            raise ValueError("Mảng JSON phải chứa các đối tượng đơn hàng dạng dict.")
        return pd.DataFrame(payload)
    raise ValueError("Dữ liệu JSON phải là một đối tượng dict hoặc mảng list các dict.")


def _write_output(result: pd.DataFrame, output_path: Path) -> None:
    """Lưu kết quả dự đoán ra CSV hoặc JSON theo phần mở rộng của tệp đích."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".json":
        output_path.write_text(
            json.dumps(result.to_dict(orient="records"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        result.to_csv(output_path, index=False, encoding="utf-8")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Đường dẫn tệp CSV chứa các đơn hàng mới cần dự đoán.",
    )
    source.add_argument(
        "--json",
        type=str,
        default=None,
        help="Chuỗi JSON hoặc đường dẫn tệp .json (1 đơn hoặc mảng nhiều đơn).",
    )
    source.add_argument(
        "--demo",
        action="store_true",
        help="Chạy dự đoán minh họa trên 3 đơn hàng giả lập (mặc định nếu không truyền --input/--json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Tệp xuất kết quả (.csv hoặc .json).",
    )
    parser.add_argument(
        "--include-features",
        action="store_true",
        help="Đính kèm 20 cột đặc trưng đầu vào vào bảng kết quả.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Đường dẫn tệp Pipeline .joblib (mặc định models/best_model.joblib).",
    )
    parser.add_argument(
        "--params-path",
        type=Path,
        default=None,
        help="Đường dẫn tệp cấu hình & ngưỡng JSON (mặc định reports/metrics/best_params.json).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Ngưỡng tùy chỉnh ghi đè ngưỡng chốt trong JSON (chỉ dùng khi kiểm thử).",
    )
    parser.add_argument(
        "--no-verify-sha256",
        action="store_true",
        help="Bỏ qua kiểm tra mã băm SHA-256 khi nạp tệp .joblib.",
    )
    args = parser.parse_args()

    predictor = load_predictor(
        model_path=args.model_path,
        params_path=args.params_path,
        verify_sha256=not args.no_verify_sha256,
    )
    active_threshold = (
        predictor.threshold if args.threshold is None else _validate_threshold(args.threshold)
    )

    if args.input is not None:
        result = predict_csv(
            args.input,
            output_path=args.output,
            predictor=predictor,
            threshold=args.threshold,
            include_input_features=args.include_features,
        )
        n_alerts = int(result["predicted_label"].sum())
        print(
            f"Đã dự đoán {len(result):,} đơn từ {args.input} "
            f"| Mô hình: {predictor.model_name} | Ngưỡng: {active_threshold:.6f} "
            f"| Cảnh báo trễ: {n_alerts:,} ({100.0 * n_alerts / len(result):.2f}%)"
        )
        if args.output is not None:
            print(f"Đã xuất kết quả ra: {args.output}")
        else:
            print(result.head(10).round(6).to_string(index=False))
    elif args.json is not None:
        payload_df = _load_json_payload(args.json)
        result = predict_dataframe(
            payload_df,
            predictor=predictor,
            threshold=args.threshold,
            include_input_features=args.include_features,
        )
        if args.output is not None:
            _write_output(result, args.output)
            print(f"Đã xuất kết quả JSON/CSV ra: {args.output}")
        else:
            print(
                json.dumps(
                    result.to_dict(orient="records"),
                    ensure_ascii=False,
                    indent=2,
                )
            )
    else:
        demo_df = sample_new_orders()
        result = predict_dataframe(
            demo_df,
            predictor=predictor,
            threshold=args.threshold,
            include_input_features=args.include_features,
        )
        print("=== NHIỆM VỤ 09 (TV3): MINH HỌA DỰ ĐOÁN DỮ LIỆU MỚI ===")
        print(f"Mô hình        : {predictor.model_name} ({predictor.model_path.name})")
        print(f"Ngưỡng đã chốt : {active_threshold:.6f} (tối ưu max_f1 trên Validation)")
        print(
            "Quy tắc        : predicted_label = 1 nếu predicted_probability >= threshold"
        )
        print()
        display_cols = [
            col
            for col in ("order_id", *PREDICTION_OUTPUT_COLUMNS)
            if col in result.columns
        ]
        print(result[display_cols].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
