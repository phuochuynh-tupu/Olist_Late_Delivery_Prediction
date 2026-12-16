"""Đo hiệu năng, kiểm tra chéo và xuất 6 CSV cho thành viên 3.

Chạy file này để lập bảng từ kết quả hiện có trong reports/modeling.
Chạy train.py nếu muốn huấn luyện lại từ đầu.
"""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

if __package__:
    from . import config as cfg
    from .preprocessing import export_checks, make_pipeline, prepare_data
else:
    import config as cfg
    from preprocessing import export_checks, make_pipeline, prepare_data


def evaluate(model, fit, evaluation):
    """Mỗi lượt tạo Pipeline mới. Giữ quyết định predict() của cấu hình gốc."""
    pipe = make_pipeline(model)
    pipe.fit(fit[cfg.FEATURES], fit[cfg.TARGET])
    x = evaluation[cfg.FEATURES]
    y = evaluation[cfg.TARGET]
    pred = pipe.predict(x)
    prob = pipe.predict_proba(x)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    metrics = dict(
        AP=average_precision_score(y, prob), ROC_AUC=roc_auc_score(y, prob),
        Accuracy=accuracy_score(y, pred),
        Precision=precision_score(y, pred, zero_division=0),
        Recall=recall_score(y, pred, zero_division=0),
        F1=f1_score(y, pred, zero_division=0), TN=tn, FP=fp, FN=fn, TP=tp,
    )
    return metrics, prob


def compare(models, data):
    rows, validation, probabilities = [], [], {}
    for k, (i, j) in enumerate(data.folds, 1):
        fit, check = data.train.loc[i], data.train.loc[j]
        for name, model in models.items():
            scores, _ = evaluate(model, fit, check)
            rows.append(dict(fold=k, model=name, **scores))
    cv = pd.DataFrame(rows)
    for name, model in models.items():
        scores, probabilities[name] = evaluate(model, data.train, data.validation)
        validation.append(dict(model=name, **scores))
    summary = cv.groupby("model").AP.agg(AP_cv_mean="mean", AP_cv_std="std")
    scores = pd.DataFrame(validation).join(summary, on="model")
    return scores.sort_values("AP", ascending=False), cv, probabilities


def validate_scores(rows, labels):
    """Đối chiếu số đơn và các chỉ số suy ra từ ma trận nhầm lẫn."""
    if len(rows) != len(cfg.MODEL_NAMES) or set(rows.model) != set(cfg.MODEL_NAMES):
        raise ValueError("Thiếu hoặc trùng cấu hình mô hình.")
    positives = int(labels.sum())
    negatives = len(labels) - positives
    for r in rows.itertuples():
        counts = (r.TN, r.FP, r.FN, r.TP)
        if (any(x < 0 or x != int(x) for x in counts) or
                r.TP + r.FN != positives or r.TN + r.FP != negatives):
            raise ValueError(f"Số đơn không khớp cho {r.model}.")
        expected = [(r.TP + r.TN) / len(labels), r.TP / max(1, r.TP + r.FP),
                    r.TP / positives, 2 * r.TP / (2 * r.TP + r.FP + r.FN)]
        if not np.allclose([r.Accuracy, r.Precision, r.Recall, r.F1], expected,
                           atol=1e-10, rtol=1e-9):
            raise ValueError(f"Chỉ số và ma trận nhầm lẫn khác nhau cho {r.model}.")
        if not (0 <= r.AP <= 1 and 0 <= r.ROC_AUC <= 1):
            raise ValueError(f"AP hoặc ROC-AUC ngoài khoảng [0, 1] cho {r.model}.")
        if r.model == cfg.BASELINE and (r.TP + r.FP != 0 or
                not np.allclose([r.AP, r.ROC_AUC], [labels.mean(), 0.5])):
            raise ValueError("Kết quả Dummy không khớp với lớp phổ biến trong Train.")


def export_metrics(data, reports=cfg.REPORTS):
    """Đọc kết quả đã lưu hoặc vừa huấn luyện. Không làm tròn lại các số."""
    source = Path(reports) / "modeling"
    out = Path(reports) / "metrics"
    folds = pd.read_csv(source / "folds.csv", parse_dates=["start", "end"])
    cv = pd.read_csv(source / "temporal_cv.csv")
    scores = pd.read_csv(source / "validation_comparison.csv")
    pd.testing.assert_frame_equal(folds, data.boundaries, check_dtype=False)
    if set(cv.fold) != set(folds.fold):
        raise ValueError("Danh sách kỳ kiểm định không khớp.")
    for k, (_, j) in enumerate(data.folds, 1):
        validate_scores(cv.loc[cv.fold == k], data.train.loc[j, cfg.TARGET])
    validate_scores(scores, data.validation[cfg.TARGET])
    summary = cv.groupby("model").AP.agg(["mean", "std"])
    reported = scores.set_index("model").loc[summary.index, ["AP_cv_mean", "AP_cv_std"]]
    if not np.allclose(summary, reported, atol=1e-10, rtol=1e-9):
        raise ValueError("Thống kê AP không khớp với các kỳ kiểm định.")

    export_checks(data, out)
    for name in ("folds.csv", "temporal_cv.csv"):
        copyfile(source / name, out / name)
    copyfile(source / "validation_comparison.csv", out / "model_comparison.csv")
    # Tách nguyên văn hàng Dummy, giữ đủ chữ số của kết quả đã công bố.
    text = pd.read_csv(source / "validation_comparison.csv", dtype=str)
    text.loc[text.model == cfg.BASELINE].to_csv(out / "baseline_metrics.csv", index=False)
    best = scores.loc[scores.model != cfg.BASELINE].sort_values("AP", ascending=False).iloc[0]
    baseline = scores.loc[scores.model == cfg.BASELINE, "AP"].iloc[0]
    print(f"Đã kiểm tra và xuất 6 CSV tại {out}")
    print(f"Ứng viên theo AP: {best.model} ({best.AP:.4f}). Dummy: {baseline:.4f}.")
    if best.AP <= baseline:
        print("Cảnh báo: AP của ứng viên chưa vượt mô hình cơ sở.")


def plot_results(scores, y, probabilities, out):
    """Giữ tên 7 hình để các notebook và liên kết báo cáo vẫn sử dụng được."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    )

    for row in scores.itertuples():
        prob = probabilities[row.model]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), layout="constrained")
        cm = np.array([[row.TN, row.FP], [row.FN, row.TP]], dtype=int)
        ConfusionMatrixDisplay(cm, display_labels=["Đúng hạn", "Trễ"]).plot(
            ax=axes[0], cmap="Blues", colorbar=False)
        axes[0].set(xlabel="Dự đoán", ylabel="Thực tế", title="Ma trận nhầm lẫn")
        RocCurveDisplay.from_predictions(y, prob, ax=axes[1], name="ROC")
        axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
        axes[1].set(xlabel="Tỷ lệ dương giả", ylabel="Tỷ lệ dương thật", title="ROC")
        PrecisionRecallDisplay.from_predictions(y, prob, ax=axes[2], name="PR")
        axes[2].axhline(y.mean(), linestyle="--", color="grey")
        axes[2].set(title="Precision–Recall")
        fig.suptitle(row.model + " • Validation", weight="bold")
        fig.savefig(out / (row.model.replace(" ", "_") + ".png"), dpi=140)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    bars = ax.barh(scores.model.iloc[::-1], scores.AP.iloc[::-1],
                   color=["#537998"] * (len(scores) - 1) + ["#00867b"])
    ax.bar_label(bars, fmt="%.4f", padding=4)
    ax.set(xlim=(0, max(0.145, scores.AP.max() * 1.2)),
           title="Average Precision trên Validation")
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, default=cfg.REPORTS)
    export_metrics(prepare_data(), parser.parse_args().reports_dir)
