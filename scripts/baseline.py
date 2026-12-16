"""Đánh giá chiến lược dự đoán lớp phổ biến nhất, kể cả khi không có cảnh báo."""

from sklearn.dummy import DummyClassifier

if __package__:
    from . import config as cfg
    from .model_comparison import compare
    from .preprocessing import prepare_data
else:
    import config as cfg
    from model_comparison import compare
    from preprocessing import prepare_data


def make_baseline():
    return DummyClassifier(strategy="most_frequent")


def run_baseline(data, reports=cfg.REPORTS):
    scores, _, _ = compare({cfg.BASELINE: make_baseline()}, data)
    out = reports / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "baseline_metrics.csv", index=False)
    return scores


if __name__ == "__main__":
    print(run_baseline(prepare_data()).to_string(index=False))
