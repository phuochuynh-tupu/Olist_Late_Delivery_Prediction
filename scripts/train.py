"""Huấn luyện sáu cấu hình trên Train, đánh giá từng kỳ và trên Validation."""

import argparse
import sys
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

if __package__:
    from . import config as cfg
    from .baseline import make_baseline
    from .model_comparison import compare, export_metrics, plot_results
    from .preprocessing import prepare_data
else:
    import config as cfg
    from baseline import make_baseline
    from model_comparison import compare, export_metrics, plot_results
    from preprocessing import prepare_data


def build_models():
    return {
        cfg.BASELINE: make_baseline(),
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
        "KNN": KNeighborsClassifier(n_neighbors=cfg.K_NEIGHBORS, weights="uniform",
                                    n_jobs=cfg.N_JOBS),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=cfg.SEED),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced", random_state=cfg.SEED, n_jobs=cfg.N_JOBS),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=cfg.SEED, early_stopping=False),
    }


def run(reports=cfg.REPORTS):
    print("Python", sys.version.split()[0], "pandas", pd.__version__,
          "scikit-learn", sklearn.__version__)
    data = prepare_data()
    print(data.balance.to_string(index=False, na_rep=""))
    print(data.boundaries.to_string(index=False))
    scores, cv, probabilities = compare(build_models(), data)
    print(cv.pivot(index="model", columns="fold", values="AP").round(4).to_string())
    print(scores.round(4).to_string(index=False))
    out = Path(reports) / "modeling"
    out.mkdir(parents=True, exist_ok=True)
    data.boundaries.to_csv(out / "folds.csv", index=False)
    cv.to_csv(out / "temporal_cv.csv", index=False)
    scores.to_csv(out / "validation_comparison.csv", index=False)
    export_metrics(data, reports)
    plot_results(scores, data.validation[cfg.TARGET], probabilities, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, default=cfg.REPORTS,
                        help="Thư mục đích chứa modeling/ và metrics/.")
    run(parser.parse_args().reports_dir)


if __name__ == "__main__":
    main()
