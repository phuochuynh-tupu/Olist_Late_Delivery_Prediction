from pathlib import Path
import pandas as pd
import sklearn
import sys

root = Path(__file__).resolve().parents[1]

data = root / "data" / "processed"
assert (data / "train.csv").exists(), "Mở đúng thư mục dự án trong VS Code."
print(sys.version.split()[0], pd.__version__, sklearn.__version__)
train = pd.read_csv(data / "train.csv")
val = pd.read_csv(data / "validation.csv")
target = "late_delivery"
exclude = ["order_id", "customer_id", target, "split"]
for frame, name in [(train, "train"), (val, "validation")]:
    assert frame.shape[1] == 24 and frame["split"].eq(name).all()
    assert frame.order_id.is_unique and frame.order_id.notna().all()
    assert set(frame[target]) == {0, 1}
    print(name, frame.shape)
assert train.columns.equals(val.columns)
assert not train.order_id.isin(val.order_id).any()
X, y = train.drop(columns=exclude), train[target]
Xv, yv = val.drop(columns=exclude), val[target]
cat = ["customer_state"]
num = X.columns.drop(cat).tolist()
assert len(num) == 19 and all(pd.api.types.is_numeric_dtype(X[c]) for c in num)
print("Số mẫu từng lớp trên Train")
print(y.value_counts())
missing = X.isna().sum()
print(missing[missing > 0])
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.base import clone

def make_pipeline(model):
    numeric = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    categorical = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    prep = ColumnTransformer([("num", numeric, num), ("cat", categorical, cat)])
    return Pipeline([("prep", prep), ("model", clone(model))])
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

models = {
    "Dummy": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=5, weights="uniform", n_jobs=2),
    "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=2),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        class_weight="balanced", random_state=42, early_stopping=False)
}
from sklearn.model_selection import TimeSeriesSplit
a, d = "order_approved_at", "order_delivered_customer_date"
dates = pd.read_csv(root / "data/raw/olist_orders_dataset.csv",
                    usecols=["order_id", a, d], parse_dates=[a, d])
meta = train[["order_id"]].merge(dates, on="order_id", how="left", validate="one_to_one")
assert meta.order_id.equals(train.order_id) and not meta[[a, d]].isna().any().any()
times = meta[a].sort_values().unique()
folds = []
boundaries = []
for _, block in TimeSeriesSplit(n_splits=3).split(times):
    start, end = times[block[0]], times[block[-1]]
    fit_idx = meta.index[(meta[a] < start) & (meta[d] < start)]
    check_idx = meta.index[meta[a].between(start, end)]
    assert meta.loc[fit_idx, d].max() < meta.loc[check_idx, a].min()
    boundaries.append(dict(fold=len(folds)+1, start=start,end=end, n_train=len(fit_idx), n_eval=len(check_idx), removed=int((meta[a]<start).sum()-len(fit_idx))))
    folds.append((fit_idx, check_idx))
    print(start, end, len(fit_idx), len(check_idx))
from sklearn.metrics import (accuracy_score, average_precision_score, precision_score,
                             recall_score, f1_score, roc_auc_score, confusion_matrix)
def evaluate(name, x_fit, y_fit, x_eval, y_eval):
    pipe = make_pipeline(models[name])
    pipe.fit(x_fit, y_fit)
    pred = pipe.predict(x_eval)
    prob = pipe.predict_proba(x_eval)[:, 1]
    if x_eval is Xv:
        predictions[name] = prob
    tn, fp, fn, tp = confusion_matrix(y_eval, pred, labels=[0, 1]).ravel()
    return dict(model=name, AP=average_precision_score(y_eval, prob),
                ROC_AUC=roc_auc_score(y_eval, prob), Accuracy=accuracy_score(y_eval, pred),
                Precision=precision_score(y_eval, pred, zero_division=0),
                Recall=recall_score(y_eval, pred), F1=f1_score(y_eval, pred),
                TN=tn, FP=fp, FN=fn, TP=tp)

predictions = {}
rows = []
for k, (i, j) in enumerate(folds, 1):
    for name in models:
        rows.append(dict(fold=k, **evaluate(name, X.loc[i], y.loc[i], X.loc[j], y.loc[j])))
cv = pd.DataFrame(rows)
print(cv.pivot(index="model", columns="fold", values="AP").round(4).to_string())
scores = pd.DataFrame([evaluate(name, X, y, Xv, yv) for name in models])
summary = cv.groupby("model").AP.agg(AP_cv_mean="mean", AP_cv_std="std")
scores = scores.join(summary, on="model").sort_values("AP", ascending=False)
print(scores.round(4).to_string(index=False))
candidate = scores.loc[scores.model != "Dummy"].iloc[0]
print("Ứng viên:", candidate.model)
if candidate.AP <= scores.loc[scores.model == "Dummy", "AP"].iloc[0]:
    print("Cảnh báo: ứng viên chưa vượt baseline theo AP.")
out = root / "reports" / "modeling"
out.mkdir(parents=True, exist_ok=True)
cv.to_csv(out / "temporal_cv.csv", index=False)
scores.to_csv(out / "validation_comparison.csv", index=False)

pd.DataFrame(boundaries).to_csv(out / "folds.csv", index=False)
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def plot_model(name, row, prob):
    fig, ax = plt.subplots(1,3,figsize=(13,3.7),layout="constrained")
    cm = [[row.TN, row.FP],[row.FN,row.TP]]
    import numpy as np
    ConfusionMatrixDisplay(np.array(cm,dtype=int),display_labels=["Đúng hạn","Trễ"]).plot(ax=ax[0],cmap="Blues",colorbar=False)
    ax[0].set(xlabel="Dự đoán", ylabel="Thực tế",title="Ma trận nhầm lẫn")
    RocCurveDisplay.from_predictions(yv,prob,ax=ax[1],name="ROC")
    ax[1].plot([0,1],[0,1],"k--",alpha=.5)
    ax[1].set(xlabel="Tỷ lệ dương giả",ylabel="Tỷ lệ dương thật",title="ROC")
    PrecisionRecallDisplay.from_predictions(yv,prob,ax=ax[2],name="PR")
    ax[2].axhline(yv.mean(),linestyle="--",color="grey")
    ax[2].set(title="Precision–Recall")
    fig.suptitle(name+" • Validation",weight="bold")
    fig.savefig(out / (name.replace(" ","_")+".png"),dpi=140)
    plt.close(fig)

for row in scores.itertuples():
    plot_model(row.model,row,predictions[row.model])
fig, ax = plt.subplots(figsize=(9,4),layout="constrained")
bars=ax.barh(scores.model[::-1],scores.AP[::-1], color=["#537998"]*5+["#00867b"])
ax.bar_label(bars,fmt="%.4f",padding=4)
ax.set(xlim=(0,.145), title="Average Precision trên Validation")
fig.savefig(out / "comparison.png",dpi=150)
plt.close(fig)
