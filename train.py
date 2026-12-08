import argparse, hashlib, json, tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.preprocessing import FEATURES, LATE, RAW, CreditPreprocessor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "cs-training.csv"
ARTIFACTS = ROOT / "artifacts"
SEED = 42
TARGET = "SeriousDlqin2yrs"
MAX_REVIEW_SHARE = 0.10


def load_data():
    df = pd.read_csv(DATA, index_col=0)
    missing = set(RAW + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Нет столбцов: {missing}")
    df = df[RAW + [TARGET]]
    rows_raw = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("Цель должна быть 0/1")
    return df, rows_raw, hashlib.sha256(DATA.read_bytes()).hexdigest()


def metrics(y, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y, proba)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "review_share": float(pred.mean()),
    }


def select_threshold(proba):
    ok = [t for t in np.arange(0.5, 0.99, 0.01) if (proba >= t).mean() <= MAX_REVIEW_SHARE]
    return round(float(min(ok)), 2)


def rule_baseline(X, y):
    clean = X[LATE].where(~X[LATE].isin([96, 98]))
    flag = (clean.fillna(0) >= 1).any(axis=1).astype(int)
    return {
        "precision": float(precision_score(y, flag, zero_division=0)),
        "recall": float(recall_score(y, flag)),
        "review_share": float(flag.mean()),
    }


def train(model_version, C):
    df, rows_raw, data_sha = load_data()
    X, y = df[RAW], df[TARGET].astype(int)
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

    pipeline = Pipeline([
        ("prep", CreditPreprocessor()),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=C, class_weight="balanced", random_state=SEED)),
    ])
    pipeline.fit(X_train, y_train)

    val_p = pipeline.predict_proba(X_val)[:, 1]
    test_p = pipeline.predict_proba(X_test)[:, 1]
    threshold = select_threshold(val_p)

    meta = {
        "model_version": model_version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "task": "Вероятность серьёзной просрочки 90+ дней за 2 года",
        "model": f"LogisticRegression(C={C}, class_weight=balanced)",
        "input_features": RAW,
        "model_features": FEATURES,
        "class_names": ["надёжный", "риск просрочки"],
        "threshold": threshold,
        "threshold_rule": f"минимальный порог, при котором на проверку идёт не более {MAX_REVIEW_SHARE:.0%} заявок (val)",
        "data": {
            "name": "Give Me Some Credit (cs-training.csv)", "sha256": data_sha,
            "rows_raw": rows_raw, "rows_after_dedup": int(len(df)),
            "duplicates_removed": rows_raw - int(len(df)),
            "positive_rate": float(y.mean()),
            "train_size": len(X_train), "validation_size": len(X_val),
            "test_size": len(X_test), "seed": SEED, "split": "stratified 70/15/15",
        },
        "metrics": {
            "validation": metrics(y_val, val_p, threshold),
            "test": metrics(y_test, test_p, threshold),
            "baseline_rule_validation": rule_baseline(X_val, y_val),
        },
        "library_versions": {"scikit-learn": sklearn_version, "numpy": np.__version__,
                             "pandas": pd.__version__, "joblib": joblib.__version__},
    }

    etalon = []
    for i in range(5):
        p = float(test_p[i])
        etalon.append({
            "input": {k: (None if pd.isna(v) else float(v)) for k, v in X_test.iloc[i].items()},
            "true_class": int(y_test.iloc[i]),
            "expected_class": int(p >= threshold),
            "probability": p,
            "requires_review": bool(p >= threshold),
        })

    ARTIFACTS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as staging:
        staging = Path(staging)
        joblib.dump(pipeline, staging / "pipeline.pkl")
        meta["model_sha256"] = hashlib.sha256((staging / "pipeline.pkl").read_bytes()).hexdigest()
        (staging / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        (staging / "etalon.json").write_text(json.dumps(etalon, ensure_ascii=False, indent=2), encoding="utf-8")
        for name in ("pipeline.pkl", "meta.json", "etalon.json"):
            (staging / name).replace(ARTIFACTS / name)

    print(json.dumps({"threshold": threshold, "data": meta["data"], **meta["metrics"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-version", default="1.0.0")
    p.add_argument("--C", type=float, default=1.0)
    args = p.parse_args()
    train(args.model_version, args.C)