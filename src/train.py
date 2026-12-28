"""Train, select and evaluate the churn model.  Run: python -m src.train"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.business import Assumptions, compare_strategies
from src.data import load_data

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"
REPORTS = ROOT / "reports"
SEED = 42


def build_pipeline(estimator) -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), selector(dtype_include="number")),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         selector(dtype_exclude="number")),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


def split():
    X, y = load_data()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def train() -> dict:
    X_train, X_test, y_train, y_test = split()
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=SEED),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=200, max_leaf_nodes=15, random_state=SEED),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    # Model selection uses the training split only.
    scores = {
        name: float(cross_val_score(build_pipeline(m), X_train, y_train,
                                    cv=cv, scoring="roc_auc").mean())
        for name, m in candidates.items()
    }
    best = max(scores, key=scores.get)
    model = build_pipeline(candidates[best]).fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "cv_roc_auc": {k: round(v, 4) for k, v in scores.items()},
        "best_model": best,
        "test": {
            "roc_auc": round(roc_auc_score(y_test, prob), 4),
            "pr_auc": round(average_precision_score(y_test, prob), 4),
            "brier": round(brier_score_loss(y_test, prob), 4),
            "churn_rate": round(float(y_test.mean()), 4),
        },
        "strategies": compare_strategies(
            prob, y_test, X_test["MonthlyCharges"], Assumptions()),
    }

    REPORTS.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    CalibrationDisplay.from_predictions(y_test, prob, n_bins=10)
    plt.title("Calibration (test set)")
    plt.tight_layout()
    plt.savefig(REPORTS / "calibration.png", dpi=130)
    plt.close()

    imp = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                                 n_repeats=10, random_state=SEED)
    order = imp.importances_mean.argsort()[-10:]
    plt.barh(X_test.columns[order], imp.importances_mean[order])
    plt.xlabel("Drop in ROC AUC when shuffled")
    plt.title("Top 10 features")
    plt.tight_layout()
    plt.savefig(REPORTS / "importance.png", dpi=130)
    plt.close()
    return metrics


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
