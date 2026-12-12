"""
Model training and selection.

* Stratified train/test split; all feature statistics are fitted on the training split.
* Leakage control from backend.pipeline.preprocessing (post-outcome fields + automatic detector).
* Three candidates: Logistic Regression, Random Forest, Gradient Boosting (class-balanced).
* Metrics on the held-out test split: accuracy, precision, recall, F1, ROC-AUC, PR-AUC,
  confusion matrix. Accuracy alone is misleading on imbalanced payment data, so selection
  uses 0.7 * F1 + 0.3 * Recall of the Failed class.
"""
import datetime
import os
from typing import Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from backend.pipeline.feature_engineering import engineer_features, fit_feature_stats
from backend.pipeline.preprocessing import (encode_target, select_feature_columns, split_column_types,
                                            build_preprocessing_pipeline, leakage_mode)

MODEL_SAVE_DIR = os.getenv("RECOVERAI_MODEL_DIR") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "best_model_pipeline.joblib")
RANDOM_STATE = 42


def get_candidate_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5,
                                                random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
                                                        random_state=RANDOM_STATE),
    }


def evaluate_classifier(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.5) -> Dict[str, Any]:
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    try:
        auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))
    except Exception:
        auc, pr_auc = 0.5, float(np.mean(y_test))
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(auc, 4),
        "pr_auc": round(pr_auc, 4),
        "positive_rate": round(float(np.mean(y_test)), 4),
        "threshold": threshold,
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
    }


def global_feature_importance(pipeline: Pipeline, top_k: int = 15) -> Dict[str, float]:
    """Importance aggregated back to original columns (|coef| for LR, impurity importance for trees)."""
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    names = pre.get_feature_names_out()
    if hasattr(clf, "coef_"):
        raw = np.abs(clf.coef_[0])
    elif hasattr(clf, "feature_importances_"):
        raw = clf.feature_importances_
    else:
        return {}
    agg: Dict[str, float] = {}
    cat_cols = []
    for name, cols in [(t[0], t[2]) for t in pre.transformers_ if t[0] == "cat"]:
        cat_cols = list(cols)
    for n, v in zip(names, raw):
        base = n.split("__", 1)[-1]
        if n.startswith("cat__"):
            for c in sorted(cat_cols, key=len, reverse=True):
                if base.startswith(c + "_"):
                    base = c
                    break
        agg[base] = agg.get(base, 0.0) + float(v)
    total = sum(agg.values()) or 1.0
    ranked = sorted(((k, v / total) for k, v in agg.items()), key=lambda x: x[1], reverse=True)[:top_k]
    return {k: round(v, 4) for k, v in ranked}


def train_models(df: pd.DataFrame, test_size: float = 0.2, cv_folds: int = 0) -> Dict[str, Any]:
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    df_clean = df.drop_duplicates().reset_index(drop=True)
    y = encode_target(df_clean)
    if y.nunique() < 2:
        raise ValueError("Training needs both Failed and Success payments in the dataset.")

    idx_train, idx_test = train_test_split(np.arange(len(df_clean)), test_size=test_size,
                                           random_state=RANDOM_STATE, stratify=y)
    raw_train, raw_test = df_clean.iloc[idx_train], df_clean.iloc[idx_test]
    y_train, y_test = y.iloc[idx_train], y.iloc[idx_test]

    stats = fit_feature_stats(raw_train)
    fe_train = engineer_features(raw_train, stats)
    fe_test = engineer_features(raw_test, stats)

    feature_cols, leakage_report = select_feature_columns(fe_train, y_train)
    X_train, X_test = fe_train[feature_cols], fe_test[feature_cols]
    numeric_cols, categorical_cols = split_column_types(X_train)

    results, pipelines = {}, {}
    weights = compute_sample_weight("balanced", y_train)
    for name, clf in get_candidate_models().items():
        pipe = Pipeline([("preprocessor", build_preprocessing_pipeline(numeric_cols, categorical_cols)),
                         ("classifier", clf)])
        if name == "Gradient Boosting":
            pipe.fit(X_train, y_train, classifier__sample_weight=weights)
        else:
            pipe.fit(X_train, y_train)
        metrics = evaluate_classifier(pipe, X_test, y_test)
        if cv_folds and cv_folds > 1 and name != "Gradient Boosting":
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
            scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
            metrics["cv_f1_mean"] = round(float(scores.mean()), 4)
            metrics["cv_f1_std"] = round(float(scores.std()), 4)
        results[name] = metrics
        pipelines[name] = pipe

    best_name = max(results, key=lambda n: results[n]["f1_score"] * 0.7 + results[n]["recall"] * 0.3)
    best_pipe = pipelines[best_name]
    importance = global_feature_importance(best_pipe)

    bundle = {
        "model_name": best_name,
        "pipeline": best_pipe,
        "feature_names": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "feature_stats": stats,
        "metrics": results[best_name],
        "all_metrics": results,
        "leakage_report": leakage_report,
        "leakage_mode": leakage_mode(),
        "feature_importance": importance,
        "target": "payment_status (Failed=1): probability that a payment fails",
        "test_transaction_ids": [str(t) for t in raw_test.get("transaction_id", pd.Series(dtype=str)).tolist()],
        "train_size": int(len(raw_train)),
        "test_size": int(len(raw_test)),
        "trained_at": datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds") + "Z",
    }
    joblib.dump(bundle, MODEL_PATH)

    # Clear cached bundle used by the explainability module
    try:
        from backend.pipeline import explainability
        explainability._CACHED_MODEL_BUNDLE = None
    except Exception:
        pass

    return {
        "selected_model": best_name,
        "metrics": results[best_name],
        "candidate_models": results,
        "leakage_report": leakage_report,
        "leakage_mode": bundle["leakage_mode"],
        "feature_importance": importance,
        "features_used": feature_cols,
        "train_size": bundle["train_size"],
        "test_size": bundle["test_size"],
        "target": bundle["target"],
        "test_transaction_ids": bundle["test_transaction_ids"],
    }


def train_and_select_best_model(df: pd.DataFrame) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Backwards-compatible wrapper."""
    report = train_models(df)
    return report["selected_model"], report["metrics"], report["candidate_models"]
