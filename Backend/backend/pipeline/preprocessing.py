"""
Preprocessing and target-leakage control.

Prediction target: payment_status (Failed = 1, Success = 0), i.e. the probability that a
payment FAILS, estimated from information available before the payment outcome is known.

Leakage control (three layers)
1. Identifiers, labels and pipeline outputs are always removed.
2. Post-outcome fields are removed in LEAKAGE_MODE=strict (default):
   gateway_status / authentication_status are only known after the payment completes,
   and retry_count is recorded because a payment failed. LEAKAGE_MODE=lenient keeps
   retry_count (useful if your data records retries made *before* the current attempt).
3. Automatic detector: any remaining column that predicts the target almost perfectly on
   its own (single-feature ROC-AUC >= 0.95 on the training split) is dropped and reported.
"""
import os
from typing import Tuple, List, Dict, Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# 1. Always removed
LEAKAGE_AND_ID_COLUMNS = [
    "transaction_id", "payment_status", "failure_reason", "recovery_action", "recovered",
    "recovered_amount", "predicted_status", "failure_probability", "risk_level",
    "predicted_failure_reason", "supporting_factors", "contributing_factors", "recommended_action",
    "recovery_status", "agent_reasoning",
]

# 2. Known only after the payment outcome
POST_OUTCOME_COLUMNS = {
    "gateway_status": "Gateway response is only known after the payment attempt (encodes the outcome).",
    "authentication_status": "Authentication result is recorded during/after the attempt (encodes the outcome).",
    "retry_count": "Retries are recorded because a payment failed (outcome-dependent).",
    "high_retry_flag": "Derived from retry_count.",
    "mobile_high_retry": "Derived from retry_count.",
}
LENIENT_ALLOWED = {"retry_count", "high_retry_flag", "mobile_high_retry"}

LEAKAGE_AUC_THRESHOLD = 0.95


def leakage_mode() -> str:
    mode = os.getenv("LEAKAGE_MODE", "strict").strip().lower()
    return mode if mode in ("strict", "lenient") else "strict"


def encode_target(df: pd.DataFrame) -> pd.Series:
    if "payment_status" not in df.columns:
        raise ValueError("Dataset does not contain 'payment_status' target column.")
    y_raw = df["payment_status"].astype(str).str.strip().str.lower()
    return y_raw.apply(lambda v: 1 if v in ["failed", "fail", "0", "false"] else 0).astype(int)


def single_feature_auc(x: pd.Series, y: pd.Series) -> float:
    """ROC-AUC of one column used alone (categoricals are target-mean encoded)."""
    try:
        if x.dtype.kind in "biuf":
            score = pd.to_numeric(x, errors="coerce").fillna(x.median() if len(x) else 0)
        else:
            xs = x.astype(str)
            score = xs.map(y.groupby(xs).mean())
        auc = roc_auc_score(y, score)
        return float(max(auc, 1 - auc))
    except Exception:
        return 0.5


def select_feature_columns(df_train: pd.DataFrame, y_train: pd.Series) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Return usable feature columns and a leakage report."""
    mode = leakage_mode()
    report: List[Dict[str, Any]] = []
    candidates = []
    for col in df_train.columns:
        if col in LEAKAGE_AND_ID_COLUMNS:
            continue
        if col in POST_OUTCOME_COLUMNS and not (mode == "lenient" and col in LENIENT_ALLOWED):
            report.append({"column": col, "action": "EXCLUDED", "rule": "post-outcome field",
                           "reason": POST_OUTCOME_COLUMNS[col],
                           "single_feature_auc": round(single_feature_auc(df_train[col], y_train), 4)})
            continue
        candidates.append(col)

    kept = []
    for col in candidates:
        auc = single_feature_auc(df_train[col], y_train)
        if auc >= LEAKAGE_AUC_THRESHOLD:
            report.append({"column": col, "action": "EXCLUDED", "rule": "automatic detector",
                           "reason": f"Predicts the target almost perfectly on its own (AUC {auc:.3f}).",
                           "single_feature_auc": round(auc, 4)})
        else:
            kept.append(col)
    return kept, report


def split_column_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    numeric_cols = list(X.select_dtypes(include=[np.number]).columns)
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    return numeric_cols, categorical_cols


def prepare_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    """Backwards-compatible helper: drops always-excluded and post-outcome columns."""
    df_clean = df.drop_duplicates().copy()
    y = encode_target(df_clean)
    drop = [c for c in LEAKAGE_AND_ID_COLUMNS if c in df_clean.columns]
    mode = leakage_mode()
    drop += [c for c in POST_OUTCOME_COLUMNS if c in df_clean.columns
             and not (mode == "lenient" and c in LENIENT_ALLOWED)]
    X = df_clean.drop(columns=drop)
    numeric_cols, categorical_cols = split_column_types(X)
    return X, y, numeric_cols, categorical_cols


def build_preprocessing_pipeline(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[("num", num_pipeline, numeric_cols), ("cat", cat_pipeline, categorical_cols)],
        remainder="drop",
    )
