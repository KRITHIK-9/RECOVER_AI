import os
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd

from backend.pipeline.feature_engineering import engineer_features

MODEL_SAVE_DIR = os.getenv("RECOVERAI_MODEL_DIR") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "best_model_pipeline.joblib")

RISK_LOW_THRESHOLD = float(os.getenv("RISK_LOW_THRESHOLD", "0.30"))
RISK_HIGH_THRESHOLD = float(os.getenv("RISK_HIGH_THRESHOLD", "0.70"))


def load_best_model() -> Dict[str, Any]:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("No trained model found. Please train a model first.")
    return joblib.load(MODEL_PATH)


def get_risk_level(prob: float, low_thresh: float = RISK_LOW_THRESHOLD, med_thresh: float = RISK_HIGH_THRESHOLD) -> str:
    if prob < low_thresh:
        return "LOW"
    if prob < med_thresh:
        return "MEDIUM"
    return "HIGH"


def build_feature_matrix(df: pd.DataFrame, bundle: Dict[str, Any]) -> pd.DataFrame:
    df_fe = engineer_features(df, bundle.get("feature_stats"))
    X = df_fe.copy()
    for col in bundle["feature_names"]:
        if col not in X.columns:
            X[col] = np.nan
    return X[bundle["feature_names"]]


def predict_transactions(df: pd.DataFrame, low_thresh: float = RISK_LOW_THRESHOLD,
                         med_thresh: float = RISK_HIGH_THRESHOLD) -> pd.DataFrame:
    """Adds failure_probability, risk_level and predicted_status (probability that the payment FAILS)."""
    bundle = load_best_model()
    X = build_feature_matrix(df, bundle)
    probs = bundle["pipeline"].predict_proba(X)[:, 1]
    df_out = df.copy()
    df_out["failure_probability"] = np.round(probs, 4)
    df_out["risk_level"] = [get_risk_level(p, low_thresh, med_thresh) for p in probs]
    df_out["predicted_status"] = ["Failed" if p >= 0.50 else "Success" for p in probs]
    return df_out
