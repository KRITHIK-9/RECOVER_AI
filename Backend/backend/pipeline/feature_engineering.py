"""
Feature engineering.

Statistics that depend on the data (average amount, high-amount threshold) are learned on
the TRAINING split only (fit_feature_stats) and re-used at prediction time, so the test
set and new transactions never influence their own features.
"""
from typing import Dict, Any, Optional

import pandas as pd

NIGHT_HOURS = [22, 23, 0, 1, 2, 3, 4, 5]


def fit_feature_stats(df: pd.DataFrame) -> Dict[str, Any]:
    if "amount" in df.columns and len(df) > 0:
        amt = pd.to_numeric(df["amount"], errors="coerce")
        return {"mean_amount": float(amt.mean()), "high_amount_threshold": float(amt.quantile(0.75))}
    return {"mean_amount": 1.0, "high_amount_threshold": 0.0}


def engineer_features(df: pd.DataFrame, stats: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    df = df.copy()
    stats = stats or fit_feature_stats(df)

    if "transaction_hour" in df.columns:
        df["is_night_transaction"] = df["transaction_hour"].isin(NIGHT_HOURS).astype(int)
    else:
        df["is_night_transaction"] = 0

    if "retry_count" in df.columns:
        df["high_retry_flag"] = (pd.to_numeric(df["retry_count"], errors="coerce").fillna(0) >= 2).astype(int)
    else:
        df["high_retry_flag"] = 0

    if "amount" in df.columns:
        amt = pd.to_numeric(df["amount"], errors="coerce")
        df["amount_to_avg_ratio"] = (amt / (stats["mean_amount"] + 1e-5)).round(4)
        df["is_high_amount"] = (amt > stats["high_amount_threshold"]).astype(int)
    else:
        df["amount_to_avg_ratio"] = 1.0
        df["is_high_amount"] = 0

    if "device_type" in df.columns:
        df["is_mobile"] = (df["device_type"].astype(str).str.lower() == "mobile").astype(int)
    else:
        df["is_mobile"] = 0

    if "network_type" in df.columns:
        df["is_weak_network"] = df["network_type"].isin(["3G", "4G"]).astype(int)
    else:
        df["is_weak_network"] = 0

    if "network_type" in df.columns and "retry_count" in df.columns:
        df["mobile_high_retry"] = ((df["network_type"].isin(["3G", "4G"])) &
                                   (pd.to_numeric(df["retry_count"], errors="coerce").fillna(0) > 0)).astype(int)
    else:
        df["mobile_high_retry"] = 0

    return df
