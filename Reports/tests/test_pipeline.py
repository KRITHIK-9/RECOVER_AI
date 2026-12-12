import pytest
import pandas as pd
from backend.pipeline.feature_engineering import engineer_features
from backend.pipeline.preprocessing import prepare_features_and_target

def test_engineer_features():
    df = pd.DataFrame({
        "transaction_hour": [3, 14],
        "retry_count": [0, 3],
        "amount": [100.0, 500.0],
        "network_type": ["3G", "Wi-Fi"]
    })
    df_fe = engineer_features(df)
    assert df_fe.loc[0, "is_night_transaction"] == 1
    assert df_fe.loc[1, "is_night_transaction"] == 0
    assert df_fe.loc[1, "high_retry_flag"] == 1

def test_prepare_features_and_target():
    df = pd.DataFrame({
        "transaction_id": ["TXN1", "TXN2"],
        "payment_status": ["Success", "Failed"],
        "amount": [10.0, 20.0],
        "payment_method": ["UPI", "Credit Card"]
    })
    X, y, num_cols, cat_cols = prepare_features_and_target(df)
    assert "transaction_id" not in X.columns
    assert "payment_status" not in X.columns
    assert list(y) == [0, 1]
    assert "amount" in num_cols
    assert "payment_method" in cat_cols
