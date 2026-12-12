import pytest
import pandas as pd
from backend.pipeline.explainability import compute_contributing_factors, add_explainability_batch

def test_compute_contributing_factors_rule_fallback():
    row = {
        "transaction_id": "TXN_EXP_1",
        "gateway_status": "TIMEOUT",
        "retry_count": 3,
        "network_type": "3G",
        "transaction_hour": 2,
        "amount": 750.0,
        "risk_level": "HIGH"
    }
    factors = compute_contributing_factors(row)
    assert isinstance(factors, list)
    assert len(factors) > 0

def test_add_explainability_batch():
    df = pd.DataFrame([
        {"transaction_id": "TXN_B1", "gateway_status": "TIMEOUT", "retry_count": 2, "amount": 100.0, "risk_level": "HIGH"},
        {"transaction_id": "TXN_B2", "gateway_status": "SUCCESS", "retry_count": 0, "amount": 50.0, "risk_level": "LOW"}
    ])
    df_out = add_explainability_batch(df)
    assert "contributing_factors" in df_out.columns
    assert len(df_out["contributing_factors"].iloc[0]) > 0
