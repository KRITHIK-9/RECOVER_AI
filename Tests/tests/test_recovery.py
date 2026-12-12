import pytest
from backend.pipeline.recovery_engine import recommend_recovery_action

def test_recovery_gateway_timeout_low_retry():
    txn = {
        "payment_status": "Failed",
        "failure_reason": "Gateway Timeout",
        "retry_count": 1,
        "risk_level": "HIGH"
    }
    rec = recommend_recovery_action(txn)
    assert rec["recommended_action"] == "RETRY_PAYMENT"

def test_recovery_gateway_timeout_high_retry():
    txn = {
        "payment_status": "Failed",
        "failure_reason": "Gateway Timeout",
        "retry_count": 2,
        "risk_level": "HIGH"
    }
    rec = recommend_recovery_action(txn)
    assert rec["recommended_action"] == "SWITCH_GATEWAY"

def test_recovery_authentication_failed():
    txn = {
        "payment_status": "Failed",
        "failure_reason": "Authentication Failed",
        "retry_count": 0,
        "risk_level": "HIGH"
    }
    rec = recommend_recovery_action(txn)
    assert rec["recommended_action"] == "REAUTHENTICATE"

def test_recovery_insufficient_funds():
    txn = {
        "payment_status": "Failed",
        "failure_reason": "Insufficient Funds",
        "retry_count": 0,
        "risk_level": "MEDIUM"
    }
    rec = recommend_recovery_action(txn)
    assert rec["recommended_action"] == "REQUEST_NEW_PAYMENT_METHOD"

def test_simulator_batch_with_no_action():
    import pandas as pd
    from backend.pipeline.simulator import simulate_batch_recoveries
    df = pd.DataFrame([
        {"recommended_action": "NO_ACTION", "failure_reason": "None", "amount": 100.0, "retry_count": 0, "network_type": "Wi-Fi"},
        {"recommended_action": "SWITCH_GATEWAY", "failure_reason": "Gateway Timeout", "amount": 200.0, "retry_count": 2, "network_type": "4G"}
    ])
    df_sim = simulate_batch_recoveries(df)
    assert df_sim.loc[0, "recovery_status"] == "NOT_RECOVERED"
    assert df_sim.loc[0, "recovery_probability"] == 0.0
    assert df_sim.loc[1, "recovery_probability"] > 0.0
