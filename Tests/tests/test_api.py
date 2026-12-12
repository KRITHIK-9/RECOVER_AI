import pytest
from fastapi.testclient import TestClient
from backend.app import app

client = TestClient(app)

def test_health_check():
    response = client.get("/api/health")
    assert response.status_code == 200
    json_data = response.json()
    assert json_data["status"] == "healthy"
    assert "payment_provider" in json_data
    assert "policy" in json_data

def test_model_status():
    response = client.get("/api/model/status")
    assert response.status_code == 200
    assert "has_trained_model" in response.json()

def test_agent_single_analyze_endpoint():
    txn_data = {
        "transaction_id": "TXN_API_SINGLE",
        "amount": 150.0,
        "payment_method": "Credit Card",
        "bank": "Chase",
        "gateway": "Stripe",
        "gateway_status": "TIMEOUT",
        "retry_count": 1,
        "failure_reason": "Gateway Timeout",
        "failure_probability": 0.85,
        "risk_level": "HIGH"
    }
    response = client.post("/api/agent/analyze", json=txn_data)
    assert response.status_code == 200
    res = response.json()
    assert res["transaction_id"] == "TXN_API_SINGLE"
    assert "decision_trace" in res

def test_recovery_strategies_endpoint():
    response = client.get("/api/recovery/strategies")
    assert response.status_code in [200, 404]
