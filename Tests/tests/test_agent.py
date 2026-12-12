import pytest
from backend.agent.schemas import AgentRecoveryRecommendation, AllowedAction, RiskLevel, PriorityLevel, ExpectedRecovery
from backend.agent.recovery_agent import analyze_and_recommend

def test_pydantic_schema_validation():
    data = {
        "risk_level": "HIGH",
        "failure_reason": "Gateway Timeout",
        "recommended_action": "SWITCH_GATEWAY",
        "priority": "HIGH",
        "reason": "Gateway timed out repeatedly.",
        "expected_recovery": "HIGH"
    }
    rec = AgentRecoveryRecommendation(**data)
    assert rec.recommended_action == AllowedAction.SWITCH_GATEWAY
    assert rec.risk_level == RiskLevel.HIGH

def test_agent_fallback_without_api_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    
    txn = {
        "transaction_id": "TXN999",
        "amount": 150.0,
        "payment_status": "Failed",
        "failure_reason": "Authentication Failed",
        "retry_count": 0,
        "risk_level": "HIGH"
    }
    res = analyze_and_recommend(txn)
    assert res["recommended_action"] in [a.value for a in AllowedAction]
    assert res["source"] in ["RULE_BASED_FALLBACK", "DETERMINISTIC_RULES"]
