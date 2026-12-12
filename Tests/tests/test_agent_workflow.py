import pytest
from backend.agent.recovery_agent import execute_agent_recovery_workflow, consult_gemini_agent
from backend.agent.schemas import AgentRecoveryRecommendation, AllowedAction, RiskLevel

def test_execute_agent_recovery_workflow_max_attempts(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    
    txn = {
        "transaction_id": "TXN_MULTI_TEST",
        "amount": 250.0,
        "payment_status": "Failed",
        "failure_reason": "Gateway Timeout",
        "retry_count": 2,
        "risk_level": "HIGH"
    }
    
    workflow_res = execute_agent_recovery_workflow(txn, max_attempts=2)
    assert workflow_res["transaction_id"] == "TXN_MULTI_TEST"
    assert workflow_res["number_of_attempts"] <= 2
    assert "decision_trace" in workflow_res
    assert workflow_res["decision_source"] == "RULE_BASED_FALLBACK"

def test_agent_fallback_on_malformed_llm_response(monkeypatch):
    def mock_consult(*args, **kwargs):
        return None
        
    monkeypatch.setattr("backend.agent.recovery_agent.consult_gemini_agent", mock_consult)
    
    txn = {
        "transaction_id": "TXN_FALLBACK_TEST",
        "amount": 100.0,
        "payment_status": "Failed",
        "failure_reason": "Authentication Failed",
        "risk_level": "HIGH"
    }
    
    res = execute_agent_recovery_workflow(txn)
    assert res["decision_source"] == "RULE_BASED_FALLBACK"
    assert res["recommended_action"] == "REAUTHENTICATE"

def test_agent_reevaluation_loop_simulation(monkeypatch):
    # Test Attempt 1 fails -> Agent re-evaluates -> Attempt 2 succeeds
    consult_call_count = 0
    
    def mock_gemini_consult(txn_data, previous_attempts=None, attempt_number=1, **kwargs):
        nonlocal consult_call_count
        consult_call_count += 1
        if attempt_number == 1:
            return {
                "recommended_action": "RETRY_PAYMENT",
                "priority": "HIGH",
                "reason": "Attempting initial retry.",
                "expected_recovery": "MEDIUM",
                "confidence": "HIGH",
                "decision_source": "GEMINI_AGENT"
            }
        else:
            # Re-evaluation step chooses alternative action
            assert previous_attempts is not None
            assert len(previous_attempts) == 1
            return {
                "recommended_action": "SWITCH_GATEWAY",
                "priority": "HIGH",
                "reason": "Retry failed, switching gateway to recover payment.",
                "expected_recovery": "HIGH",
                "confidence": "HIGH",
                "decision_source": "GEMINI_AGENT"
            }

    monkeypatch.setattr("backend.agent.recovery_agent.consult_gemini_agent", mock_gemini_consult)
    
    # Mock recovery tool execution: first attempt fails, second succeeds
    def mock_execute_tool(action, txn_id, ctx, attempt=1, **kwargs):
        if attempt == 1:
            return {
                "status": "NOT_RECOVERED",
                "recovered_amount": 0.0,
                "message": "Gateway timeout on retry."
            }
        else:
            return {
                "status": "RECOVERED",
                "recovered_amount": 350.0,
                "message": "Switched gateway successfully."
            }

    monkeypatch.setattr("backend.agent.recovery_agent.execute_recovery_tool", mock_execute_tool)
    
    txn = {
        "transaction_id": "TXN_REEVAL_001",
        "amount": 350.0,
        "payment_status": "Failed",
        "failure_reason": "Gateway Timeout",
        "retry_count": 1,
        "risk_level": "HIGH"
    }
    
    result = execute_agent_recovery_workflow(txn, max_attempts=2)
    assert consult_call_count == 2
    assert result["final_outcome"] == "RECOVERED"
    assert result["recovered_amount"] == 350.0
    assert result["number_of_attempts"] == 2
    assert len(result["attempts"]) == 2
    assert result["attempts"][0]["action"] == "RETRY_PAYMENT"
    assert result["attempts"][0]["result_status"] == "NOT_RECOVERED"
    assert result["attempts"][1]["action"] == "SWITCH_GATEWAY"
    assert result["attempts"][1]["result_status"] == "RECOVERED"
    assert result["decision_source"] == "GEMINI_AGENT"

def test_dynamic_transaction_state_propagation(monkeypatch):
    captured_states = []
    
    def mock_gemini_consult(txn_data, previous_attempts=None, attempt_number=1, **kwargs):
        captured_states.append(dict(txn_data))
        return {
            "recommended_action": "SWITCH_GATEWAY",
            "priority": "MEDIUM",
            "reason": "Switching gateway.",
            "expected_recovery": "MEDIUM",
            "confidence": "MEDIUM",
            "decision_source": "GEMINI_AGENT"
        }
        
    def mock_execute_tool(action, txn_id, ctx, attempt=1, **kwargs):
        return {
            "status": "NOT_RECOVERED",
            "recovered_amount": 0.0,
            "message": "Failed attempt."
        }

    monkeypatch.setattr("backend.agent.recovery_agent.consult_gemini_agent", mock_gemini_consult)
    monkeypatch.setattr("backend.agent.recovery_agent.execute_recovery_tool", mock_execute_tool)
    
    txn = {
        "transaction_id": "TXN_DYNAMIC_TEST",
        "amount": 120.0,
        "payment_status": "Failed",
        "failure_reason": "Gateway Timeout",
        "retry_count": 0,
        "risk_level": "HIGH"
    }
    
    res = execute_agent_recovery_workflow(txn, max_attempts=2)
    # Attempt 2: repeating the failed SWITCH_GATEWAY is rejected by policy (P7), so the agent is asked again
    assert len(captured_states) >= 2
    assert res["attempts"][1]["action"] != "SWITCH_GATEWAY"
    # Verify dynamic state changed between attempt 1 and 2
    assert captured_states[0]["retry_count"] == 0
    assert captured_states[1]["retry_count"] == 1
    assert captured_states[1]["gateway_status"] == "REROUTED"
