from backend.agent import recovery_agent
from backend.agent.recovery_agent import execute_agent_recovery_workflow
from backend.policy.policy_engine import PolicyConfig

AUTH = {"transaction_id": "TXN_GATE", "amount": 120.0, "payment_status": "Failed",
        "failure_reason": "Authentication Failed", "retry_count": 0, "risk_level": "MEDIUM"}


def _llm(action, reason="llm"):
    return {"recommended_action": action, "priority": "HIGH", "reason": reason, "expected_recovery": "MEDIUM",
            "confidence": "HIGH", "decision_source": "GEMINI_AGENT"}


def test_gate_rejects_bad_llm_proposal_and_feeds_back(monkeypatch):
    calls = []

    def fake_llm(txn, previous_attempts=None, attempt_number=1, eligible=None, policy_feedback=None, policy=None):
        calls.append(list(policy_feedback or []))
        return _llm("RETRY_PAYMENT") if not policy_feedback else _llm("REAUTHENTICATE")

    executed = []
    monkeypatch.setattr(recovery_agent, "consult_gemini_agent", fake_llm)
    monkeypatch.setattr(recovery_agent, "execute_recovery_tool",
                        lambda a, t, c, attempt=1: executed.append(a) or {"status": "RECOVERED", "recovered_amount": 120.0, "message": "ok"})
    res = execute_agent_recovery_workflow(AUTH, max_attempts=2)
    assert executed == ["REAUTHENTICATE"]                      # the rejected action never executed
    assert res["policy_rejections"] == 1
    assert calls[1] and calls[1][0]["verdict"] == "REJECTED"  # rejection reason was fed back to the agent
    assert [d["verdict"] for d in res["policy_decisions"]] == ["REJECTED", "APPROVED"]
    assert res["final_outcome"] == "RECOVERED"


def test_policy_safe_fallback_when_llm_keeps_proposing_bad_actions(monkeypatch):
    monkeypatch.setattr(recovery_agent, "consult_gemini_agent", lambda *a, **k: _llm("RETRY_PAYMENT"))
    executed = []
    monkeypatch.setattr(recovery_agent, "execute_recovery_tool",
                        lambda a, t, c, attempt=1: executed.append(a) or {"status": "NOT_RECOVERED", "recovered_amount": 0.0, "message": "no"})
    res = execute_agent_recovery_workflow(AUTH, max_attempts=1)
    assert executed == ["REAUTHENTICATE"]
    assert any(d["proposed_by"] == "POLICY_SAFE_FALLBACK" for d in res["policy_decisions"])


def test_high_amount_is_escalated_without_execution(monkeypatch):
    executed = []
    monkeypatch.setattr(recovery_agent, "execute_recovery_tool", lambda *a, **k: executed.append(a) or {})
    res = execute_agent_recovery_workflow({**AUTH, "amount": 25000.0}, max_attempts=2, use_llm=False)
    assert res["final_outcome"] == "ESCALATED" and res["escalated"]
    assert executed == []
    assert res["escalation"]["rules"] == ["P5_AMOUNT_LIMIT"]


def test_successful_payment_is_never_recovered(monkeypatch):
    executed = []
    monkeypatch.setattr(recovery_agent, "execute_recovery_tool", lambda *a, **k: executed.append(a) or {})
    res = execute_agent_recovery_workflow({**AUTH, "payment_status": "Success", "risk_level": "HIGH"}, use_llm=False)
    assert res["final_outcome"] == "NOT_APPLICABLE" and executed == []


def test_attempts_capped_by_policy(monkeypatch):
    monkeypatch.setattr(recovery_agent, "execute_recovery_tool",
                        lambda a, t, c, attempt=1: {"status": "NOT_RECOVERED", "recovered_amount": 0.0, "message": "x"})
    txn = {**AUTH, "failure_reason": "Server Error"}
    res = execute_agent_recovery_workflow(txn, max_attempts=5, policy=PolicyConfig(max_attempts_per_transaction=2),
                                          use_llm=False)
    assert res["number_of_attempts"] == 2


def test_llm_budget_limits_calls(monkeypatch):
    recovery_agent.reset_llm_budget(limit=0)
    monkeypatch.setattr(recovery_agent, "get_llm_client", lambda: object())
    assert recovery_agent.consult_gemini_agent(AUTH) is None
    recovery_agent.reset_llm_budget()


def test_invalid_llm_json_falls_back(monkeypatch):
    class Resp:
        text = '{"recommended_action": "DELETE_ACCOUNT"}'

    class Models:
        def generate_content(self, **kw):
            return Resp()

    class Client:
        models = Models()

    recovery_agent.reset_llm_budget(limit=10)
    monkeypatch.setattr(recovery_agent, "get_llm_client", lambda: Client())
    assert recovery_agent.consult_gemini_agent(AUTH) is None   # schema validation rejects it
    res = execute_agent_recovery_workflow(AUTH, max_attempts=1)
    assert res["decision_source"] in ("RULE_BASED_FALLBACK", "POLICY_SAFE_FALLBACK")


def test_valid_gemini_json_is_used(monkeypatch):
    class Resp:
        text = ('{"risk_level":"MEDIUM","failure_reason":"Authentication Failed","recommended_action":"REAUTHENTICATE",'
                '"priority":"HIGH","reason":"OTP failed; ask the customer to re-authenticate.","expected_recovery":"MEDIUM",'
                '"confidence":"HIGH","requires_reevaluation":false}')

    class Models:
        def generate_content(self, **kw):
            assert "Policy-eligible actions" in kw["contents"]
            return Resp()

    class Client:
        models = Models()

    recovery_agent.reset_llm_budget(limit=10)
    monkeypatch.setattr(recovery_agent, "get_llm_client", lambda: Client())
    monkeypatch.setattr(recovery_agent, "execute_recovery_tool",
                        lambda a, t, c, attempt=1: {"status": "RECOVERED", "recovered_amount": 120.0, "message": "ok"})
    res = execute_agent_recovery_workflow(AUTH, max_attempts=1)
    assert res["decision_source"] == "GEMINI_AGENT" and res["recommended_action"] == "REAUTHENTICATE"
    assert recovery_agent.get_llm_usage()["calls"] == 1
