from backend.policy.policy_engine import (PolicyConfig, evaluate_action, eligible_actions, audit_executed_actions,
                                          save_policy, load_policy, reset_policy_cache, APPROVED, REJECTED, ESCALATED)

FAILED = {"transaction_id": "T1", "amount": 100.0, "payment_status": "Failed", "failure_reason": "Gateway Timeout"}


def test_approves_eligible_action():
    assert evaluate_action("SWITCH_GATEWAY", FAILED).verdict == APPROVED


def test_rejects_recovery_of_successful_payment():
    d = evaluate_action("RETRY_PAYMENT", {**FAILED, "payment_status": "Success"})
    assert d.verdict == REJECTED and "P1_NOT_FAILED" in d.rules_violated


def test_max_attempts_cap():
    policy = PolicyConfig(max_attempts_per_transaction=2)
    hist = [{"action": "RETRY_PAYMENT", "result_status": "NOT_RECOVERED"},
            {"action": "SWITCH_GATEWAY", "result_status": "NOT_RECOVERED"}]
    d = evaluate_action("REQUEST_NEW_PAYMENT_METHOD", FAILED, hist, policy)
    assert d.verdict == REJECTED and "P2_MAX_ATTEMPTS" in d.rules_violated


def test_retry_cap():
    policy = PolicyConfig(max_retry_payment_per_transaction=1)
    hist = [{"action": "RETRY_PAYMENT", "result_status": "NOT_RECOVERED"}]
    d = evaluate_action("RETRY_PAYMENT", FAILED, hist, policy)
    assert "P3_RETRY_CAP" in d.rules_violated


def test_recovery_window():
    policy = PolicyConfig(recovery_window_hours=10)
    d = evaluate_action("REQUEST_NEW_PAYMENT_METHOD", FAILED, [], policy)  # 24h delay > 10h window
    assert "P4_RECOVERY_WINDOW" in d.rules_violated


def test_amount_limit_escalates_and_human_override():
    big = {**FAILED, "amount": 5000.0}
    d = evaluate_action("SWITCH_GATEWAY", big)
    assert d.verdict == ESCALATED and d.rules_violated == ["P5_AMOUNT_LIMIT"]
    assert evaluate_action("SWITCH_GATEWAY", big, human_approved=True).verdict == APPROVED


def test_ineligible_action_for_cause():
    d = evaluate_action("RETRY_PAYMENT", {**FAILED, "failure_reason": "Insufficient Funds"})
    assert d.verdict == REJECTED and "P6_ACTION_ELIGIBILITY" in d.rules_violated
    assert eligible_actions({**FAILED, "failure_reason": "Insufficient Funds"}) == ["REQUEST_NEW_PAYMENT_METHOD"]


def test_no_repeat_failed_action():
    hist = [{"action": "SWITCH_GATEWAY", "result_status": "NOT_RECOVERED"}]
    d = evaluate_action("SWITCH_GATEWAY", FAILED, hist)
    assert "P7_NO_REPEAT_FAILED" in d.rules_violated


def test_unknown_action_rejected():
    d = evaluate_action("REFUND_EVERYTHING", FAILED)
    assert d.verdict == REJECTED and d.rules_violated == ["P8_UNKNOWN_ACTION"]


def test_escalate_and_no_action():
    assert evaluate_action("ESCALATE_TO_HUMAN", FAILED).verdict == ESCALATED
    assert evaluate_action("NO_ACTION", FAILED).verdict == APPROVED


def test_audit_counts_violations_of_blind_retries():
    auth = {**FAILED, "failure_reason": "Authentication Failed"}
    assert audit_executed_actions(auth, ["RETRY_PAYMENT", "RETRY_PAYMENT"]) == 2
    assert audit_executed_actions(FAILED, ["RETRY_PAYMENT", "SWITCH_GATEWAY"]) == 0


def test_policy_save_and_load_roundtrip(tmp_path):
    path = str(tmp_path / "p.json")
    save_policy(PolicyConfig(auto_recovery_amount_limit=250.0), path)
    reset_policy_cache()
    assert load_policy(path).auto_recovery_amount_limit == 250.0


def test_invalid_policy_rejected():
    import pytest
    with pytest.raises(ValueError):
        PolicyConfig.from_dict({"max_attempts_per_transaction": 0})
