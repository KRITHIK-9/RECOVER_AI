from backend.pipeline.simulator import simulate_recovery_outcome, recovery_probability


def _txn(i, reason="Server Error"):
    return {"transaction_id": f"TXN{i}", "amount": 100.0, "failure_reason": reason, "retry_count": 0,
            "network_type": "4G", "transaction_hour": 12, "recommended_action": "RETRY_PAYMENT"}


def test_outcomes_are_deterministic():
    a = simulate_recovery_outcome(_txn(1), seed=42, attempt=1)
    b = simulate_recovery_outcome(_txn(1), seed=42, attempt=1)
    assert a == b


def test_outcomes_vary_across_transactions():
    """Regression test: an earlier version recovered almost every payment because of RNG re-seeding."""
    results = [simulate_recovery_outcome(_txn(i), seed=42)["recovery_status"] for i in range(400)]
    rate = results.count("RECOVERED") / len(results)
    assert 0.35 < rate < 0.65  # base probability for RETRY on Server Error is 0.50


def test_cause_matched_action_is_more_likely():
    t = _txn(1, "Insufficient Funds")
    assert recovery_probability(t, "REQUEST_NEW_PAYMENT_METHOD") > recovery_probability(t, "RETRY_PAYMENT")
    t = _txn(1, "Authentication Failed")
    assert recovery_probability(t, "REAUTHENTICATE") > recovery_probability(t, "RETRY_PAYMENT")


def test_later_attempts_are_less_likely():
    t = _txn(1, "Gateway Timeout")
    assert recovery_probability(t, "SWITCH_GATEWAY", 1) > recovery_probability(t, "SWITCH_GATEWAY", 2)
