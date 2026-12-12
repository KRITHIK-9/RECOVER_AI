import pandas as pd

from backend.evaluation.evaluator import evaluate_approaches, evaluation_table


def _df():
    rows = []
    reasons = ["Authentication Failed", "Server Error", "Gateway Timeout", "Insufficient Funds"]
    for i in range(120):
        rows.append({"transaction_id": f"E{i}", "amount": 50.0 + i, "payment_status": "Failed",
                     "failure_reason": reasons[i % 4], "retry_count": i % 3, "network_type": "4G",
                     "transaction_hour": 12, "risk_level": ["LOW", "MEDIUM", "HIGH"][i % 3],
                     "failure_probability": 0.5})
    rows.append({"transaction_id": "S1", "amount": 10.0, "payment_status": "Success", "failure_reason": "None"})
    return pd.DataFrame(rows)


def test_evaluation_structure_and_safety():
    res = evaluate_approaches(_df(), max_attempts=2, population="all_failed")
    assert res["eligible_transactions"] == 120
    a, b, c = (res["approaches"][k] for k in ("A_RULE_BASED", "B_ML_ONLY", "C_AGENTIC"))
    assert c["PVR"] == 0.0                     # gated approach never executes a policy-violating action
    assert a["PVR"] > 0.0                      # blind retries on auth / insufficient-funds failures violate policy
    assert a["PRR"] is None and b["PRR"] is None
    for m in (a, b, c):
        assert 0 <= m["RSR"] <= 100 and m["RAC"] <= 2
    table = evaluation_table(res)
    assert len(table) == 3 and "RSR %" in table.columns


def test_evaluation_is_reproducible():
    r1 = evaluate_approaches(_df(), population="all_failed")
    r2 = evaluate_approaches(_df(), population="all_failed")
    strip = lambda r: {k: {m: v for m, v in d.items() if m != "avg_latency_ms"} for k, d in r["approaches"].items()}
    assert strip(r1) == strip(r2)
