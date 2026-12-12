import io

from fastapi.testclient import TestClient

from backend.app import app

client = TestClient(app)


def _csv(small_df):
    buf = io.StringIO()
    small_df.head(1500).to_csv(buf, index=False)
    return buf.getvalue().encode()


def test_policy_endpoints():
    r = client.get("/api/policy")
    assert r.status_code == 200 and "auto_recovery_amount_limit" in r.json()
    r = client.put("/api/policy", json={"auto_recovery_amount_limit": 750})
    assert r.status_code == 200 and r.json()["auto_recovery_amount_limit"] == 750
    assert client.put("/api/policy", json={"not_a_field": 1}).status_code == 400
    assert client.put("/api/policy", json={"max_attempts_per_transaction": 0}).status_code == 400
    r = client.post("/api/policy/check", json={"action": "RETRY_PAYMENT", "transaction": {
        "transaction_id": "X", "amount": 10, "payment_status": "Failed", "failure_reason": "Insufficient Funds"}})
    assert r.json()["verdict"] == "REJECTED"


def test_full_pipeline_escalation_and_evaluation(small_df):
    r = client.post("/api/analyze?use_llm=false&max_attempts=2", files={"file": ("pay.csv", _csv(small_df), "text/csv")})
    assert r.status_code == 200, r.text
    body = r.json()
    ds = body["dataset_id"]
    assert body["evaluation"]["approaches"]["C_AGENTIC"]["PVR"] == 0.0
    assert any(x["column"] == "gateway_status" for x in body["leakage_report"])
    assert client.get("/api/analysis/latest").status_code == 200

    m = client.get(f"/api/metrics?dataset_id={ds}").json()
    assert m["failed_transactions"] > 0 and m["recovery_rate"] < 100

    failed = client.get(f"/api/transactions?dataset_id={ds}&payment_status=Failed&limit=1").json()["transactions"][0]
    prof = client.get(f"/api/recovery/{failed['transaction_id']}").json()
    assert prof["policy_decisions"], "every recovery decision must be logged"
    assert client.get(f"/api/agent/trace/{failed['transaction_id']}").status_code == 200
    assert client.get(f"/api/recovery/strategies?dataset_id={ds}").status_code == 200
    assert client.get(f"/api/policy/summary?dataset_id={ds}").json()["total_proposals"] > 0

    r = client.post(f"/api/evaluate?dataset_id={ds}&population=all_failed")
    assert r.status_code == 200 and set(r.json()["approaches"]) == {"A_RULE_BASED", "B_ML_ONLY", "C_AGENTIC"}


def test_escalation_resolution_flow():
    client.put("/api/policy", json={"auto_recovery_amount_limit": 50})
    import pandas as pd
    df = pd.DataFrame([{"transaction_id": f"HV{i}", "amount": 900.0 + i, "payment_method": "UPI", "bank": "HDFC",
                        "transaction_hour": 3, "device_type": "Mobile", "network_type": "4G",
                        "authentication_status": "TIMED_OUT", "gateway": "Stripe", "gateway_status": "ERROR",
                        "retry_count": 0, "failure_reason": "Server Error", "payment_status": "Failed"} for i in range(30)]
                      + [{"transaction_id": f"OK{i}", "amount": 20.0, "payment_method": "UPI", "bank": "HDFC",
                          "transaction_hour": 12, "device_type": "Mobile", "network_type": "Wi-Fi",
                          "authentication_status": "SUCCESS", "gateway": "Stripe", "gateway_status": "SUCCESS",
                          "retry_count": 0, "failure_reason": "None", "payment_status": "Success"} for i in range(60)])
    r = client.post("/api/analyze?use_llm=false&run_evaluation=false",
                    files={"file": ("hv.csv", df.to_csv(index=False).encode(), "text/csv")})
    assert r.status_code == 200, r.text
    ds = r.json()["dataset_id"]
    pending = client.get(f"/api/escalations?dataset_id={ds}&status=PENDING").json()
    assert len(pending) == 30
    r = client.post(f"/api/escalations/{pending[0]['id']}/resolve", json={"decision": "APPROVE", "reviewer_note": "ok"})
    assert r.status_code == 200 and r.json()["status"] == "APPROVED"
    assert client.post(f"/api/escalations/{pending[0]['id']}/resolve", json={"decision": "APPROVE"}).status_code == 409
    r = client.post(f"/api/escalations/{pending[1]['id']}/resolve", json={"decision": "REJECT"})
    assert r.json()["status"] == "REJECTED"
