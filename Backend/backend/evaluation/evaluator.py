"""
Comparative evaluation of three recovery approaches on the SAME failed transactions,
with the SAME simulator, seed and attempt budget.

A  Rule-based baseline   - conventional fixed schedule: retry the payment on every attempt,
                            no diagnosis, no policy gate (typical "dunning" retry logic).
B  ML-only baseline      - action chosen from the ML risk tier only (no diagnosis, no agent,
                            no policy gate): LOW -> retry, MEDIUM -> switch gateway,
                            HIGH -> request a new payment method; next attempt moves down the list.
C  Hybrid agentic         - full RecoverAI: ML risk + diagnosis + agent (Gemini or rule fallback)
                            + deterministic policy gate + re-evaluation loop.

A and B run without the gate (as conventional systems do). Their executed actions are
audited afterwards against the same policy to compute the Policy Violation Rate (PVR).

Evaluation population: failed transactions in the model's held-out TEST split (not used for
training), unless population="all_failed".

Metric definitions (E = eligible failed transactions)
  RSR  Recovery Success Rate      = recovered transactions / |E| x 100
  ASR  Attempt Success Rate       = successful attempts / executed attempts x 100
  TRR  Total Recovered Revenue    = sum of recovered amounts
  RRR  Revenue Recovery Rate      = TRR / total amount of E x 100
  RAC  Recovery Attempt Count     = executed attempts / |E|
  RDE  Recovery Decision Effectiveness = TRR / executed attempts (revenue per attempt)
  PVR  Policy Violation Rate      = executed actions that break policy / executed attempts x 100
  PRR  Policy Rejection Rate      = rejected proposals / all proposals x 100 (approach C only)
  ESC  Escalation Rate            = escalated transactions / |E| x 100
  ER   Exception Rate             = transactions whose workflow raised an error / |E| x 100
"""
import datetime
import time
from typing import Dict, Any, List, Optional

import pandas as pd

from backend.agent.recovery_agent import (execute_agent_recovery_workflow, apply_attempt_to_state,
                                          reset_llm_budget, get_llm_usage, is_failed_payment)
from backend.pipeline.simulator import simulate_recovery_outcome
from backend.policy.policy_engine import load_policy, audit_executed_actions, PolicyConfig

APPROACHES = {
    "A_RULE_BASED": "A: Rule-based (fixed retry)",
    "B_ML_ONLY": "B: ML-only (risk tier)",
    "C_AGENTIC": "C: Hybrid agentic (RecoverAI)",
}

ML_ONLY_ORDER = {
    "LOW": ["RETRY_PAYMENT", "SWITCH_GATEWAY", "REQUEST_NEW_PAYMENT_METHOD"],
    "MEDIUM": ["SWITCH_GATEWAY", "RETRY_PAYMENT", "REQUEST_NEW_PAYMENT_METHOD"],
    "HIGH": ["REQUEST_NEW_PAYMENT_METHOD", "SWITCH_GATEWAY", "RETRY_PAYMENT"],
}


def _simulate_attempt(state: Dict[str, Any], action: str, attempt: int, seed: int) -> Dict[str, Any]:
    s = dict(state)
    s["recommended_action"] = action
    r = simulate_recovery_outcome(s, seed=seed, attempt=attempt)
    return {"status": r["recovery_status"], "recovered_amount": r["recovered_amount"], "message": r["simulation_note"]}


def _run_baseline(txn: Dict[str, Any], approach: str, max_attempts: int, seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    state = dict(txn)
    executed: List[str] = []
    recovered, amount = False, 0.0
    for attempt in range(1, max_attempts + 1):
        if approach == "A_RULE_BASED":
            action = "RETRY_PAYMENT"
        else:
            order = ML_ONLY_ORDER.get(str(txn.get("risk_level", "LOW")).upper(), ML_ONLY_ORDER["LOW"])
            action = order[min(attempt - 1, len(order) - 1)]
        res = _simulate_attempt(state, action, attempt, seed)
        executed.append(action)
        if res["status"] == "RECOVERED":
            recovered, amount = True, float(res["recovered_amount"])
            break
        apply_attempt_to_state(state, action, res)
    return {"recovered": recovered, "amount": amount, "executed": executed, "successful_attempts": int(recovered),
            "proposals": len(executed), "rejections": 0, "escalated": False, "exception": False,
            "latency_ms": (time.perf_counter() - t0) * 1000}


def _run_agentic(txn: Dict[str, Any], max_attempts: int, policy: PolicyConfig, use_llm: bool, seed: int) -> Dict[str, Any]:
    # Same simulator and seed as the baselines (never calls a live/test payment API)
    executor = lambda action, txn_id, state, attempt=1: _simulate_attempt(state, action, attempt, seed)
    wf = execute_agent_recovery_workflow(txn, max_attempts=max_attempts, policy=policy, use_llm=use_llm,
                                         executor=executor)
    executed = [a["action"] for a in wf["attempts"]]
    return {"recovered": wf["final_outcome"] == "RECOVERED", "amount": float(wf["recovered_amount"]),
            "executed": executed,
            "successful_attempts": sum(1 for a in wf["attempts"] if a["result_status"] == "RECOVERED"),
            "proposals": len(wf["policy_decisions"]), "rejections": wf["policy_rejections"],
            "escalated": wf["escalated"], "exception": bool(wf.get("exception")),
            "latency_ms": wf["latency_ms"]}


def _summarise(rows: List[Dict[str, Any]], amounts: List[float]) -> Dict[str, Any]:
    n = len(rows)
    attempts = sum(len(r["executed"]) for r in rows)
    recovered = sum(1 for r in rows if r["recovered"])
    trr = sum(r["amount"] for r in rows)
    total_amt = sum(amounts) or 1.0
    proposals = sum(r["proposals"] for r in rows)
    pct = lambda a, b: round(100.0 * a / b, 2) if b else 0.0
    return {
        "eligible_transactions": n,
        "recovered_transactions": recovered,
        "RSR": pct(recovered, n),
        "ASR": pct(sum(r["successful_attempts"] for r in rows), attempts),
        "TRR": round(trr, 2),
        "RRR": pct(trr, total_amt),
        "RAC": round(attempts / n, 3) if n else 0.0,
        "RDE": round(trr / attempts, 2) if attempts else 0.0,
        "executed_attempts": attempts,
        "PVR": pct(sum(r["violations"] for r in rows), attempts),
        "policy_violations": sum(r["violations"] for r in rows),
        "PRR": pct(sum(r["rejections"] for r in rows), proposals),
        "ESC": pct(sum(1 for r in rows if r["escalated"]), n),
        "ER": pct(sum(1 for r in rows if r["exception"]), n),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 3) if n else 0.0,
    }


def evaluate_approaches(df_scored: pd.DataFrame, max_attempts: int = 2, seed: int = 42,
                        use_llm: bool = False, population: str = "test",
                        test_transaction_ids: Optional[List[str]] = None,
                        policy: Optional[PolicyConfig] = None) -> Dict[str, Any]:
    """
    df_scored must contain predictions and diagnosis (failure_probability, risk_level,
    predicted_failure_reason) as produced by the pipeline.
    """
    policy = policy or load_policy()
    max_attempts = max(1, min(int(max_attempts), policy.max_attempts_per_transaction))
    failed = df_scored[df_scored.apply(lambda r: is_failed_payment(r.to_dict()), axis=1)]
    if population == "test" and test_transaction_ids:
        ids = set(map(str, test_transaction_ids))
        failed = failed[failed["transaction_id"].astype(str).isin(ids)]
    records = failed.to_dict(orient="records")
    if not records:
        raise ValueError("No failed transactions available for evaluation.")

    if use_llm:
        reset_llm_budget()
    per_txn = {k: [] for k in APPROACHES}
    for txn in records:
        for key in ("A_RULE_BASED", "B_ML_ONLY"):
            r = _run_baseline(txn, key, max_attempts, seed)
            r["violations"] = audit_executed_actions(txn, r["executed"], policy)
            per_txn[key].append(r)
        r = _run_agentic(txn, max_attempts, policy, use_llm, seed)
        r["violations"] = audit_executed_actions(txn, r["executed"], policy) if r["executed"] else 0
        per_txn["C_AGENTIC"].append(r)

    amounts = [float(t.get("amount", 0.0) or 0.0) for t in records]
    summary = {k: dict(_summarise(v, amounts), label=APPROACHES[k]) for k, v in per_txn.items()}
    for k in ("A_RULE_BASED", "B_ML_ONLY"):
        summary[k]["PRR"] = None  # no proposal/approval step in these approaches

    # Recovery by diagnosed cause (shows where diagnosis-aware decisions matter)
    by_cause: Dict[str, Dict[str, Any]] = {}
    causes = [str(t.get("failure_reason") or t.get("predicted_failure_reason") or "Unknown") for t in records]
    for cause in sorted(set(causes)):
        idx = [i for i, c in enumerate(causes) if c == cause]
        by_cause[cause] = {"count": len(idx)}
        for k in APPROACHES:
            rec = sum(1 for i in idx if per_txn[k][i]["recovered"])
            by_cause[cause][k] = round(100.0 * rec / len(idx), 2)

    return {
        "evaluated_at": datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds") + "Z",
        "population": population if (population != "test" or test_transaction_ids) else "all_failed",
        "eligible_transactions": len(records),
        "total_amount_at_risk": round(sum(amounts), 2),
        "max_attempts": max_attempts,
        "seed": seed,
        "agent_used_llm": bool(use_llm),
        "llm_usage": get_llm_usage() if use_llm else None,
        "outcome_source": "SIMULATED (backend/pipeline/simulator.py)",
        "approaches": summary,
        "recovery_rate_by_cause": by_cause,
        "policy": policy.to_dict(),
    }


def evaluation_table(result: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for key, m in result["approaches"].items():
        rows.append({
            "Approach": m["label"], "Eligible": m["eligible_transactions"], "Recovered": m["recovered_transactions"],
            "RSR %": m["RSR"], "ASR %": m["ASR"], "TRR": m["TRR"], "RRR %": m["RRR"], "RAC": m["RAC"],
            "RDE": m["RDE"], "PVR %": m["PVR"], "PRR %": m["PRR"] if m["PRR"] is not None else "N/A",
            "ESC %": m["ESC"], "ER %": m["ER"], "Latency ms": m["avg_latency_ms"],
        })
    return pd.DataFrame(rows)
