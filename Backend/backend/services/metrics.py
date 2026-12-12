from typing import Dict, Any, List, Optional

import pandas as pd

ALLOWED_ACTIONS = [
    "RETRY_PAYMENT",
    "SWITCH_GATEWAY",
    "REAUTHENTICATE",
    "REQUEST_NEW_PAYMENT_METHOD",
    "NO_ACTION",
]
EXECUTABLE = ALLOWED_ACTIONS[:4]


def _pct(a: float, b: float) -> float:
    return round(100.0 * a / b, 2) if b else 0.0


def compute_revenue_metrics(df: pd.DataFrame, attempts: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Revenue & recovery KPIs.

    revenue_at_risk                 total amount of FAILED payments
    potentially_recoverable_revenue failed amount where a recovery action was attempted or escalated
    revenue_recovered               sum of recovered amounts
    recovery_rate                   recovered failed payments / failed payments x 100
    strategy_analytics              per action, computed from executed attempts when available
    """
    total = len(df)
    empty = {
        "total_transactions": 0, "successful_transactions": 0, "failed_transactions": 0, "failure_rate": 0.0,
        "revenue_at_risk": 0.0, "potentially_recoverable_revenue": 0.0, "revenue_recovered": 0.0,
        "remaining_revenue_at_risk": 0.0, "recovery_rate": 0.0, "revenue_recovery_rate": 0.0,
        "escalated_transactions": 0, "escalated_amount": 0.0, "total_attempts": 0, "policy_rejections": 0,
        "risk_distribution": {"LOW": 0, "MEDIUM": 0, "HIGH": 0}, "recovery_actions": {},
        "strategy_analytics": {}, "outcome_distribution": {},
    }
    if total == 0:
        return empty

    status_col = "payment_status" if "payment_status" in df.columns else "predicted_status"
    failed_mask = df[status_col].astype(str).str.lower().isin(["failed", "fail", "0", "false"])
    amount = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0) if "amount" in df.columns else pd.Series(0.0, index=df.index)
    rec_status = df["recovery_status"].astype(str) if "recovery_status" in df.columns else pd.Series("NOT_RECOVERED", index=df.index)
    recovered_amt = pd.to_numeric(df.get("recovered_amount", pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0)

    failed_count = int(failed_mask.sum())
    revenue_at_risk = float(amount[failed_mask].sum())
    attempts_col = pd.to_numeric(df.get("number_of_attempts", pd.Series(0, index=df.index)), errors="coerce").fillna(0)
    acted = failed_mask & ((attempts_col > 0) | (rec_status == "ESCALATED"))
    potentially_recoverable = float(amount[acted].sum())
    revenue_recovered = float(recovered_amt.sum())
    recovered_txns = int((rec_status == "RECOVERED").sum())
    escalated_mask = rec_status == "ESCALATED"

    risk_dist = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
    if "risk_level" in df.columns:
        for k, v in df["risk_level"].astype(str).str.upper().value_counts().items():
            if k in risk_dist:
                risk_dist[k] = int(v)

    action_dist = {a: 0 for a in ALLOWED_ACTIONS}
    if "recommended_action" in df.columns:
        for k, v in df.loc[failed_mask, "recommended_action"].astype(str).value_counts().items():
            action_dist[k] = int(v)

    strategy: Dict[str, Dict[str, Any]] = {}
    if attempts:
        att = pd.DataFrame(attempts)
        for act in EXECUTABLE:
            sub = att[att["action"] == act] if len(att) else att
            n = int(len(sub))
            ok = int((sub["result_status"] == "RECOVERED").sum()) if n else 0
            strategy[act] = {"attempts": n, "successful_recoveries": ok, "recovery_rate": _pct(ok, n),
                             "revenue_recovered": round(float(sub["recovered_amount"].sum()) if n else 0.0, 2)}
    else:
        act_col = df.get("recommended_action", pd.Series("NO_ACTION", index=df.index)).astype(str)
        for act in EXECUTABLE:
            m = failed_mask & (act_col == act)
            n = int(m.sum())
            ok = int(((rec_status == "RECOVERED") & m).sum())
            strategy[act] = {"attempts": n, "successful_recoveries": ok, "recovery_rate": _pct(ok, n),
                             "revenue_recovered": round(float(recovered_amt[m].sum()), 2)}

    return {
        "total_transactions": total,
        "successful_transactions": total - failed_count,
        "failed_transactions": failed_count,
        "failure_rate": _pct(failed_count, total),
        "revenue_at_risk": round(revenue_at_risk, 2),
        "potentially_recoverable_revenue": round(potentially_recoverable, 2),
        "revenue_recovered": round(revenue_recovered, 2),
        "remaining_revenue_at_risk": round(max(0.0, revenue_at_risk - revenue_recovered), 2),
        "recovered_transactions": recovered_txns,
        "recovery_rate": _pct(recovered_txns, failed_count),
        "revenue_recovery_rate": _pct(revenue_recovered, revenue_at_risk),
        "escalated_transactions": int(escalated_mask.sum()),
        "escalated_amount": round(float(amount[escalated_mask].sum()), 2),
        "total_attempts": int(attempts_col.sum()),
        "policy_rejections": int(pd.to_numeric(df.get("policy_rejections", pd.Series(0, index=df.index)), errors="coerce").fillna(0).sum()),
        "risk_distribution": risk_dist,
        "recovery_actions": action_dist,
        "strategy_analytics": strategy,
        "outcome_distribution": {str(k): int(v) for k, v in rec_status[failed_mask].value_counts().items()},
    }
