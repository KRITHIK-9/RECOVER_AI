"""
Deterministic rule engine.

Used (1) as the fallback decision-maker when Gemini is unavailable or its output is
invalid, and (2) as the safe default when every agent proposal is rejected by the
policy engine. It is cause-aware and policy-aware.
"""
from typing import Dict, Any, List, Optional

ALLOWED_RECOVERY_ACTIONS = [
    "RETRY_PAYMENT",
    "SWITCH_GATEWAY",
    "REAUTHENTICATE",
    "REQUEST_NEW_PAYMENT_METHOD",
    "NO_ACTION",
    "ESCALATE_TO_HUMAN",
]

# Preferred order of actions for each diagnosed cause
CAUSE_PLAYBOOK = {
    "Gateway Timeout": ["RETRY_PAYMENT", "SWITCH_GATEWAY", "REQUEST_NEW_PAYMENT_METHOD"],
    "Server Error": ["RETRY_PAYMENT", "SWITCH_GATEWAY", "REQUEST_NEW_PAYMENT_METHOD"],
    "Authentication Failed": ["REAUTHENTICATE", "REQUEST_NEW_PAYMENT_METHOD"],
    "Insufficient Funds": ["REQUEST_NEW_PAYMENT_METHOD"],
}
DEFAULT_PLAYBOOK = ["RETRY_PAYMENT", "SWITCH_GATEWAY", "REQUEST_NEW_PAYMENT_METHOD"]

REASONS = {
    "RETRY_PAYMENT": "Transient {cause}; a scheduled retry is likely to succeed.",
    "SWITCH_GATEWAY": "{cause} persists on the current gateway; routing to a backup gateway.",
    "REAUTHENTICATE": "3-D Secure / OTP authentication failed; asking the customer to re-authenticate.",
    "REQUEST_NEW_PAYMENT_METHOD": "{cause}: the current instrument is unlikely to succeed; requesting a new payment method.",
}

EXPECTED = {
    ("SWITCH_GATEWAY", "Gateway Timeout"): "HIGH",
    ("SWITCH_GATEWAY", "Server Error"): "HIGH",
    ("RETRY_PAYMENT", "Gateway Timeout"): "MEDIUM",
    ("RETRY_PAYMENT", "Server Error"): "MEDIUM",
    ("REAUTHENTICATE", "Authentication Failed"): "MEDIUM",
    ("REQUEST_NEW_PAYMENT_METHOD", "Insufficient Funds"): "LOW",
}


def _is_failed(txn: Dict[str, Any]) -> bool:
    return str(txn.get("payment_status", "")).strip().lower() in ("failed", "fail", "false", "0")


def _cause(txn: Dict[str, Any]) -> str:
    reason = str(txn.get("failure_reason") or "").strip()
    if reason in ("", "None", "nan"):
        reason = str(txn.get("predicted_failure_reason") or "Unknown").strip()
    return reason or "Unknown"


def candidate_actions(txn: Dict[str, Any]) -> List[str]:
    cause = _cause(txn)
    playbook = list(CAUSE_PLAYBOOK.get(cause, DEFAULT_PLAYBOOK))
    try:
        retries = int(float(txn.get("retry_count", 0) or 0))
    except (TypeError, ValueError):
        retries = 0
    # After repeated retries, prefer switching gateway first
    if retries >= 2 and "RETRY_PAYMENT" in playbook and "SWITCH_GATEWAY" in playbook:
        playbook.remove("SWITCH_GATEWAY")
        playbook.insert(0, "SWITCH_GATEWAY")
    return playbook


def recommend_recovery_action(txn_data: Dict[str, Any], history: Optional[List[Dict[str, Any]]] = None,
                              policy=None) -> Dict[str, Any]:
    """
    Choose the first playbook action that has not already failed and that the policy
    engine approves. Returns NO_ACTION for non-failed payments.
    """
    from backend.policy.policy_engine import evaluate_action, APPROVED, ESCALATED

    history = history or []
    risk_level = str(txn_data.get("risk_level", "LOW")).upper()

    if not _is_failed(txn_data):
        note = " Flagged for monitoring (elevated predicted risk)." if risk_level in ("MEDIUM", "HIGH") else ""
        return {
            "recommended_action": "NO_ACTION",
            "priority": "LOW",
            "reason": "Payment completed successfully. No recovery intervention required." + note,
            "expected_recovery": "NONE",
        }

    cause = _cause(txn_data)
    failed_before = {str(h.get("action")).upper() for h in history if h.get("result_status") != "RECOVERED"}
    priority = "HIGH" if risk_level == "HIGH" or cause in ("Authentication Failed", "Server Error") else "MEDIUM"

    escalation_candidate = None
    for action in candidate_actions(txn_data):
        if action in failed_before and action != "RETRY_PAYMENT":
            continue
        decision = evaluate_action(action, txn_data, history, policy)
        if decision.verdict == APPROVED:
            return {
                "recommended_action": action,
                "priority": priority,
                "reason": REASONS[action].format(cause=cause),
                "expected_recovery": EXPECTED.get((action, cause), "MEDIUM"),
            }
        if decision.verdict == ESCALATED and escalation_candidate is None:
            escalation_candidate = action

    if escalation_candidate:
        return {
            "recommended_action": escalation_candidate,
            "priority": "HIGH",
            "reason": REASONS[escalation_candidate].format(cause=cause) + " (requires human approval)",
            "expected_recovery": EXPECTED.get((escalation_candidate, cause), "MEDIUM"),
        }

    return {
        "recommended_action": "NO_ACTION",
        "priority": "LOW",
        "reason": f"No further policy-compliant action available for '{cause}'. Stopping recovery.",
        "expected_recovery": "NONE",
    }
