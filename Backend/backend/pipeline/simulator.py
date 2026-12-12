"""
Probabilistic recovery-outcome simulator.

The simulator is the "environment" the recovery agent acts on when no live payment
API is used. It is deliberately independent of the ML classifier, so approaches that
use the classifier are not scored against their own predictions.

Key properties
--------------
* Cause-aware: an action that matches the failure cause (e.g. SWITCH_GATEWAY for a
  gateway timeout) has a much higher success chance than a mismatched one
  (e.g. RETRY_PAYMENT for insufficient funds).
* Context-aware: weak networks, many prior retries and later attempts reduce success.
* Reproducible and fair: every draw is derived from a hash of
  (seed, transaction_id, attempt, action). Two approaches that take the same action on
  the same transaction at the same attempt get the same outcome ("common random
  numbers"), so comparisons between approaches are not driven by luck.

Earlier versions re-seeded NumPy's global RNG with the same value for every
transaction, which made nearly every attempt succeed. That bug is fixed here.
"""
import hashlib
from typing import Dict, Any

import pandas as pd

# Success probability of (action, failure cause) on a first attempt.
BASE_RECOVERY_PROBABILITIES = {
    # Gateway timeout: transient, best fixed by routing around the gateway
    ("SWITCH_GATEWAY", "Gateway Timeout"): 0.80,
    ("RETRY_PAYMENT", "Gateway Timeout"): 0.55,
    ("REAUTHENTICATE", "Gateway Timeout"): 0.15,
    ("REQUEST_NEW_PAYMENT_METHOD", "Gateway Timeout"): 0.30,
    # Server error: often transient
    ("RETRY_PAYMENT", "Server Error"): 0.50,
    ("SWITCH_GATEWAY", "Server Error"): 0.72,
    ("REAUTHENTICATE", "Server Error"): 0.12,
    ("REQUEST_NEW_PAYMENT_METHOD", "Server Error"): 0.28,
    # Authentication failure: the customer must re-authenticate
    ("REAUTHENTICATE", "Authentication Failed"): 0.62,
    ("RETRY_PAYMENT", "Authentication Failed"): 0.08,
    ("SWITCH_GATEWAY", "Authentication Failed"): 0.12,
    ("REQUEST_NEW_PAYMENT_METHOD", "Authentication Failed"): 0.35,
    # Insufficient funds: only a different funding source helps
    ("REQUEST_NEW_PAYMENT_METHOD", "Insufficient Funds"): 0.40,
    ("RETRY_PAYMENT", "Insufficient Funds"): 0.04,
    ("SWITCH_GATEWAY", "Insufficient Funds"): 0.03,
    ("REAUTHENTICATE", "Insufficient Funds"): 0.03,
}

DEFAULT_ACTION_PROBS = {
    "SWITCH_GATEWAY": 0.45,
    "RETRY_PAYMENT": 0.35,
    "REAUTHENTICATE": 0.25,
    "REQUEST_NEW_PAYMENT_METHOD": 0.30,
    "NO_ACTION": 0.0,
    "ESCALATE_TO_HUMAN": 0.0,
}

NIGHT_HOURS = {22, 23, 0, 1, 2, 3, 4, 5}


def _uniform_draw(seed: int, txn_id: str, attempt: int, action: str) -> float:
    """Deterministic U(0,1) draw for one (transaction, attempt, action)."""
    key = f"{seed}|{txn_id}|{attempt}|{action}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "big") / float(2 ** 64)


def recovery_probability(txn_data: Dict[str, Any], action: str, attempt: int = 1) -> float:
    """Probability that `action` recovers this failed transaction on `attempt`."""
    action = str(action).upper()
    if action in ("NO_ACTION", "ESCALATE_TO_HUMAN"):
        return 0.0

    reason = str(txn_data.get("failure_reason") or txn_data.get("predicted_failure_reason") or "None").strip()
    if reason in ("None", "nan", ""):
        reason = str(txn_data.get("predicted_failure_reason") or "None").strip()

    prob = BASE_RECOVERY_PROBABILITIES.get((action, reason), DEFAULT_ACTION_PROBS.get(action, 0.30))

    try:
        retry_count = int(float(txn_data.get("retry_count", 0) or 0))
    except (TypeError, ValueError):
        retry_count = 0
    network = str(txn_data.get("network_type", "")).upper()
    try:
        hour = int(float(txn_data.get("transaction_hour", 12)))
    except (TypeError, ValueError):
        hour = 12

    if retry_count >= 3:
        prob -= 0.15
    elif retry_count == 2:
        prob -= 0.05
    if network == "3G":
        prob -= 0.10
    elif network in ("5G", "WI-FI"):
        prob += 0.05
    if action == "RETRY_PAYMENT" and hour in NIGHT_HOURS:
        prob -= 0.05  # bank maintenance windows

    # Each additional attempt is less likely to succeed (customer fatigue, issuer limits)
    prob -= 0.08 * max(0, attempt - 1)

    return round(max(0.02, min(0.95, prob)), 4)


def simulate_recovery_outcome(txn_data: Dict[str, Any], seed: int = 42, attempt: int = 1) -> Dict[str, Any]:
    action = str(txn_data.get("recommended_action", "NO_ACTION")).upper()
    amount = float(txn_data.get("amount", 0.0) or 0.0)
    txn_id = str(txn_data.get("transaction_id", "UNKNOWN"))

    if action in ("NO_ACTION", "ESCALATE_TO_HUMAN"):
        return {
            "recovery_status": "NOT_RECOVERED",
            "recovered_amount": 0.0,
            "recovery_probability": 0.0,
            "simulation_note": "No recovery action executed.",
        }

    prob = recovery_probability(txn_data, action, attempt)
    draw = _uniform_draw(seed if seed is not None else 42, txn_id, attempt, action)
    is_recovered = draw < prob

    return {
        "recovery_status": "RECOVERED" if is_recovered else "NOT_RECOVERED",
        "recovered_amount": round(amount, 2) if is_recovered else 0.0,
        "recovery_probability": prob,
        "simulation_note": f"SIMULATED outcome (p={prob:.2f}).",
    }


def simulate_batch_recoveries(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    df_out = df.copy()
    results = [simulate_recovery_outcome(row.to_dict(), seed=seed, attempt=1) for _, row in df_out.iterrows()]
    df_out["recovery_status"] = [r["recovery_status"] for r in results]
    df_out["recovered_amount"] = [r["recovered_amount"] for r in results]
    df_out["recovery_probability"] = [r["recovery_probability"] for r in results]
    return df_out
