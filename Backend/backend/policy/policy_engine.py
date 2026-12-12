"""
Deterministic Policy Enforcement Layer.

The LLM agent (or the rule fallback) only *proposes* recovery actions. Every proposal
is checked here, in plain code with no LLM involvement, before anything is executed.

Verdicts
--------
APPROVED   - the action may be executed by the payment provider.
REJECTED   - the action breaks a rule; the agent must propose something else.
ESCALATED  - the case needs a human decision (e.g. amount above the auto-recovery limit).

Rules (ids are logged with every decision)
------------------------------------------
P1_NOT_FAILED          Only failed payments can be recovered.
P2_MAX_ATTEMPTS        Total executed attempts per transaction <= max_attempts_per_transaction.
P3_RETRY_CAP           RETRY_PAYMENT executions per transaction <= max_retry_payment_per_transaction
                       (mirrors card-network re-attempt limits).
P4_RECOVERY_WINDOW     Cumulative scheduled delay of all attempts <= recovery_window_hours.
P5_AMOUNT_LIMIT        Amounts above auto_recovery_amount_limit need human approval (ESCALATED).
P6_ACTION_ELIGIBILITY  The action must be eligible for the diagnosed failure cause
                       (e.g. no blind retry for Insufficient Funds).
P7_NO_REPEAT_FAILED    An action that already failed for this transaction is not repeated
                       (RETRY_PAYMENT is governed by P3 instead).
P8_UNKNOWN_ACTION      Only actions from the controlled toolset are allowed.
"""
import json
import os
import threading
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional

CONTROLLED_ACTIONS = [
    "RETRY_PAYMENT",
    "SWITCH_GATEWAY",
    "REAUTHENTICATE",
    "REQUEST_NEW_PAYMENT_METHOD",
    "NO_ACTION",
    "ESCALATE_TO_HUMAN",
]
EXECUTABLE_ACTIONS = ["RETRY_PAYMENT", "SWITCH_GATEWAY", "REAUTHENTICATE", "REQUEST_NEW_PAYMENT_METHOD"]

APPROVED = "APPROVED"
REJECTED = "REJECTED"
ESCALATED = "ESCALATED"

DEFAULT_POLICY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "config", "policy.json"
)


def _default_ineligible() -> Dict[str, List[str]]:
    # action -> failure causes for which the action is NOT allowed
    return {
        "RETRY_PAYMENT": ["Insufficient Funds", "Authentication Failed"],
        "SWITCH_GATEWAY": ["Insufficient Funds"],
        "REAUTHENTICATE": ["Insufficient Funds", "Gateway Timeout", "Server Error"],
        "REQUEST_NEW_PAYMENT_METHOD": [],
    }


def _default_delays() -> Dict[str, float]:
    # Scheduled wait before an action is executed (hours)
    return {
        "RETRY_PAYMENT": 1.0,
        "SWITCH_GATEWAY": 0.0,
        "REAUTHENTICATE": 0.25,
        "REQUEST_NEW_PAYMENT_METHOD": 24.0,
    }


@dataclass
class PolicyConfig:
    max_attempts_per_transaction: int = 3
    max_retry_payment_per_transaction: int = 2
    recovery_window_hours: float = 72.0
    auto_recovery_amount_limit: float = 1000.0
    block_repeat_failed_actions: bool = True
    ineligible_actions_by_cause: Dict[str, List[str]] = field(default_factory=_default_ineligible)
    action_delay_hours: Dict[str, float] = field(default_factory=_default_delays)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PolicyConfig":
        base = cls()
        for key, value in (data or {}).items():
            if hasattr(base, key):
                setattr(base, key, value)
        base.validate()
        return base

    def validate(self) -> None:
        if int(self.max_attempts_per_transaction) < 1:
            raise ValueError("max_attempts_per_transaction must be >= 1")
        if int(self.max_retry_payment_per_transaction) < 0:
            raise ValueError("max_retry_payment_per_transaction must be >= 0")
        if float(self.recovery_window_hours) <= 0:
            raise ValueError("recovery_window_hours must be > 0")
        if float(self.auto_recovery_amount_limit) <= 0:
            raise ValueError("auto_recovery_amount_limit must be > 0")
        self.max_attempts_per_transaction = int(self.max_attempts_per_transaction)
        self.max_retry_payment_per_transaction = int(self.max_retry_payment_per_transaction)
        self.recovery_window_hours = float(self.recovery_window_hours)
        self.auto_recovery_amount_limit = float(self.auto_recovery_amount_limit)


@dataclass
class PolicyDecision:
    verdict: str
    action: str
    rules_violated: List[str]
    reason: str

    @property
    def approved(self) -> bool:
        return self.verdict == APPROVED

    def to_dict(self) -> Dict[str, Any]:
        return {"verdict": self.verdict, "action": self.action,
                "rules_violated": list(self.rules_violated), "reason": self.reason}


_LOCK = threading.Lock()
_ACTIVE_POLICY: Optional[PolicyConfig] = None


def load_policy(path: Optional[str] = None) -> PolicyConfig:
    global _ACTIVE_POLICY
    path = path or DEFAULT_POLICY_PATH
    with _LOCK:
        if _ACTIVE_POLICY is not None:
            return _ACTIVE_POLICY
        cfg = PolicyConfig()
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    cfg = PolicyConfig.from_dict(json.load(fh))
            except Exception:
                cfg = PolicyConfig()
        _ACTIVE_POLICY = cfg
        return cfg


def save_policy(cfg: PolicyConfig, path: Optional[str] = None) -> PolicyConfig:
    global _ACTIVE_POLICY
    path = path or DEFAULT_POLICY_PATH
    cfg.validate()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, indent=2)
    with _LOCK:
        _ACTIVE_POLICY = cfg
    return cfg


def reset_policy_cache() -> None:
    global _ACTIVE_POLICY
    with _LOCK:
        _ACTIVE_POLICY = None


def _is_failed(txn: Dict[str, Any]) -> bool:
    status = str(txn.get("payment_status", "")).strip().lower()
    return status in ("failed", "fail", "false", "0")


def _cause(txn: Dict[str, Any]) -> str:
    reason = str(txn.get("failure_reason") or "").strip()
    if reason in ("", "None", "nan"):
        reason = str(txn.get("predicted_failure_reason") or "Unknown").strip()
    return reason or "Unknown"


def eligible_actions(txn: Dict[str, Any], policy: Optional[PolicyConfig] = None) -> List[str]:
    """Executable actions allowed for this transaction's failure cause (rule P6)."""
    policy = policy or load_policy()
    cause = _cause(txn)
    return [a for a in EXECUTABLE_ACTIONS
            if cause not in policy.ineligible_actions_by_cause.get(a, [])]


def evaluate_action(action: str, txn: Dict[str, Any], history: Optional[List[Dict[str, Any]]] = None,
                    policy: Optional[PolicyConfig] = None, human_approved: bool = False) -> PolicyDecision:
    """
    Deterministically check a proposed action.

    history: executed attempts so far, each with at least {"action", "result_status"}.
    human_approved: set when a human reviewer approved an escalated case (skips P5 only).
    """
    policy = policy or load_policy()
    history = history or []
    action = str(action or "").upper().strip()
    violated: List[str] = []

    if action not in CONTROLLED_ACTIONS:
        return PolicyDecision(REJECTED, action, ["P8_UNKNOWN_ACTION"],
                              f"'{action}' is not part of the controlled toolset.")

    if action == "NO_ACTION":
        return PolicyDecision(APPROVED, action, [], "No action requested.")

    if action == "ESCALATE_TO_HUMAN":
        return PolicyDecision(ESCALATED, action, [], "Agent requested human review.")

    if not _is_failed(txn):
        return PolicyDecision(REJECTED, action, ["P1_NOT_FAILED"],
                              "Payment did not fail, so no recovery action may be executed.")

    executed = [h for h in history if str(h.get("action", "")).upper() in EXECUTABLE_ACTIONS]

    if len(executed) >= policy.max_attempts_per_transaction:
        violated.append("P2_MAX_ATTEMPTS")

    if action == "RETRY_PAYMENT":
        retries = sum(1 for h in executed if str(h.get("action")).upper() == "RETRY_PAYMENT")
        if retries >= policy.max_retry_payment_per_transaction:
            violated.append("P3_RETRY_CAP")

    elapsed = sum(float(policy.action_delay_hours.get(str(h.get("action")).upper(), 0.0)) for h in executed)
    if elapsed + float(policy.action_delay_hours.get(action, 0.0)) > policy.recovery_window_hours:
        violated.append("P4_RECOVERY_WINDOW")

    cause = _cause(txn)
    if cause in policy.ineligible_actions_by_cause.get(action, []):
        violated.append("P6_ACTION_ELIGIBILITY")

    if policy.block_repeat_failed_actions and action != "RETRY_PAYMENT":
        if any(str(h.get("action")).upper() == action and h.get("result_status") != "RECOVERED" for h in executed):
            violated.append("P7_NO_REPEAT_FAILED")

    if violated:
        return PolicyDecision(REJECTED, action, violated, _explain(violated, action, cause, policy))

    try:
        amount = float(txn.get("amount", 0.0) or 0.0)
    except (TypeError, ValueError):
        amount = 0.0
    if amount > policy.auto_recovery_amount_limit and not human_approved:
        return PolicyDecision(ESCALATED, action, ["P5_AMOUNT_LIMIT"],
                              f"Amount {amount:,.2f} exceeds the auto-recovery limit of "
                              f"{policy.auto_recovery_amount_limit:,.2f}; human approval required.")

    return PolicyDecision(APPROVED, action, [], "All policy checks passed.")


def _explain(violated: List[str], action: str, cause: str, policy: PolicyConfig) -> str:
    text = {
        "P2_MAX_ATTEMPTS": f"attempt limit of {policy.max_attempts_per_transaction} reached",
        "P3_RETRY_CAP": f"RETRY_PAYMENT cap of {policy.max_retry_payment_per_transaction} reached",
        "P4_RECOVERY_WINDOW": f"would exceed the {policy.recovery_window_hours:g}h recovery window",
        "P6_ACTION_ELIGIBILITY": f"{action} is not eligible for '{cause}'",
        "P7_NO_REPEAT_FAILED": f"{action} already failed for this transaction",
    }
    return "Rejected: " + "; ".join(text.get(v, v) for v in violated) + "."


def audit_executed_actions(txn: Dict[str, Any], executed_actions: List[str],
                           policy: Optional[PolicyConfig] = None) -> int:
    """
    Post-hoc audit used for baselines that run without the policy gate.
    Returns how many executed actions would have been rejected or required human approval.
    """
    policy = policy or load_policy()
    history: List[Dict[str, Any]] = []
    violations = 0
    for act in executed_actions:
        decision = evaluate_action(act, txn, history, policy)
        if decision.verdict != APPROVED:
            violations += 1
        history.append({"action": act, "result_status": "NOT_RECOVERED"})
    return violations
