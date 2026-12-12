"""
Controlled toolset. The agent can only act through these functions, and the agent loop
only calls them for actions the policy engine has APPROVED.
"""
from typing import Dict, Any
from backend.providers.factory import get_payment_provider


def _run(action: str, context: Dict[str, Any], attempt: int) -> Dict[str, Any]:
    return get_payment_provider().execute_action(action, context, attempt=attempt)


def retry_payment(transaction_id: str, context: Dict[str, Any], attempt: int = 1) -> Dict[str, Any]:
    return _run("RETRY_PAYMENT", context, attempt)


def switch_gateway(transaction_id: str, context: Dict[str, Any], attempt: int = 1) -> Dict[str, Any]:
    return _run("SWITCH_GATEWAY", context, attempt)


def reauthenticate(transaction_id: str, context: Dict[str, Any], attempt: int = 1) -> Dict[str, Any]:
    return _run("REAUTHENTICATE", context, attempt)


def request_new_payment_method(transaction_id: str, context: Dict[str, Any], attempt: int = 1) -> Dict[str, Any]:
    return _run("REQUEST_NEW_PAYMENT_METHOD", context, attempt)


def _no_action(transaction_id: str, context: Dict[str, Any], attempt: int = 1) -> Dict[str, Any]:
    return {"provider": "NONE", "transaction_id": transaction_id, "action_executed": "NO_ACTION",
            "attempt": attempt, "status": "NOT_RECOVERED", "recovered_amount": 0.0, "probability": 0.0,
            "message": "No recovery action executed."}


def check_transaction_status(transaction_id: str) -> Dict[str, Any]:
    return get_payment_provider().check_status(transaction_id)


TOOL_REGISTRY = {
    "RETRY_PAYMENT": retry_payment,
    "SWITCH_GATEWAY": switch_gateway,
    "REAUTHENTICATE": reauthenticate,
    "REQUEST_NEW_PAYMENT_METHOD": request_new_payment_method,
    "NO_ACTION": _no_action,
}


def execute_recovery_tool(action: str, transaction_id: str, context: Dict[str, Any], attempt: int = 1) -> Dict[str, Any]:
    func = TOOL_REGISTRY.get(action)
    if not func:
        raise ValueError(f"Unsupported recovery action tool: '{action}'")
    return func(transaction_id, context, attempt)
