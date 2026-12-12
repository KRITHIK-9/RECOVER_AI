import pytest
from backend.tools.recovery_tools import execute_recovery_tool, retry_payment, switch_gateway, reauthenticate

def test_execute_recovery_tool_retry():
    res = retry_payment("TXN_T1", {"amount": 100.0, "failure_reason": "Gateway Timeout"})
    assert res["action_executed"] == "RETRY_PAYMENT"
    assert "status" in res

def test_execute_recovery_tool_switch_gateway():
    res = switch_gateway("TXN_T2", {"amount": 200.0, "failure_reason": "Gateway Timeout"})
    assert res["action_executed"] == "SWITCH_GATEWAY"

def test_execute_recovery_tool_invalid_action():
    with pytest.raises(ValueError):
        execute_recovery_tool("INVALID_ACTION_NAME", "TXN_ERR", {})
