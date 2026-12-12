import pytest
import os
from backend.providers.factory import get_payment_provider
from backend.providers.simulation import SimulationProvider
from backend.providers.razorpay_provider import RazorpaySandboxProvider

def test_simulation_provider():
    provider = SimulationProvider(seed=42)
    res = provider.execute_action("SWITCH_GATEWAY", {"transaction_id": "TXN_TEST", "failure_reason": "Gateway Timeout", "amount": 100.0})
    assert res["status"] in ["RECOVERED", "NOT_RECOVERED"]
    assert res["provider"] == "SIMULATION"

def test_razorpay_sandbox_fallback_without_credentials(monkeypatch):
    monkeypatch.delenv("RAZORPAY_KEY_ID", raising=False)
    monkeypatch.delenv("RAZORPAY_KEY_SECRET", raising=False)
    
    provider = RazorpaySandboxProvider()
    res = provider.execute_action("RETRY_PAYMENT", {"transaction_id": "TXN_TEST2", "failure_reason": "Gateway Timeout", "amount": 50.0})
    assert "RAZORPAY_TEST" in res["provider"] and "DISABLED" in res["provider"]
    assert res["outcome_source"] == "SIMULATED"
    assert res["status"] in ["RECOVERED", "NOT_RECOVERED"]

def test_provider_factory_default(monkeypatch):
    monkeypatch.delenv("PAYMENT_PROVIDER", raising=False)
    provider = get_payment_provider()
    assert isinstance(provider, SimulationProvider)

def test_provider_factory_razorpay(monkeypatch):
    monkeypatch.setenv("PAYMENT_PROVIDER", "razorpay_sandbox")
    provider = get_payment_provider()
    assert isinstance(provider, RazorpaySandboxProvider)
