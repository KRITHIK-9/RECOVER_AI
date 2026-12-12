import os
from backend.providers.base import PaymentProvider
from backend.providers.simulation import SimulationProvider
from backend.providers.razorpay_provider import RazorpayTestModeProvider

_CACHE = {}


def get_payment_provider() -> PaymentProvider:
    """
    PAYMENT_PROVIDER=simulation      (default) offline probabilistic simulator
    PAYMENT_PROVIDER=razorpay_test   Razorpay Test Mode (rzp_test_ keys only); outcome still simulated
    """
    name = os.getenv("PAYMENT_PROVIDER", "simulation").lower().strip()
    if name in ("razorpay_sandbox", "razorpay", "razorpay_test"):
        name = "razorpay_test"
    else:
        name = "simulation"
    seed = int(os.getenv("SIMULATION_SEED", "42"))
    key = (name, seed, os.getenv("RAZORPAY_KEY_ID", ""))
    if key not in _CACHE:
        _CACHE[key] = RazorpayTestModeProvider(seed=seed) if name == "razorpay_test" else SimulationProvider(seed=seed)
    return _CACHE[key]


def reset_provider_cache() -> None:
    _CACHE.clear()
