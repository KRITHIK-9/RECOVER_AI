"""
Razorpay Test Mode provider.

What it does
------------
* RETRY_PAYMENT / SWITCH_GATEWAY      -> creates a Razorpay *Order* (a fresh checkout for the retry)
* REAUTHENTICATE / REQUEST_NEW_PAYMENT_METHOD -> creates a Razorpay *Payment Link* the customer
  would open to re-authenticate or pay with another method

What it does NOT do
-------------------
* It never uses live keys: only key ids starting with "rzp_test_" are accepted.
* It does not move real money. In Test Mode nobody actually pays, so the *outcome* of the
  recovery attempt is still produced by the simulator and labelled outcome_source=SIMULATED.
  The created test-mode order / payment-link id is stored as provider_reference so the
  integration can be verified in the Razorpay dashboard (Test Mode).

Configuration (.env)
--------------------
PAYMENT_PROVIDER=razorpay_test
RAZORPAY_KEY_ID=rzp_test_xxxxxxxx
RAZORPAY_KEY_SECRET=xxxxxxxx
RAZORPAY_MAX_API_CALLS=25        # cap per process so a batch run does not create thousands of objects
RAZORPAY_CURRENCY=INR
"""
import logging
import os
import uuid
from typing import Dict, Any, Optional

from backend.providers.base import PaymentProvider
from backend.providers.simulation import SimulationProvider

logger = logging.getLogger(__name__)

RAZORPAY_API_BASE = "https://api.razorpay.com/v1"
ORDER_ACTIONS = {"RETRY_PAYMENT", "SWITCH_GATEWAY"}
LINK_ACTIONS = {"REAUTHENTICATE", "REQUEST_NEW_PAYMENT_METHOD"}


class RazorpayTestModeProvider(PaymentProvider):
    name = "RAZORPAY_TEST"

    def __init__(self, seed: int = 42, session=None):
        self.key_id = os.getenv("RAZORPAY_KEY_ID", "").strip()
        self.key_secret = os.getenv("RAZORPAY_KEY_SECRET", "").strip()
        self.currency = os.getenv("RAZORPAY_CURRENCY", "INR").strip() or "INR"
        self.max_calls = int(os.getenv("RAZORPAY_MAX_API_CALLS", "25"))
        self.calls_made = 0
        self.sim = SimulationProvider(seed=seed)
        self._session = session
        self.enabled, self.status_reason = self._check_credentials()
        if not self.enabled:
            logger.info(f"Razorpay Test Mode disabled: {self.status_reason}. Using simulation only.")

    # ------------------------------------------------------------------ helpers
    def _check_credentials(self):
        if not self.key_id or not self.key_secret:
            return False, "RAZORPAY_KEY_ID / RAZORPAY_KEY_SECRET not set"
        if not self.key_id.startswith("rzp_test_"):
            return False, "only Test Mode keys (rzp_test_...) are allowed; live keys are refused"
        return True, "Test Mode keys configured"

    @property
    def session(self):
        if self._session is None:
            import requests
            self._session = requests.Session()
            self._session.auth = (self.key_id, self.key_secret)
        return self._session

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        resp = self.session.post(f"{RAZORPAY_API_BASE}{path}", json=payload, timeout=15)
        if resp.status_code >= 400:
            raise RuntimeError(f"Razorpay API {resp.status_code}: {resp.text[:200]}")
        return resp.json()

    def _get(self, path: str) -> Dict[str, Any]:
        resp = self.session.get(f"{RAZORPAY_API_BASE}{path}", timeout=15)
        if resp.status_code >= 400:
            raise RuntimeError(f"Razorpay API {resp.status_code}: {resp.text[:200]}")
        return resp.json()

    def _create_reference(self, action: str, txn: Dict[str, Any], attempt: int) -> Optional[Dict[str, Any]]:
        txn_id = str(txn.get("transaction_id", "TXN"))
        amount_minor = max(100, int(round(float(txn.get("amount", 1.0) or 1.0) * 100)))
        notes = {"recoverai_transaction": txn_id, "recovery_action": action, "attempt": str(attempt)}
        if action in ORDER_ACTIONS:
            obj = self._post("/orders", {
                "amount": amount_minor, "currency": self.currency,
                "receipt": f"{txn_id}-a{attempt}"[:40], "notes": notes,
            })
            return {"type": "order", "id": obj.get("id"), "status": obj.get("status")}
        if action in LINK_ACTIONS:
            obj = self._post("/payment_links", {
                "amount": amount_minor, "currency": self.currency,
                "description": f"RecoverAI {action.replace('_', ' ').title()} for {txn_id}",
                "reference_id": f"{txn_id}-{attempt}-{uuid.uuid4().hex[:6]}"[:40],
                "notify": {"sms": False, "email": False}, "reminder_enable": False, "notes": notes,
            })
            return {"type": "payment_link", "id": obj.get("id"), "status": obj.get("status"),
                    "short_url": obj.get("short_url")}
        return None

    # ------------------------------------------------------------------ interface
    def execute_action(self, action: str, transaction_data: Dict[str, Any], attempt: int = 1) -> Dict[str, Any]:
        result = self.sim.execute_action(action, transaction_data, attempt)
        result["outcome_source"] = "SIMULATED"

        if not self.enabled:
            result["provider"] = f"{self.name} (DISABLED: {self.status_reason})"
            return result
        if self.calls_made >= self.max_calls:
            result["provider"] = f"{self.name} (API CALL CAP {self.max_calls} REACHED)"
            return result

        try:
            self.calls_made += 1
            ref = self._create_reference(action, transaction_data, attempt)
            result["provider"] = self.name
            result["provider_reference"] = ref
            if ref:
                result["message"] += f" Razorpay Test Mode {ref['type']} {ref['id']} created."
        except Exception as e:
            logger.warning(f"Razorpay Test Mode call failed: {e}")
            result["provider"] = f"{self.name} (API ERROR - simulated only)"
            result["provider_error"] = str(e)[:200]
        return result

    def check_status(self, reference_id: str) -> Dict[str, Any]:
        if not self.enabled:
            return {"provider": self.name, "reference_id": reference_id, "status": "UNAVAILABLE",
                    "reason": self.status_reason}
        path = f"/payment_links/{reference_id}" if reference_id.startswith("plink_") else f"/orders/{reference_id}"
        try:
            obj = self._get(path)
            return {"provider": self.name, "reference_id": reference_id, "status": obj.get("status"),
                    "amount_paid": obj.get("amount_paid")}
        except Exception as e:
            return {"provider": self.name, "reference_id": reference_id, "status": "ERROR", "error": str(e)[:200]}


# Backwards-compatible name used by earlier versions
RazorpaySandboxProvider = RazorpayTestModeProvider
