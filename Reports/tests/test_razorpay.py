from backend.providers.razorpay_provider import RazorpayTestModeProvider

TXN = {"transaction_id": "TXN_RZP", "amount": 49.5, "failure_reason": "Gateway Timeout"}


class FakeResp:
    def __init__(self, status, payload):
        self.status_code, self._p, self.text = status, payload, str(payload)

    def json(self):
        return self._p


class FakeSession:
    def __init__(self, fail=False):
        self.posts, self.fail = [], fail

    def post(self, url, json=None, timeout=None):
        self.posts.append((url, json))
        if self.fail:
            return FakeResp(500, {"error": "boom"})
        if url.endswith("/orders"):
            return FakeResp(200, {"id": "order_test123", "status": "created"})
        return FakeResp(200, {"id": "plink_test123", "status": "created", "short_url": "https://rzp.io/x"})


def _keys(monkeypatch, key="rzp_test_abc"):
    monkeypatch.setenv("RAZORPAY_KEY_ID", key)
    monkeypatch.setenv("RAZORPAY_KEY_SECRET", "secret")


def test_live_keys_are_refused(monkeypatch):
    _keys(monkeypatch, "rzp_live_abc")
    p = RazorpayTestModeProvider(session=FakeSession())
    res = p.execute_action("RETRY_PAYMENT", TXN)
    assert not p.enabled and "DISABLED" in res["provider"] and p._session.posts == []


def test_retry_creates_test_order(monkeypatch):
    _keys(monkeypatch)
    s = FakeSession()
    res = RazorpayTestModeProvider(session=s).execute_action("RETRY_PAYMENT", TXN)
    assert res["provider_reference"]["id"] == "order_test123"
    assert s.posts[0][1]["amount"] == 4950 and s.posts[0][0].endswith("/orders")
    assert res["outcome_source"] == "SIMULATED"


def test_reauthenticate_creates_payment_link(monkeypatch):
    _keys(monkeypatch)
    s = FakeSession()
    res = RazorpayTestModeProvider(session=s).execute_action("REAUTHENTICATE", TXN)
    assert res["provider_reference"]["type"] == "payment_link"
    assert s.posts[0][0].endswith("/payment_links")


def test_api_error_falls_back_to_simulation(monkeypatch):
    _keys(monkeypatch)
    res = RazorpayTestModeProvider(session=FakeSession(fail=True)).execute_action("RETRY_PAYMENT", TXN)
    assert "API ERROR" in res["provider"] and res["status"] in ("RECOVERED", "NOT_RECOVERED")


def test_call_cap(monkeypatch):
    _keys(monkeypatch)
    monkeypatch.setenv("RAZORPAY_MAX_API_CALLS", "1")
    s = FakeSession()
    p = RazorpayTestModeProvider(session=s)
    p.execute_action("RETRY_PAYMENT", TXN)
    res = p.execute_action("RETRY_PAYMENT", TXN, attempt=2)
    assert len(s.posts) == 1 and "CAP" in res["provider"]
