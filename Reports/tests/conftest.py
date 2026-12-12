"""
Test configuration: every test session uses a throw-away database and model folder, so
running the tests never touches your real recoverai.db or trained model.
"""
import os
import sys
import tempfile

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

_TMP = tempfile.mkdtemp(prefix="recoverai_tests_")
os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(_TMP, 'test.db')}"
os.environ["RECOVERAI_MODEL_DIR"] = os.path.join(_TMP, "models")
os.environ["LLM_API_KEY"] = ""          # tests never call the real Gemini API
os.environ["GEMINI_API_KEY"] = ""
os.environ["PAYMENT_PROVIDER"] = "simulation"
os.environ["RECOVERAI_UPLOAD_DIR"] = os.path.join(_TMP, "uploads")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from backend.database.database import init_db  # noqa: E402

init_db()

SAMPLE_CSV = os.path.join(root_dir, "data", "recoverai_payment_transactions_20000.csv")


@pytest.fixture(scope="session")
def small_df():
    df = pd.read_csv(SAMPLE_CSV)
    return df.sample(n=4000, random_state=7).reset_index(drop=True)


@pytest.fixture(scope="session")
def trained_report(small_df):
    from backend.pipeline.model_training import train_models
    return train_models(small_df)


@pytest.fixture(autouse=True)
def _fresh_policy(monkeypatch, tmp_path):
    """Each test starts from the default policy and never writes to config/policy.json."""
    from backend.policy import policy_engine
    policy_engine.reset_policy_cache()
    monkeypatch.setattr(policy_engine, "DEFAULT_POLICY_PATH", str(tmp_path / "policy.json"))
    yield
    policy_engine.reset_policy_cache()
