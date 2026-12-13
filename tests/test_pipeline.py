"""End-to-end checks; skipped until `python train.py` has built the artifacts."""
import pytest

from src import config

pytestmark = pytest.mark.skipif(not config.INDEX_PATH.exists(), reason="run train.py first")


@pytest.fixture(scope="module")
def assistant():
    from src.pipeline import SupportAssistant
    return SupportAssistant()


def test_fraud_query_is_high_risk_with_block_action(assistant):
    out = assistant.handle("I see a transaction of ₹10,000 I didn't make")
    assert out["intent"] == "Fraud/Unauthorized"
    assert out["risk"]["level"] == "High"
    assert any("Block" in a for a in out["actions"])
    assert out["contexts"], "retrieval returned nothing"


def test_out_of_scope_query_is_handed_off(assistant):
    out = assistant.handle("what is the weather today")
    assert out["generation_mode"] == "handoff"


def test_answer_never_asks_for_otp(assistant):
    out = assistant.handle("I received an OTP but never requested it")
    assert "share your otp" not in out["answer"].lower().replace("never share your otp", "")
