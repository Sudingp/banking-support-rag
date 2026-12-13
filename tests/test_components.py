"""Unit tests for the rule-based and data-handling parts (run: pytest -q)."""
from src.data_loader import query_template
from src.fraud_model import policy_red_flags
from src.nlp import analyze_sentiment, extract_amount
from src.retriever import chunk_policy
from src.risk import rule_risk, suggest_actions


def test_template_removes_amounts_and_dates():
    a = query_template("I see a transaction of ₹999 I didn't make on 25-Apr-2023")
    b = query_template("I see a transaction of ₹25,000 I didn't make on 01-Jan-2024")
    assert a == b


def test_extract_amount_formats():
    assert extract_amount("₹10,000 was debited") == 10000
    assert extract_amount("Rs 5000 missing") == 5000
    assert extract_amount("no amount here") is None


def test_sentiment_urgent_and_angry():
    assert analyze_sentiment("I see a transaction I didn't make").label == "Urgent"
    assert analyze_sentiment("This is the WORST BANK EVER!!").label == "Angry"
    assert analyze_sentiment("What documents are needed for KYC?").urgency == "Low"


def test_policy_chunks_keep_section_numbers():
    text = "TITLE\n\n1. SCOPE\nApplies to all.\n\n2. RULES (RBI Mandate)\n2.1 Do X.\n"
    chunks = chunk_policy("Test Policy", text)
    assert [c["ref"] for c in chunks] == ["Test Policy §1", "Test Policy §2"]


def test_fraud_rules_follow_policy_thresholds():
    assert rule_risk("someone did a sim swap", "Fraud/Unauthorized", None)[0] == "High"
    assert rule_risk("charge I want to check", "Fraud/Unauthorized", 60_000)[0] == "High"
    assert rule_risk("charge I want to check", "Fraud/Unauthorized", 20_000)[0] == "Medium"
    assert rule_risk("what is the loan interest rate", "Loan", None)[0] == "Low"
    assert rule_risk("I lost my job, can I pause EMIs", "Loan", None)[0] == "High"


def test_transaction_red_flags():
    flags = policy_red_flags({"amount_inr": 75_000, "is_international": "Yes", "hour_of_day": 3,
                              "merchant_category": "Crypto"})
    assert any("₹50,000" in f for f in flags)
    assert any("Cross-border" in f for f in flags)
    assert any("Off-hours" in f for f in flags)
    assert policy_red_flags({"amount_inr": 500, "hour_of_day": 14}) == []


def test_high_risk_fraud_actions_block_card():
    actions = suggest_actions("Fraud/Unauthorized", "High", "High", False)
    assert any("Block" in a for a in actions)
    assert suggest_actions("General", "Low", "Low", True)[0].startswith("Out of scope")
