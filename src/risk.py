"""Risk classification and the action layer.

Risk = text model (learned from past tickets) + policy rules that can only
raise the level. Rules come from Fraud Handling Policy §5 and §6.
"""
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src import config

RISK_MODEL_PATH = config.ARTIFACTS_DIR / "risk_model.joblib"
LEVELS = ["Low", "Medium", "High"]

# Phrases that the fraud policy treats as High risk regardless of amount.
HIGH_RISK_PHRASES = [
    "sim swap", "sim card stopped", "phishing", "shared my otp", "shared otp",
    "gave my otp", "account takeover", "hacked", "password changed",
    "multiple transactions", "multiple small transactions", "international transaction",
    "without my consent", "without my knowledge", "didn't make", "did not make",
    "not done by me", "stolen", "lost my card", "never requested",
]


# Loan hardship → restructuring desk (QA pairs rate this High).
LOAN_HARDSHIP_PHRASES = ["lost my job", "job loss", "restructur", "pause my", "pause emi",
                         "can't pay", "cannot pay", "unable to pay", "moratorium", "medical emergency"]


def build_risk_pipeline() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])
    return Pipeline([("features", features),
                     ("clf", LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced"))])


def _max(a: str, b: str) -> str:
    return LEVELS[max(LEVELS.index(a), LEVELS.index(b))]


def rule_risk(text: str, intent: str, amount: float | None,
              txn_fraud_prob: float | None = None, txn_flags: list | None = None) -> tuple[str, list]:
    """Policy-based minimum risk level and the reasons for it."""
    t, level, reasons = text.lower(), "Low", []
    hits = [p for p in HIGH_RISK_PHRASES if p in t]
    if intent == "Fraud/Unauthorized" and hits:
        level = "High"
        reasons.append(f"Fraud indicator in query: '{hits[0]}' (Fraud Policy §5)")
    hardship = [p for p in LOAN_HARDSHIP_PHRASES if p in t]
    if intent == "Loan" and hardship:
        level = "High"
        reasons.append(f"Financial hardship ('{hardship[0]}') — needs loan restructuring desk")
    if amount is not None and intent == "Fraud/Unauthorized":
        if amount > 50_000:
            level = "High"
            reasons.append("Disputed amount > ₹50,000 (Fraud Policy §5)")
        elif amount >= 10_000:
            level = _max(level, "Medium")
            reasons.append("Disputed amount ₹10,000–₹50,000 (Fraud Policy §5)")
    if txn_fraud_prob is not None and txn_fraud_prob >= 0.7:
        level = "High"
        reasons.append(f"Linked transaction fraud probability {txn_fraud_prob:.0%}")
    if txn_flags and any("High risk" in f for f in txn_flags):
        level = "High"
        reasons.append("Linked transaction has a §5 high-risk flag")
    return level, reasons


class RiskClassifier:
    def __init__(self, pipeline=None):
        self.pipeline = pipeline

    def fit(self, texts, labels):
        self.pipeline = build_risk_pipeline().fit(texts, labels)
        return self

    def predict(self, text: str, intent: str, amount: float | None = None,
                txn_fraud_prob: float | None = None, txn_flags: list | None = None) -> dict:
        proba = self.pipeline.predict_proba([f"{intent} :: {text}"])[0]
        model_level = self.pipeline.classes_[proba.argmax()]
        rule_level, reasons = rule_risk(text, intent, amount, txn_fraud_prob, txn_flags)
        final = _max(model_level, rule_level)
        if final != rule_level or not reasons:
            reasons.insert(0, f"Similar past tickets were rated {model_level} "
                              f"(model confidence {proba.max():.0%})")
        return {"level": final, "model_level": model_level, "rule_level": rule_level,
                "reasons": reasons}

    def save(self, path=RISK_MODEL_PATH):
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path=RISK_MODEL_PATH):
        return cls(joblib.load(path))


# --------------------------------------------------------------- action layer --
ACTIONS = {
    ("Fraud/Unauthorized", "High"): [
        "Block all cards / payment instruments now (Fraud Policy §6.1)",
        "Reset net banking & mobile banking credentials (§6.2)",
        "Notify fraud risk team within 1 hour (§6.3)",
        "Raise dispute / chargeback within 24 hours (§6.6)",
        "Escalate ticket to fraud team",
    ],
    ("Fraud/Unauthorized", "Medium"): [
        "Senior agent review (Fraud Policy §5)",
        "Raise dispute and share reference number",
        "Offer to block the card if the customer does not recognise the merchant",
    ],
    ("Fraud/Unauthorized", "Low"): [
        "Verify the charge with the customer (duplicate / subscription)",
        "Raise merchant dispute within 30 days (Refund Policy §3.1)",
    ],
    ("KYC", "High"): ["Escalate to KYC/compliance team", "Request documents (OVD list, KYC Policy §2.1)"],
    ("KYC", "Medium"): [
        "Request documents (OVD list, KYC Policy §2.1)",
        "Escalate to KYC verification team",
        "Inform customer of restriction rules (KYC Policy §6)",
    ],
    ("KYC", "Low"): ["Request documents or offer Video KYC (KYC Policy §5)", "Share update steps"],
    ("Loan", "High"): ["Escalate to loan restructuring desk", "Request income-loss documents"],
    ("Loan", "Medium"): ["Check application status with loan ops", "Share expected timeline (Loan Policy §4)"],
    ("Loan", "Low"): ["Share status / eligibility / timeline from Loan Policy", "No escalation needed"],
    ("Account Access", "High"): ["Escalate to branch operations", "Verify identity before any change"],
    ("Account Access", "Medium"): ["Raise service request with branch operations", "Share reference number"],
    ("Account Access", "Low"): ["Guide self-service steps (app / net banking)", "Raise service request if it fails"],
}


def suggest_actions(intent: str, risk_level: str, urgency: str, low_confidence: bool) -> list[str]:
    if intent == "General":
        return ["Out of scope for banking topics — route to a human agent"]
    actions = list(ACTIONS.get((intent, risk_level), ["Route to a human agent"]))
    if urgency == "High" and risk_level != "High":
        actions.append("Prioritise: customer is urgent/upset — respond first")
    if low_confidence:
        actions.insert(0, "Low confidence — a human agent should review before replying")
    return actions
