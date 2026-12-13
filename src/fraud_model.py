"""Transaction fraud model + policy rules.

Data finding (see README): in this synthetic dataset every categorical field
separates fraud from legitimate rows perfectly. For example, merchant_category
"Crypto", "Unknown", "International" and city "London" occur only in fraud
rows; geo_anomaly_flag and is_international are "Yes" for all and only fraud
rows. A model given these columns scores 100% without learning anything that
would carry over to real data.

So the ML model is trained ONLY on behaviour features (amount, hour, day),
which overlap between the two classes and give an honest score. The policy
red flags (international, unknown merchant, anomaly flags) are applied as
explicit rules taken from Fraud Handling Policy §5, not learned from labels.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src import config

BEHAVIOUR_FEATURES = ["amount_inr", "hour_of_day", "is_night", "is_weekend", "log_amount"]
LEAKY_COLUMNS = ["merchant_name", "merchant_category", "transaction_type", "city",
                 "is_international", "velocity_flag", "geo_anomaly_flag",
                 "high_amount_flag", "fraud_reason"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["is_night"] = out["hour_of_day"].between(0, 5).astype(int)
    out["is_weekend"] = out["day_of_week"].isin(["Saturday", "Sunday"]).astype(int)
    out["log_amount"] = np.log1p(out["amount_inr"])
    return out


def build_model() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=5,
                                  class_weight="balanced", random_state=42)


class FraudModel:
    def __init__(self, model=None):
        self.model = model

    def fit(self, df: pd.DataFrame):
        X = add_features(df)[BEHAVIOUR_FEATURES]
        self.model = build_model().fit(X, df["fraud_label"])
        return self

    def predict_proba(self, txn: dict) -> float:
        row = add_features(pd.DataFrame([txn]))[BEHAVIOUR_FEATURES]
        return float(self.model.predict_proba(row)[0, 1])

    def save(self, path=config.FRAUD_MODEL_PATH):
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path=config.FRAUD_MODEL_PATH):
        return cls(joblib.load(path))


def policy_red_flags(txn: dict) -> list[str]:
    """Red flags from Fraud Handling Policy §5 that apply to one transaction."""
    flags = []
    amount = float(txn.get("amount_inr") or 0)
    if amount > 50_000:
        flags.append("Amount above ₹50,000 (§5 High risk)")
    elif amount >= 10_000:
        flags.append("Amount ₹10,000–₹50,000 (§5 Medium risk)")
    if str(txn.get("is_international", "No")).lower() == "yes":
        flags.append("Cross-border transaction (§5 High risk)")
    if str(txn.get("merchant_category", "")).lower() in {"unknown", "crypto"}:
        flags.append(f"Unrecognised/high-risk merchant category: {txn.get('merchant_category')}")
    for col, label in [("velocity_flag", "Unusual transaction frequency"),
                       ("geo_anomaly_flag", "Location anomaly")]:
        if str(txn.get(col, "No")).lower() == "yes":
            flags.append(label)
    if 0 <= int(txn.get("hour_of_day", 12)) <= 5:
        flags.append("Off-hours transaction (00:00–05:59)")
    return flags
