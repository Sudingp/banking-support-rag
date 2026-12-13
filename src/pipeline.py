"""End-to-end pipeline: query → intent + sentiment → retrieval → risk → response + actions."""
import time

from src import config
from src.fraud_model import FraudModel, policy_red_flags
from src.generator import generate
from src.nlp import IntentClassifier, analyze_sentiment, extract_amount
from src.retriever import KnowledgeBase
from src.risk import RiskClassifier, suggest_actions

LOW_CONFIDENCE = 0.45


class SupportAssistant:
    def __init__(self):
        self.intent_model = IntentClassifier.load()
        self.risk_model = RiskClassifier.load()
        self.fraud_model = FraudModel.load()
        self.kb = KnowledgeBase.load()

    def retrieve(self, query: str, intent: str | None = None) -> list[dict]:
        """Top-2 policy sections + top-2 similar past cases.

        Past cases from the predicted intent's category are ranked first, so a
        fraud query is not answered with a loan resolution that shares words.
        """
        policies = self.kb.search(query, k=2, source="policy")
        tickets = self.kb.search(query, k=6, source="ticket")
        if intent:
            tickets.sort(key=lambda c: (c.get("category") != intent, -c["score"]))
        return sorted(policies + tickets[:2], key=lambda c: -c["score"])

    def handle(self, query: str, transaction: dict | None = None) -> dict:
        start = time.perf_counter()
        intent, confidence = self.intent_model.predict(query)
        sentiment = analyze_sentiment(query)
        amount = extract_amount(query)

        txn_prob, txn_flags = None, None
        if transaction:
            txn_prob = self.fraud_model.predict_proba(transaction)
            txn_flags = policy_red_flags(transaction)
            amount = amount or float(transaction.get("amount_inr", 0))

        contexts = self.retrieve(query, intent if confidence >= LOW_CONFIDENCE else None)
        risk = self.risk_model.predict(query, intent, amount, txn_prob, txn_flags)
        answer, mode = generate(query, contexts, intent, risk["level"],
                                config.MIN_RELEVANCE[self.kb.embedder.kind])
        low_conf = confidence < LOW_CONFIDENCE or mode == "handoff"
        if mode == "handoff" and confidence < LOW_CONFIDENCE:
            # Nothing relevant retrieved AND the classifier is unsure: treat as
            # a general / out-of-scope query instead of forcing a banking intent.
            intent = "General"
            risk = {"level": "Low", "model_level": None, "rule_level": "Low",
                    "reasons": ["No matching policy or past case — general / out-of-scope query"]}

        return {
            "query": query,
            "intent": intent,
            "intent_confidence": round(confidence, 3),
            "sentiment": sentiment.label,
            "urgency": sentiment.urgency,
            "sentiment_cues": sentiment.matched,
            "amount": amount,
            "risk": risk,
            "transaction_fraud_probability": None if txn_prob is None else round(txn_prob, 3),
            "transaction_flags": txn_flags,
            "contexts": contexts,
            "answer": answer,
            "generation_mode": mode,
            "actions": suggest_actions(intent, risk["level"], sentiment.urgency, low_conf),
            "latency_ms": round((time.perf_counter() - start) * 1000),
        }
