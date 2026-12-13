"""Train all models and build the vector index.

Run:  python train.py
Then: python evaluate.py   (writes artifacts/metrics.json)
"""
import pandas as pd

from src.data_loader import load_tickets, load_transactions, policy_training_lines
from src.fraud_model import FraudModel
from src.nlp import IntentClassifier
from src.retriever import KnowledgeBase
from src.risk import RiskClassifier


def main():
    tickets = load_tickets()
    print(f"Tickets: {len(tickets)} rows, {tickets['template'].nunique()} distinct questions")

    intent_data = pd.concat([tickets[["query_text", "category"]], policy_training_lines()])
    IntentClassifier().fit(intent_data["query_text"], intent_data["category"]).save()
    print("Saved intent model")

    risk_text = tickets["category"] + " :: " + tickets["query_text"]
    RiskClassifier().fit(risk_text, tickets["risk_level"]).save()
    print("Saved risk model")

    txns = load_transactions()
    FraudModel().fit(txns).save()
    print(f"Saved fraud model ({len(txns)} transactions, fraud rate {txns['fraud_label'].mean():.1%})")

    kb = KnowledgeBase.build()
    kb.save()
    print(f"Saved FAISS index: {len(kb.docs)} chunks, embeddings = {kb.embedder.kind}")


if __name__ == "__main__":
    main()
