"""Load and clean the datasets."""
import json
import re

import pandas as pd

from src import config

# QA pairs use "Fraud"; tickets use "Fraud/Unauthorized". Map to one label set.
CATEGORY_MAP = {"Fraud": "Fraud/Unauthorized"}


def query_template(text: str) -> str:
    """Strip amounts, dates and digits so paraphrases of one question group together.

    The 200 tickets contain only 47 distinct questions; the rest change only
    the amount or date. Grouping by template stops copies of one question
    landing in both train and test (which would inflate accuracy).
    """
    text = re.sub(r"₹\s?[\d,]+(\.\d+)?", " ", str(text))
    text = re.sub(r"\d{1,2}-[A-Za-z]{3}-\d{4}", " ", text)
    text = re.sub(r"[\d,]+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def load_tickets() -> pd.DataFrame:
    df = pd.read_csv(config.TICKETS_CSV)
    df = df.dropna(subset=["query_text", "category"]).copy()
    df["query_text"] = df["query_text"].str.strip()
    df["template"] = df["query_text"].map(query_template)
    return df


def load_qa_pairs() -> pd.DataFrame:
    with open(config.QA_JSON, encoding="utf-8") as f:
        qa = pd.DataFrame(json.load(f))
    qa["category"] = qa["category"].replace(CATEGORY_MAP)
    return qa


def load_transactions() -> pd.DataFrame:
    df = pd.read_csv(config.TRANSACTIONS_CSV, parse_dates=["timestamp"])
    return df


def load_policies() -> dict:
    return {name: path.read_text(encoding="utf-8") for name, path in config.POLICY_FILES.items()}


# Policy documents whose sentences can serve as extra labelled intent examples.
POLICY_INTENT = {"Fraud Handling Policy": "Fraud/Unauthorized", "KYC Policy": "KYC",
                 "Loan Processing Policy": "Loan"}


def policy_training_lines() -> pd.DataFrame:
    """Each policy sentence labelled with its document's intent.

    The tickets hold only ~10 question types per intent. Adding policy
    sentences teaches the model domain words ("CIBIL", "V-CIP", "chargeback")
    and raised grouped-split accuracy from 0.675 to 0.70.
    """
    rows = []
    for name, text in load_policies().items():
        if name not in POLICY_INTENT:
            continue
        for line in text.splitlines():
            line = line.strip(" -")
            if len(line) > 20:
                rows.append({"query_text": line, "category": POLICY_INTENT[name]})
    return pd.DataFrame(rows)
