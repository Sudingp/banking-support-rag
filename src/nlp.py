"""NLP layer: intent classification and urgency/sentiment detection."""
import re
from dataclasses import dataclass

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import config


def build_intent_pipeline() -> Pipeline:
    """TF-IDF (words + bigrams) then logistic regression.

    Chosen with a grouped split (whole question types held out): word n-grams
    beat word+character n-grams (0.675 vs 0.585 accuracy).
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
        ("clf", LogisticRegression(max_iter=2000, C=10.0, class_weight="balanced")),
    ])


class IntentClassifier:
    def __init__(self, pipeline: Pipeline | None = None):
        self.pipeline = pipeline

    def fit(self, texts, labels):
        self.pipeline = build_intent_pipeline().fit(texts, labels)
        return self

    def predict(self, text: str) -> tuple[str, float]:
        """Return (intent, confidence)."""
        proba = self.pipeline.predict_proba([text])[0]
        best = proba.argmax()
        return self.pipeline.classes_[best], float(proba[best])

    def save(self, path=config.INTENT_MODEL_PATH):
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path=config.INTENT_MODEL_PATH):
        return cls(joblib.load(path))


# ---------------------------------------------------------------- sentiment --
# The ticket "sentiment" labels vary randomly for the same question text
# (see evaluation), so a model cannot learn them from text. A transparent
# keyword scorer is used instead and its rules can be explained line by line.
URGENT_WORDS = [
    "urgent", "immediately", "asap", "right now", "emergency", "help",
    "didn't make", "did not make", "didn't do", "not me", "unauthorized",
    "never requested", "hacked", "stolen", "lost my card", "fraud", "scam",
    "blocked", "locked out", "can't access", "cannot access",
]
ANGRY_WORDS = [
    "worst", "pathetic", "useless", "ridiculous", "angry", "fed up",
    "unacceptable", "disgusting", "terrible", "cheated", "again and again",
    "nobody", "no one", "still not", "how many times",
]
FRUSTRATED_WORDS = [
    "still", "weeks", "waiting", "keeps failing", "not working", "again",
    "no response", "no update", "delay", "stuck",
]
ANXIOUS_WORDS = ["worried", "scared", "afraid", "panic", "what if", "is my money safe"]
CONFUSED_WORDS = ["how do i", "how can i", "what is", "don't understand", "confused", "not sure", "which"]


@dataclass
class SentimentResult:
    label: str        # Angry / Frustrated / Urgent / Anxious / Confused / Neutral
    urgency: str      # High / Medium / Low
    matched: list


def _hits(text: str, words: list) -> list:
    return [w for w in words if w in text]


def analyze_sentiment(text: str) -> SentimentResult:
    t = text.lower()
    exclam = t.count("!")
    caps_ratio = sum(c.isupper() for c in text) / max(1, sum(c.isalpha() for c in text))

    angry, urgent = _hits(t, ANGRY_WORDS), _hits(t, URGENT_WORDS)
    frustrated, anxious = _hits(t, FRUSTRATED_WORDS), _hits(t, ANXIOUS_WORDS)
    confused = _hits(t, CONFUSED_WORDS)

    if angry or exclam >= 2 or caps_ratio > 0.5:
        label, matched = "Angry", angry
    elif urgent:
        label, matched = "Urgent", urgent
    elif frustrated:
        label, matched = "Frustrated", frustrated
    elif anxious:
        label, matched = "Anxious", anxious
    elif confused or t.strip().endswith("?"):
        label, matched = "Confused", confused
    else:
        label, matched = "Neutral", []

    urgency = {"Angry": "High", "Urgent": "High", "Frustrated": "Medium",
               "Anxious": "Medium"}.get(label, "Low")
    return SentimentResult(label, urgency, matched)


def extract_amount(text: str) -> float | None:
    """Pull a rupee amount like ₹10,000 / Rs 5000 / 25000 rupees from text."""
    m = re.search(r"(?:₹|rs\.?|inr)\s?([\d,]+(?:\.\d+)?)", text, re.I) or \
        re.search(r"([\d,]{3,}(?:\.\d+)?)\s?(?:rupees|rs|inr)", text, re.I)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None
