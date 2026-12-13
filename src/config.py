"""Central paths and settings for the banking support system."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
try:  # load GROQ_API_KEY / GEMINI_API_KEY from .env for every script
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

TICKETS_CSV = DATA_DIR / "01_support_tickets.csv"
TRANSACTIONS_CSV = DATA_DIR / "02_transactions.csv"
QA_JSON = DATA_DIR / "04_qa_pairs.json"
POLICY_FILES = {
    "Fraud Handling Policy": DATA_DIR / "fraud_handling_policy.txt",
    "KYC Policy": DATA_DIR / "kyc_policy.txt",
    "Loan Processing Policy": DATA_DIR / "loan_processing_policy.txt",
    "Refund & Dispute Policy": DATA_DIR / "refund_dispute_policy.txt",
}

INTENT_MODEL_PATH = ARTIFACTS_DIR / "intent_model.joblib"
FRAUD_MODEL_PATH = ARTIFACTS_DIR / "fraud_model.joblib"
INDEX_PATH = ARTIFACTS_DIR / "kb.faiss"
DOCSTORE_PATH = ARTIFACTS_DIR / "kb_docs.json"
EMBEDDER_PATH = ARTIFACTS_DIR / "embedder.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

# Embeddings: a sentence-transformers model if it can be loaded, else TF-IDF.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
USE_TFIDF_EMBEDDINGS = os.getenv("USE_TFIDF_EMBEDDINGS", "0") == "1"

TOP_K = 4
# Below this similarity the retrieved context is treated as "not relevant",
# and the system hands the query to a human instead of guessing.
# TF-IDF and sentence-transformer scores live on different scales.
MIN_RELEVANCE = {"tfidf": 0.05, "sentence-transformers": 0.30}

# LLM: set GROQ_API_KEY or GEMINI_API_KEY in a .env file. Without a key the
# system answers from retrieved past resolutions + policy clauses (no LLM).
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

INTENTS = ["Fraud/Unauthorized", "Loan", "KYC", "Account Access"]
