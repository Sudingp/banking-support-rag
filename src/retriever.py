"""RAG retrieval: chunk documents, embed them, store in FAISS, search."""
import json
import re

import faiss
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.data_loader import load_policies, load_tickets

SECTION_RE = re.compile(r"^(\d+)\.\s+([A-Z][A-Z0-9 &/\-—,']{2,}.*?)\s*$", re.M)


# ------------------------------------------------------------------ chunking --
def chunk_policy(doc_name: str, text: str) -> list[dict]:
    """Split a policy into its numbered top-level sections (1. SCOPE, 2. ...).

    Each section is one chunk, so retrieved text always carries a citable
    reference such as "Fraud Handling Policy §4".
    """
    matches = list(SECTION_RE.finditer(text))
    chunks = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.start():end].strip()
        chunks.append({
            "source": "policy",
            "doc": doc_name,
            "section": m.group(1),
            "title": m.group(2).strip().title(),
            "ref": f"{doc_name} §{m.group(1)}",
            "text": f"{doc_name} — {body}",
        })
    return chunks


def chunk_tickets() -> list[dict]:
    """One chunk per distinct past question, with its most common resolution."""
    df = load_tickets()
    chunks = []
    for template, g in df.groupby("template"):
        row = g.iloc[0]
        resolution = g["resolution_text"].mode().iloc[0]
        chunks.append({
            "source": "ticket",
            "doc": "Past tickets",
            "ref": f"Past case {row['ticket_id']} ({row['category']})",
            "category": row["category"],
            "risk_level": row["risk_level"],
            "escalated_rate": round(float((g["escalated"] == "Yes").mean()), 2),
            "query": row["query_text"],
            "resolution": resolution,
            "text": f"Customer query: {row['query_text']}\nResolution: {resolution}",
        })
    return chunks


def build_corpus() -> list[dict]:
    corpus = []
    for name, text in load_policies().items():
        corpus.extend(chunk_policy(name, text))
    corpus.extend(chunk_tickets())
    return corpus


# ----------------------------------------------------------------- embedding --
class Embedder:
    """Sentence-transformers if available, else TF-IDF vectors.

    Both produce L2-normalised vectors so FAISS inner product = cosine similarity.
    """

    def __init__(self):
        self.kind = None
        self.model = None

    def fit(self, texts: list[str]):
        if not config.USE_TFIDF_EMBEDDINGS:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(config.EMBEDDING_MODEL)
                self.kind = "sentence-transformers"
                return self
            except Exception as exc:  # no package / no internet for the model
                print(f"[embedder] sentence-transformers unavailable ({exc!s:.80}); using TF-IDF")
        self.model = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.model.fit(texts)
        self.kind = "tfidf"
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.kind == "sentence-transformers":
            vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        else:
            vecs = self.model.transform(texts).toarray()
        vecs = np.asarray(vecs, dtype="float32")
        faiss.normalize_L2(vecs)
        return vecs

    def save(self, path=config.EMBEDDER_PATH):
        # sentence-transformers is reloaded by name; TF-IDF is pickled.
        joblib.dump({"kind": self.kind,
                     "model": self.model if self.kind == "tfidf" else config.EMBEDDING_MODEL}, path)

    @classmethod
    def load(cls, path=config.EMBEDDER_PATH):
        saved = joblib.load(path)
        emb = cls()
        emb.kind = saved["kind"]
        if emb.kind == "sentence-transformers":
            from sentence_transformers import SentenceTransformer
            emb.model = SentenceTransformer(saved["model"])
        else:
            emb.model = saved["model"]
        return emb


# --------------------------------------------------------------- vector store --
class KnowledgeBase:
    def __init__(self, embedder: Embedder, index, docs: list[dict]):
        self.embedder, self.index, self.docs = embedder, index, docs

    @classmethod
    def build(cls, corpus: list[dict] | None = None):
        corpus = corpus or build_corpus()
        texts = [d["text"] for d in corpus]
        embedder = Embedder().fit(texts)
        vecs = embedder.encode(texts)
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        return cls(embedder, index, corpus)

    def save(self):
        faiss.write_index(self.index, str(config.INDEX_PATH))
        config.DOCSTORE_PATH.write_text(json.dumps(self.docs, ensure_ascii=False, indent=1), encoding="utf-8")
        self.embedder.save()

    @classmethod
    def load(cls):
        index = faiss.read_index(str(config.INDEX_PATH))
        docs = json.loads(config.DOCSTORE_PATH.read_text(encoding="utf-8"))
        return cls(Embedder.load(), index, docs)

    def search(self, query: str, k: int = config.TOP_K, source: str | None = None) -> list[dict]:
        """Return the top-k chunks with a similarity score; optionally only one source."""
        qv = self.embedder.encode([query])
        n = len(self.docs) if source else k
        scores, ids = self.index.search(qv, n)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            doc = self.docs[idx]
            if source and doc["source"] != source:
                continue
            results.append({**doc, "score": round(float(score), 3)})
            if len(results) == k:
                break
        return results
