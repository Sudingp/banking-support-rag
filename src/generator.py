"""Response generation: LLM grounded in retrieved context, with a no-LLM fallback."""
import os
import re

import requests

from src import config

SYSTEM_PROMPT = """You are a customer support assistant for an Indian bank.
Answer ONLY using the CONTEXT (bank policies and past resolved cases).
Rules:
- If the context does not contain the answer, say you will connect the customer to an agent. Do not invent timelines, amounts or rules.
- Quote concrete timelines/limits from the policy and mention the policy section, e.g. (Fraud Handling Policy §4).
- Be empathetic and brief: 3-5 sentences. Never ask for OTP, PIN, CVV or passwords.
"""


def build_prompt(query: str, contexts: list[dict], intent: str, risk: str) -> str:
    ctx = "\n\n".join(f"[{i + 1}] ({c['ref']})\n{c['text']}" for i, c in enumerate(contexts))
    return (f"CONTEXT:\n{ctx}\n\nDetected intent: {intent} | Risk level: {risk}\n"
            f"CUSTOMER QUERY: {query}\n\nWrite the reply to the customer:")


def _call_groq(prompt: str, retries: int = 4) -> str:
    """Call Groq; on 429 (rate limit) wait and retry instead of failing."""
    import time
    for attempt in range(retries):
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
            json={"model": config.GROQ_MODEL, "temperature": 0.1,
                  "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": prompt}]},
            timeout=60)
        if r.status_code == 429 and attempt < retries - 1:
            wait = float(r.headers.get("retry-after", 5 * (attempt + 1)))
            print(f"[generator] rate limited, waiting {wait:.0f}s")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


def _call_gemini(prompt: str) -> str:
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{config.GEMINI_MODEL}:generateContent")
    r = requests.post(url, params={"key": os.environ["GEMINI_API_KEY"]}, timeout=30, json={
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1}})
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


def llm_provider() -> str | None:
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    return None


# ------------------------------------------------------------------ fallback --
def _best_policy_lines(query: str, policy_chunk: dict, n: int = 2) -> list[str]:
    """Pick the policy lines sharing the most words with the query."""
    q = set(re.findall(r"[a-z]{3,}", query.lower()))
    lines = [re.sub(r"^\d+(\.\d+)?\s*", "", l.strip(" -")) for l in policy_chunk["text"].splitlines()[1:]
             if len(l.strip()) > 15]
    overlap = lambda l: len(q & set(re.findall(r"[a-z]{3,}", l.lower())))
    scored = sorted((l for l in lines if overlap(l) > 0), key=lambda l: -overlap(l))
    return scored[:n]


def fallback_answer(query: str, contexts: list[dict]) -> str:
    """Grounded reply without an LLM: closest past resolution + matching policy clauses."""
    ticket = next((c for c in contexts if c["source"] == "ticket"), None)
    policy = next((c for c in contexts if c["source"] == "policy"), None)
    parts = ["Thank you for contacting us — we're sorry for the trouble."]
    if ticket:
        resolution = re.sub(r"\(?Ref #?[A-Z]*\d+\)?", "(reference number will be shared)", ticket["resolution"])
        resolution = re.sub(r"#TKT\d+", "", resolution)
        parts.append(resolution)
    if policy:
        lines = _best_policy_lines(query, policy)
        if lines:
            parts.append(f"As per our {policy['ref']}: " + " ".join(l.rstrip(".") + "." for l in lines))
    parts.append("Please never share your OTP, PIN or CVV with anyone, including bank staff.")
    return " ".join(parts)


def generate(query: str, contexts: list[dict], intent: str, risk: str,
             min_relevance: float = 0.05) -> tuple[str, str]:
    """Return (answer, mode). mode is 'groq', 'gemini', 'fallback' or 'handoff'."""
    if not contexts or max(c["score"] for c in contexts) < min_relevance:
        return ("I want to make sure you get the right answer, so I'm connecting you to a "
                "support agent who will help you shortly.", "handoff")
    provider = llm_provider()
    if provider:
        try:
            prompt = build_prompt(query, contexts, intent, risk)
            answer = _call_groq(prompt) if provider == "groq" else _call_gemini(prompt)
            return answer, provider
        except Exception as exc:  # network / quota / bad key → stay useful
            print(f"[generator] {provider} failed: {exc!s:.120}; using fallback")
    return fallback_answer(query, contexts), "fallback"
