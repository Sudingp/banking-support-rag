# AI-Powered Banking Support & Fraud Intelligence System (NLP + RAG)

A support assistant for bank agents. It reads a customer query, works out the intent and urgency, retrieves the relevant bank policy sections and similar past cases from a FAISS vector index, generates a grounded reply, assigns a risk level with reasons, and suggests the next actions (block card, escalate, request documents). A Streamlit dashboard shows all of it, plus a transaction fraud checker and an evaluation page.

**Domain:** Banking & Finance · **Stack:** Python, scikit-learn, FAISS, sentence-transformers, Groq LLM (openai/gpt-oss-120b) or Gemini, Streamlit

---

## Architecture

```
Customer query
   │
   ├─► Intent classifier (TF-IDF + Logistic Regression) ── Fraud / Loan / KYC / Account Access / General
   ├─► Sentiment & urgency (keyword rules) ─────────────── Angry / Urgent / Frustrated / Anxious / Confused / Neutral
   ├─► Amount extraction (₹10,000, Rs 5000 …)
   │
   ├─► Retriever (FAISS, cosine similarity)
   │      ├─ 31 policy sections (4 policy documents, one chunk per numbered section)
   │      └─ 43 past resolved cases (one per distinct question, with its resolution)
   │
   ├─► Risk classifier = text model (past tickets) + policy rules (Fraud Policy §5)
   │      └─ optional linked transaction → behaviour fraud model + §5 red flags
   │
   ├─► Response generator (LLM grounded in retrieved context, cites policy sections;
   │      no API key → grounded fallback; nothing relevant retrieved → hand off to an agent)
   │
   └─► Action layer (policy-based next steps for the agent)
```

## Project structure

```
banking-rag/
├── app.py                 Streamlit dashboard (4 tabs)
├── train.py               trains intent, risk and fraud models; builds the FAISS index
├── evaluate.py            evaluates every component → artifacts/metrics.json
├── src/
│   ├── config.py          paths and settings
│   ├── data_loader.py     loading, cleaning, question-template grouping
│   ├── nlp.py             intent classifier, sentiment/urgency, amount extraction
│   ├── retriever.py       section chunking, embeddings, FAISS index, search
│   ├── risk.py            risk classifier, policy rules, action layer
│   ├── fraud_model.py     transaction fraud model + policy red flags
│   ├── generator.py       LLM prompt, Groq/Gemini calls, grounded fallback, hand-off
│   └── pipeline.py        end-to-end SupportAssistant
├── tests/                 pytest unit + end-to-end tests
├── data/                  dataset (tickets, transactions, QA pairs, 4 policy documents)
└── artifacts/             trained models, FAISS index, metrics.json (created by train/evaluate)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu   # small CPU-only torch
pip install -r requirements.txt

copy .env.example .env            # then paste a free GROQ_API_KEY or GEMINI_API_KEY
python train.py                   # ~1 min; downloads the embedding model the first time
python evaluate.py                # prints and saves all metrics
pytest -q                         # 10 tests (pytest.ini sets the import path)
streamlit run app.py
```

Without an API key the app still works: replies are built from the closest past resolution and the matching policy clauses. Without `sentence-transformers` the index falls back to TF-IDF vectors automatically.

## Demo walkthrough

1. **Support assistant tab:** pick the sample *"I see a transaction of ₹10,000 I didn't make"* → intent Fraud, urgency High, **High risk** with the reasons ("didn't make" fraud indicator, amount in the ₹10k–₹50k band), a reply citing Fraud Handling Policy sections, and actions: block cards (§6.1), reset credentials (§6.2), notify the fraud team within 1 hour (§6.3), raise a chargeback (§6.6). Expand *Retrieved context* to see the policy sections and past cases with similarity scores.
2. Try *"I lost my job, can I pause my home loan EMIs?"* → Loan, High risk (hardship), escalate to the restructuring desk.
3. Try *"what is the weather today"* → nothing relevant retrieved → handed to a human agent instead of guessing.
4. **Transaction risk tab:** filter to fraud rows and score one, or enter a transaction manually.
5. **Evaluation tab:** all metrics below, including the data-quality findings.

## Results

Numbers from `python evaluate.py` with sentence-transformers embeddings and Groq `openai/gpt-oss-120b` for generation.

| Component | Metric | Result |
|---|---|---|
| Intent | Random split accuracy (inflated, see below) | 100% |
| Intent | **Grouped split accuracy** (whole question types held out) | **70%** |
| Intent | Accuracy on the 20 unseen QA-pair questions | **95%** (19/20) |
| Retrieval | Right policy document at rank 1 | **88%** (15/17) |
| Retrieval | Right policy section at rank 1 / within top 3 | 65% / **82%** |
| Retrieval | MRR@5 (section) | **0.755** |
| Risk | Grouped accuracy: model only → model + policy rules | 65% → 70% |
| Risk | **High-risk recall** (model + rules) | **97%** |
| Fraud model | ROC-AUC / PR-AUC (behaviour features only, 25% test set) | **0.937 / 0.831** |
| Fraud model | Recall / precision at 0.5 threshold | 84% / 44% |
| Response | Similarity to ideal answers (embedding cosine) | **0.716** |
| Response | Key-fact recall vs ideal answers (timelines, amounts) | **40%** |
| Response | Action keyword recall vs QA-pair suggested actions | 74% |
| Comparison | TF-IDF → semantic embeddings: section in top 3 | 71% → 82% |
| Comparison | No-LLM fallback → Groq LLM: key-fact recall | 25% → 40% |

## Data findings (why some "obvious" scores are not used)

**1. The fraud columns leak the label.** `merchant_category`, `city`, `is_international` and `geo_anomaly_flag` each separate fraud from legitimate rows perfectly on their own (e.g. "Crypto", "London" and international transactions appear only in fraud rows). A model given every column scores F1 = 1.00, but it has learned how the synthetic data was generated, not fraud. The app's fraud model uses only amount and time features (ROC-AUC 0.937), and the policy red flags are applied as explicit rules from Fraud Handling Policy §5 instead of being learned.

**2. The 200 tickets are only 43 distinct questions.** The rest repeat a question with a different amount or date. A random train/test split puts copies of the same question on both sides, so it reports 100%. `evaluate.py` groups by question template so whole question types are held out; that gives the honest 70%.

**3. Sentiment labels are not learnable from the text.** The same question carries 3.3 different sentiment labels on average. A text model scores 18% against a 20% majority baseline, so urgency is detected with transparent keyword rules (each rule can be explained) instead.

## Design decisions

- **Chunk by policy section**, not fixed-size windows, so every retrieved chunk has a citable reference such as "Fraud Handling Policy §4".
- **Two sources in the index:** policy sections (the rules) and past cases (how agents actually resolved similar issues). Past cases from the predicted intent are ranked first.
- **Rules can only raise risk, never lower it.** Missing a fraud case is worse than over-escalating, so the policy rules act as a safety floor on top of the model.
- **Hallucination controls:** the LLM is told to answer only from the retrieved context and cite sections; temperature 0.1; if nothing relevant is retrieved the query goes to a human; replies never ask for OTP/PIN/CVV.
- **Policy sentences as extra training data** for the intent model (each sentence labelled with its document's intent) raised grouped accuracy from 67.5% to 70%.

## Limitations and next steps

- Account Access has no policy document, so unseen account-access question types are often misclassified (the grouped confusion matrix shows this). More labelled tickets would fix it.
- The ticket data is synthetic and small (43 question types). Real tickets, or paraphrase augmentation, are needed before trusting the intent accuracy.
- The fraud model has only amount/time to work with once leaky columns are removed; real transaction history (customer's usual amounts, devices, locations) would make it much stronger.
- Response quality is measured by key-fact and action overlap with 20 ideal answers; a human review or an LLM-judge with a rubric would be a better check.
