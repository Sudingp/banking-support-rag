"""Evaluate every component and save artifacts/metrics.json.

Run after train.py:  python evaluate.py
"""
import json
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer

from src import config
from src.data_loader import load_qa_pairs, load_tickets, load_transactions, policy_training_lines
from src.fraud_model import BEHAVIOUR_FEATURES, add_features, build_model
from src.nlp import analyze_sentiment, build_intent_pipeline, extract_amount
from src.pipeline import SupportAssistant
from src.risk import LEVELS, build_risk_pipeline, rule_risk


def r(x):
    return round(float(x), 3)


# ------------------------------------------------------------------- intent --
def eval_intent(tickets, qa):
    X, y, groups = tickets["query_text"], tickets["category"], tickets["template"]
    naive = cross_val_predict(build_intent_pipeline(), X, y,
                              cv=StratifiedKFold(5, shuffle=True, random_state=42))
    extra = policy_training_lines()
    grouped = pd.Series(index=X.index, dtype=object)
    for tr, te in GroupKFold(5).split(X, y, groups):  # policy lines added to TRAIN folds only
        Xtr = pd.concat([X.iloc[tr], extra["query_text"]])
        ytr = pd.concat([y.iloc[tr], extra["category"]])
        grouped.iloc[te] = build_intent_pipeline().fit(Xtr, ytr).predict(X.iloc[te])
    model = build_intent_pipeline().fit(pd.concat([X, extra["query_text"]]), pd.concat([y, extra["category"]]))
    qa_pred = model.predict(qa["question"])
    return {
        "random_split_accuracy_INFLATED": r(accuracy_score(y, naive)),
        "grouped_split_accuracy": r(accuracy_score(y, grouped)),
        "grouped_split_macro_f1": r(f1_score(y, grouped, average="macro")),
        "qa_pairs_accuracy": r(accuracy_score(qa["category"], qa_pred)),
        "qa_pairs_n": len(qa),
        "grouped_report": classification_report(y, grouped, output_dict=True, zero_division=0),
        "grouped_confusion": {"labels": sorted(y.unique()),
                              "matrix": confusion_matrix(y, grouped, labels=sorted(y.unique())).tolist()},
        "qa_errors": [{"question": q, "true": t, "pred": p}
                      for q, t, p in zip(qa["question"], qa["category"], qa_pred) if t != p],
    }


# ---------------------------------------------------------------- sentiment --
def eval_sentiment(tickets):
    labels_per_question = tickets.groupby("template")["sentiment"].nunique()
    grouped = cross_val_predict(build_intent_pipeline(), tickets["query_text"], tickets["sentiment"],
                                cv=GroupKFold(5), groups=tickets["template"])
    majority = tickets["sentiment"].value_counts(normalize=True).iloc[0]
    return {
        "avg_distinct_labels_for_same_question": r(labels_per_question.mean()),
        "questions_with_conflicting_labels": int((labels_per_question > 1).sum()),
        "questions_total": int(len(labels_per_question)),
        "text_model_grouped_accuracy": r(accuracy_score(tickets["sentiment"], grouped)),
        "majority_class_baseline": r(majority),
        "conclusion": "Same text carries different sentiment labels, so text cannot predict them; "
                      "a transparent keyword-based urgency detector is used instead.",
    }


# --------------------------------------------------------------------- risk --
def eval_risk(tickets, qa):
    text = tickets["category"] + " :: " + tickets["query_text"]
    y = tickets["risk_level"]
    model_pred = cross_val_predict(build_risk_pipeline(), text, y, cv=GroupKFold(5), groups=tickets["template"])
    combined = []
    for q, cat, mp in zip(tickets["query_text"], tickets["category"], model_pred):
        rl, _ = rule_risk(q, cat, extract_amount(q))
        combined.append(LEVELS[max(LEVELS.index(mp), LEVELS.index(rl))])
    model = build_risk_pipeline().fit(text, y)
    qa_model = model.predict(qa["category"] + " :: " + qa["question"])
    qa_comb = [LEVELS[max(LEVELS.index(m), LEVELS.index(rule_risk(q, c, extract_amount(q))[0]))]
               for m, q, c in zip(qa_model, qa["question"], qa["category"])]
    high = np.array(y) == "High"
    return {
        "grouped_accuracy_model_only": r(accuracy_score(y, model_pred)),
        "grouped_accuracy_model_plus_rules": r(accuracy_score(y, combined)),
        "grouped_high_risk_recall_model_only": r((np.array(model_pred)[high] == "High").mean()),
        "grouped_high_risk_recall_model_plus_rules": r((np.array(combined)[high] == "High").mean()),
        "qa_pairs_accuracy_model_plus_rules": r(accuracy_score(qa["risk_level"], qa_comb)),
    }


# -------------------------------------------------------------------- fraud --
def _scores(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return {"precision": r(precision_score(y, pred)), "recall": r(recall_score(y, pred)),
            "f1": r(f1_score(y, pred)), "roc_auc": r(roc_auc_score(y, proba)),
            "pr_auc": r(average_precision_score(y, proba)),
            "confusion_matrix": confusion_matrix(y, pred).tolist()}


def eval_fraud(txns):
    df = add_features(txns)
    y = df["fraud_label"]
    tr, te = train_test_split(df, test_size=0.25, stratify=y, random_state=42)

    # 1) Every column → shows the leakage
    cat_cols = ["merchant_category", "transaction_type", "city", "is_international",
                "velocity_flag", "geo_anomaly_flag", "high_amount_flag"]
    leaky = make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown="ignore"), cat_cols),
                                                  remainder="passthrough"),
                          RandomForestClassifier(n_estimators=200, random_state=42))
    leaky_cols = cat_cols + BEHAVIOUR_FEATURES
    leaky.fit(tr[leaky_cols], tr["fraud_label"])
    leaky_scores = _scores(te["fraud_label"], leaky.predict_proba(te[leaky_cols])[:, 1])

    # single-column checks: each one alone separates the classes
    perfect = []
    for col in cat_cols:
        fraud_vals = set(df.loc[y == 1, col]); legit_vals = set(df.loc[y == 0, col])
        if not fraud_vals & legit_vals:
            perfect.append(col)

    # 2) Behaviour features only → honest model used in the app
    honest = build_model().fit(tr[BEHAVIOUR_FEATURES], tr["fraud_label"])
    honest_scores = _scores(te["fraud_label"], honest.predict_proba(te[BEHAVIOUR_FEATURES])[:, 1])
    cv_auc = cross_val_predict(build_model(), df[BEHAVIOUR_FEATURES], y,
                               cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    importances = dict(zip(BEHAVIOUR_FEATURES, map(r, honest.feature_importances_)))
    return {
        "test_size": len(te), "fraud_rate": r(y.mean()),
        "all_columns_model_LEAKY": leaky_scores,
        "columns_that_alone_separate_fraud_perfectly": perfect,
        "behaviour_only_model": honest_scores,
        "behaviour_only_5fold_roc_auc": r(roc_auc_score(y, cv_auc)),
        "behaviour_only_feature_importance": importances,
    }


# ---------------------------------------------------------------- retrieval --
DOC_ALIASES = {"Fraud Handling Policy": "Fraud Handling Policy", "KYC Policy": "KYC Policy",
               "Loan Processing Policy": "Loan Processing Policy"}


def parse_ref(ref: str):
    doc = next((d for k, d in DOC_ALIASES.items() if ref.startswith(k)), None)
    sections = set(re.findall(r"§(\d+)", ref))
    return doc, sections


def eval_retrieval(assistant, qa):
    rows = []
    for q, ref in zip(qa["question"], qa["policy_ref"]):
        doc, sections = parse_ref(ref)
        if doc is None:
            continue  # e.g. "Account Access Policy": no such document in the dataset
        hits = assistant.kb.search(q, k=5, source="policy")
        sec_rank = next((i + 1 for i, h in enumerate(hits)
                         if h["doc"] == doc and (not sections or h["section"] in sections)), None)
        doc_rank = next((i + 1 for i, h in enumerate(hits) if h["doc"] == doc), None)
        rows.append({"question": q, "expected": ref, "top1": hits[0]["ref"],
                     "top1_score": hits[0]["score"], "section_rank": sec_rank, "doc_rank": doc_rank})
    df = pd.DataFrame(rows)
    sr = df["section_rank"]
    return {
        "n_evaluated": len(df),
        "n_skipped_no_policy_document": len(qa) - len(df),
        "doc_hit@1": r((df["doc_rank"] == 1).mean()),
        "section_hit@1": r((sr == 1).mean()),
        "section_hit@3": r((sr <= 3).mean()),
        "section_mrr@5": r(sr.fillna(np.inf).rdiv(1).mean()),
        "mean_top1_similarity": r(df["top1_score"].mean()),
        "per_question": df.replace({np.nan: None}).to_dict("records"),
    }


# ----------------------------------------------------------------- response --
FACT_RE = re.compile(r"(\d+(?:[-–]\d+)?\s*(?:working\s+)?(?:days?|hours?|minutes?|months?|years?)|₹[\d,]+|\d+%)", re.I)
ACTION_WORDS = ["block", "dispute", "escalat", "document", "reset", "verify", "status", "refund", "freeze", "v-cip", "video"]


def eval_responses(assistant, qa):
    rows = []
    emb = assistant.kb.embedder
    for _, row in qa.iterrows():
        out = assistant.handle(row["question"])
        ideal_facts = {re.sub(r"\s+", " ", f.lower()) for f in FACT_RE.findall(row["answer"])}
        got = re.sub(r"\s+", " ", out["answer"].lower())
        fact_recall = (sum(f in got for f in ideal_facts) / len(ideal_facts)) if ideal_facts else None
        sim = float(np.dot(*emb.encode([row["answer"], out["answer"]])))
        want = [w for w in ACTION_WORDS if w in row["suggested_action"].lower()]
        have = " ".join(out["actions"]).lower()
        action_recall = (sum(w in have for w in want) / len(want)) if want else None
        rows.append({"id": row["id"], "intent_ok": out["intent"] == row["category"],
                     "risk_ok": out["risk"]["level"] == row["risk_level"],
                     "answer_similarity": r(sim), "fact_recall": fact_recall,
                     "action_recall": action_recall, "mode": out["generation_mode"],
                     "latency_ms": out["latency_ms"]})
    df = pd.DataFrame(rows)
    return {
        "n": len(df), "generation_mode": df["mode"].value_counts().to_dict(),
        "answer_similarity_to_ideal_mean": r(df["answer_similarity"].mean()),
        "key_fact_recall_mean": r(df["fact_recall"].dropna().mean()),
        "action_keyword_recall_mean": r(df["action_recall"].dropna().mean()),
        "end_to_end_intent_accuracy": r(df["intent_ok"].mean()),
        "end_to_end_risk_accuracy": r(df["risk_ok"].mean()),
        "median_latency_ms": int(df["latency_ms"].median()),
        "per_question": df.replace({np.nan: None}).to_dict("records"),
    }


def main():
    tickets, qa, txns = load_tickets(), load_qa_pairs(), load_transactions()
    assistant = SupportAssistant()
    metrics = {
        "embeddings": assistant.kb.embedder.kind,
        "intent": eval_intent(tickets, qa),
        "sentiment": eval_sentiment(tickets),
        "risk": eval_risk(tickets, qa),
        "fraud": eval_fraud(txns),
        "retrieval": eval_retrieval(assistant, qa),
        "response": eval_responses(assistant, qa),
    }
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=1, ensure_ascii=False), encoding="utf-8")

    i, f, rt, rs, rk, s = (metrics[k] for k in ["intent", "fraud", "retrieval", "response", "risk", "sentiment"])
    print(f"Embeddings: {metrics['embeddings']}")
    print(f"Intent  | random split {i['random_split_accuracy_INFLATED']} (inflated) | grouped {i['grouped_split_accuracy']} | QA pairs {i['qa_pairs_accuracy']}")
    print(f"Sentiment | same question has {s['avg_distinct_labels_for_same_question']} labels on avg; text model {s['text_model_grouped_accuracy']} vs baseline {s['majority_class_baseline']}")
    print(f"Risk    | grouped model {rk['grouped_accuracy_model_only']} | +rules {rk['grouped_accuracy_model_plus_rules']} | High recall +rules {rk['grouped_high_risk_recall_model_plus_rules']}")
    print(f"Fraud   | all columns (leaky) F1 {f['all_columns_model_LEAKY']['f1']} | behaviour-only F1 {f['behaviour_only_model']['f1']} ROC-AUC {f['behaviour_only_model']['roc_auc']}")
    print(f"          columns that alone separate fraud: {f['columns_that_alone_separate_fraud_perfectly']}")
    print(f"Retrieval | doc@1 {rt['doc_hit@1']} | section@1 {rt['section_hit@1']} | section@3 {rt['section_hit@3']} | MRR {rt['section_mrr@5']} (n={rt['n_evaluated']})")
    print(f"Response  | similarity {rs['answer_similarity_to_ideal_mean']} | key facts {rs['key_fact_recall_mean']} | actions {rs['action_keyword_recall_mean']} | mode {rs['generation_mode']}")
    print(f"Saved {config.METRICS_PATH}")


if __name__ == "__main__":
    main()
