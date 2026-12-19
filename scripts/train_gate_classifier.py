"""Train and benchmark lightweight temporal-processing gate classifiers.

Compares on a strictly disjoint held-out validation split (`data/classifier_val.jsonl`):
  1. Rule-based regex baseline (`RuleBasedTemporalGate`)
  2. TF-IDF + Logistic Regression (`TfidfLogRegTemporalGate`)
  3. ONNX `all-MiniLM-L6-v2` embeddings + Logistic Regression (`MiniLMLogRegTemporalGate`)

Saves trained models to `models/` and benchmark report to `results/gate_classifier_benchmark.json`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

from chronomem.classifier import (
    MiniLMLogRegTemporalGate,
    RuleBasedTemporalGate,
    TfidfLogRegTemporalGate,
)

TRAIN_PATH = Path("data/classifier_train.jsonl")
VAL_PATH = Path("data/classifier_val.jsonl")
MODELS_DIR = Path("models")
OUT_JSON = Path("results/gate_classifier_benchmark.json")


def _load_jsonl(path: Path) -> tuple[list[str], np.ndarray]:
    texts: list[str] = []
    labels: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        texts.append(str(obj["text"]))
        labels.append(int(obj["label"]))
    return texts, np.asarray(labels, dtype=int)


def _evaluate(name: str, y_true: np.ndarray, probs: np.ndarray, elapsed_ms: float) -> dict:
    preds = (probs >= 0.5).astype(int)
    return {
        "classifier": name,
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "avg_infer_ms": round(elapsed_ms / max(len(y_true), 1), 3),
    }


def main() -> None:
    x_train, y_train = _load_jsonl(TRAIN_PATH)
    x_val, y_val = _load_jsonl(VAL_PATH)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []

    # 1. Rule-based baseline
    rule_gate = RuleBasedTemporalGate()
    t0 = time.perf_counter()
    rule_probs = np.asarray([rule_gate.predict_proba(t) for t in x_val], dtype=float)
    rule_ms = (time.perf_counter() - t0) * 1000.0
    results.append(_evaluate("rule_based", y_val, rule_probs, rule_ms))

    # 2. TF-IDF + Logistic Regression
    tfidf_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=5000)),
            ("clf", LogisticRegression(max_iter=1000, C=2.0)),
        ]
    )
    tfidf_pipe.fit(x_train, y_train)
    tfidf_gate = TfidfLogRegTemporalGate(tfidf_pipe)
    tfidf_gate.save(MODELS_DIR / "gate_tfidf_logreg.joblib")

    t0 = time.perf_counter()
    tfidf_probs = np.asarray([tfidf_gate.predict_proba(t) for t in x_val], dtype=float)
    tfidf_ms = (time.perf_counter() - t0) * 1000.0
    results.append(_evaluate("tfidf_logreg", y_val, tfidf_probs, tfidf_ms))

    # 3. ONNX all-MiniLM-L6-v2 Embeddings + Logistic Regression
    from chromadb.utils import embedding_functions

    ef = embedding_functions.DefaultEmbeddingFunction()
    print("Embedding training & validation splits with ONNX all-MiniLM-L6-v2...", flush=True)
    emb_train = np.asarray(ef(x_train), dtype=np.float32)
    t0 = time.perf_counter()
    emb_val = np.asarray(ef(x_val), dtype=np.float32)
    emb_clf = LogisticRegression(max_iter=1000, C=2.0)
    emb_clf.fit(emb_train, y_train)
    emb_probs = emb_clf.predict_proba(emb_val)[:, 1]
    emb_ms = (time.perf_counter() - t0) * 1000.0

    emb_gate = MiniLMLogRegTemporalGate(emb_clf, embedding_fn=ef)
    emb_gate.save(MODELS_DIR / "gate_minilm_logreg.joblib")
    results.append(_evaluate("minilm_logreg", y_val, emb_probs, emb_ms))

    OUT_JSON.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print("\n=== TEMPORAL GATE CLASSIFIER BENCHMARK (held-out val, n=200) ===")
    for row in results:
        print(
            f"  {row['classifier']:<15} | acc={row['accuracy']:.3f} "
            f"prec={row['precision']:.3f} rec={row['recall']:.3f} "
            f"f1={row['f1']:.3f} auc={row['roc_auc']:.3f} | {row['avg_infer_ms']:.2f} ms/turn"
        )
    print(f"\nSaved report to {OUT_JSON}")


if __name__ == "__main__":
    main()
