"""Lightweight temporal-processing gatekeeper classifiers for ChronoMem.

Predicts whether an incoming user turn contains mutable state, temporal updates,
temporary presence, cancellations, or contradictory instructions requiring LLM
extraction and SQLite temporal storage (vs. small talk / timeless trivia that can
skip expensive LLM extraction).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Protocol

import numpy as np


def _require_joblib() -> Any:
    try:
        import joblib
    except ImportError as exc:
        raise ImportError(
            'Saving/loading trained gate classifiers requires `joblib`. '
            'Install with: uv pip install -e ".[ml]"'
        ) from exc
    return joblib

_TEMPORAL_RULE_RE = re.compile(
    r"\b("
    r"live in|moved to|returned to|relocat\w*|visiting|temporar\w*|trip to|"
    r"this week|for a few days|conference in|"
    r"switched|changed|updated|prefer\w*|now use|instead of|no longer|"
    r"overrid\w*|replace\w*|new rule|requirement|deadline|budget|must be|always use|"
    r"cancel\w*|reschedul\w*|postpon\w*|appointment|scheduled|booked|meeting|"
    r"used to|previously|before|formerly|nowadays|from .+ to"
    r")\b",
    re.IGNORECASE,
)


class TemporalGate(Protocol):
    """Minimal contract shared by rule-based, TF-IDF, embedding, and DistilBERT gates."""

    name: str

    def predict_proba(self, text: str) -> float: ...

    def needs_temporal(self, text: str, *, threshold: float = 0.5) -> bool: ...


class RuleBasedTemporalGate:
    """Deterministic regex baseline for gating temporal extraction."""

    name = "rule_based"

    def predict_proba(self, text: str) -> float:
        return 1.0 if _TEMPORAL_RULE_RE.search(text) else 0.0

    def needs_temporal(self, text: str, *, threshold: float = 0.5) -> bool:
        return self.predict_proba(text) >= threshold


class TfidfLogRegTemporalGate:
    """Trained scikit-learn TF-IDF + LogisticRegression gatekeeper."""

    name = "tfidf_logreg"

    def __init__(self, pipeline: object) -> None:
        self._pipeline = pipeline

    @classmethod
    def load(cls, path: str | Path) -> TfidfLogRegTemporalGate:
        return cls(_require_joblib().load(path))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        _require_joblib().dump(self._pipeline, path)

    def predict_proba(self, text: str) -> float:
        return float(self._pipeline.predict_proba([text])[0][1])  # type: ignore[attr-defined]

    def needs_temporal(self, text: str, *, threshold: float = 0.5) -> bool:
        return self.predict_proba(text) >= threshold


class MiniLMLogRegTemporalGate:
    """ONNX `all-MiniLM-L6-v2` embeddings + LogisticRegression gatekeeper."""

    name = "minilm_logreg"

    def __init__(self, clf: object, embedding_fn: object | None = None) -> None:
        self._clf = clf
        if embedding_fn is None:
            from chromadb.utils import embedding_functions

            self._embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        else:
            self._embedding_fn = embedding_fn

    @classmethod
    def load(cls, path: str | Path, embedding_fn: object | None = None) -> MiniLMLogRegTemporalGate:
        return cls(_require_joblib().load(path), embedding_fn=embedding_fn)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        _require_joblib().dump(self._clf, path)

    def _embed(self, text: str) -> np.ndarray:
        vec = self._embedding_fn([text])  # type: ignore[operator]
        return np.asarray(vec, dtype=np.float32)

    def predict_proba(self, text: str) -> float:
        emb = self._embed(text)
        return float(self._clf.predict_proba(emb)[0][1])  # type: ignore[attr-defined]

    def needs_temporal(self, text: str, *, threshold: float = 0.5) -> bool:
        return self.predict_proba(text) >= threshold
