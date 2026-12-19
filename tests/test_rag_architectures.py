"""Unit tests for B_vector_rag and C_recency_rag using an in-memory vector store double."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from chronomem.architectures import (
    RecencyWeightedRAGArchitecture,
    VectorRAGArchitecture,
)
from chronomem.config import Settings
from chronomem.llm import MockLLMProvider
from chronomem.schemas import ConversationTurn
from chronomem.storage import RetrievedDocument


class FakeVectorStore:
    """Deterministic in-memory stand-in for ChromaVectorStore."""

    def __init__(self, fixed_distances: dict[str, float]) -> None:
        self._fixed_distances = fixed_distances
        self._docs: dict[str, tuple[str, dict[str, Any]]] = {}

    def add_documents(
        self,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        metas = metadatas or [{} for _ in ids]
        for doc_id, text, meta in zip(ids, texts, metas, strict=False):
            self._docs[doc_id] = (text, meta)

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievedDocument]:
        docs = [
            RetrievedDocument(
                doc_id=doc_id,
                text=text,
                distance=self._fixed_distances.get(doc_id, 1.0),
                metadata=meta,
            )
            for doc_id, (text, meta) in self._docs.items()
        ]
        docs.sort(key=lambda d: d.distance)
        return docs[:top_k]

    def reset_collection(self) -> None:
        self._docs.clear()


def _sample_turns() -> list[ConversationTurn]:
    return [
        ConversationTurn(
            turn_id="t_old",
            timestamp=datetime(2026, 1, 10, tzinfo=UTC),
            role="user",
            content="I live in Bhubaneswar.",
        ),
        ConversationTurn(
            turn_id="t_mid",
            timestamp=datetime(2026, 3, 5, tzinfo=UTC),
            role="user",
            content="I moved to Noida.",
        ),
        ConversationTurn(
            turn_id="t_new",
            timestamp=datetime(2026, 12, 12, tzinfo=UTC),
            role="user",
            content="I'm temporarily visiting Bengaluru.",
        ),
    ]


def test_vector_rag_ranks_strictly_by_semantic_distance() -> None:
    settings = Settings(_env_file=None, CHRONOMEM_LLM_PROVIDER="mock")
    llm = MockLLMProvider()
    store = FakeVectorStore({"t_old": 0.1, "t_mid": 0.2, "t_new": 0.3})
    arch = VectorRAGArchitecture(llm, settings, top_k=2, vector_store=store)

    arch.reset()
    arch.ingest(_sample_turns())
    pred = arch.answer("Where do I live?", query_timestamp=datetime(2026, 12, 15, tzinfo=UTC))

    assert pred.retrieved_memories == ["I live in Bhubaneswar.", "I moved to Noida."]
    assert [r["doc_id"] for r in pred.metadata["ranking"]] == ["t_old", "t_mid"]
    assert pred.total_tokens > 0


def test_recency_rag_promotes_newer_memory_over_older_match() -> None:
    settings = Settings(_env_file=None, CHRONOMEM_LLM_PROVIDER="mock")
    llm = MockLLMProvider()
    # Older turn has slightly better semantic distance, but newer turn is 3 days old.
    store = FakeVectorStore({"t_old": 0.15, "t_mid": 0.25, "t_new": 0.30})
    arch = RecencyWeightedRAGArchitecture(
        llm,
        settings,
        top_k=2,
        recency_half_life_days=30.0,
        recency_weight=0.5,
        vector_store=store,
    )

    arch.reset()
    arch.ingest(_sample_turns())
    pred = arch.answer("Where do I live?", query_timestamp=datetime(2026, 12, 15, tzinfo=UTC))

    assert pred.retrieved_memories[0] == "I'm temporarily visiting Bengaluru."
    top_rank = pred.metadata["ranking"][0]
    assert top_rank["doc_id"] == "t_new"
    assert top_rank["age_days"] == pytest.approx(3.0, abs=0.01)
    assert top_rank["recency"] > 0.9


def test_rag_reset_clears_previous_case_state() -> None:
    settings = Settings(_env_file=None, CHRONOMEM_LLM_PROVIDER="mock")
    llm = MockLLMProvider()
    store = FakeVectorStore({"t_old": 0.1})
    arch = VectorRAGArchitecture(llm, settings, top_k=3, vector_store=store)

    arch.ingest(_sample_turns())
    arch.reset()
    pred = arch.answer("Where do I live?", query_timestamp=datetime(2026, 12, 15, tzinfo=UTC))
    assert pred.retrieved_memories == []


def test_recency_rag_rejects_invalid_weight() -> None:
    settings = Settings(_env_file=None, CHRONOMEM_LLM_PROVIDER="mock")
    with pytest.raises(ValueError, match="recency_weight"):
        RecencyWeightedRAGArchitecture(MockLLMProvider(), settings, recency_weight=1.5)
