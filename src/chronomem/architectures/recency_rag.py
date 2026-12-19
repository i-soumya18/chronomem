"""Architecture C: Recency-weighted vector RAG."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from chronomem.architectures.base import SYSTEM_PROMPT, MemoryArchitecture
from chronomem.architectures.vector_rag import format_retrieved_context
from chronomem.config import Settings
from chronomem.llm.base import LLMProvider
from chronomem.schemas import ArchitectureID, ConversationTurn, MemoryPrediction
from chronomem.storage.vector_store import ChromaVectorStore, RetrievedDocument, VectorStore


def _ensure_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def compute_recency_score(
    doc: RetrievedDocument,
    *,
    query_timestamp: datetime,
    half_life_days: float,
    recency_weight: float,
) -> tuple[float, dict[str, Any]]:
    """Combine bounded semantic similarity with exponential time decay."""
    similarity = 1.0 / (1.0 + max(0.0, doc.distance))
    raw_ts = doc.metadata.get("timestamp")
    age_days = 0.0
    recency = 0.5
    if isinstance(raw_ts, str) and raw_ts:
        try:
            doc_dt = _ensure_utc(datetime.fromisoformat(raw_ts))
            q_dt = _ensure_utc(query_timestamp)
            age_days = max(0.0, (q_dt - doc_dt).total_seconds() / 86400.0)
            recency = 0.5 ** (age_days / max(half_life_days, 1e-6))
        except ValueError:
            age_days = 0.0
            recency = 0.5

    score = (1.0 - recency_weight) * similarity + recency_weight * recency
    details = {
        "doc_id": doc.doc_id,
        "timestamp": raw_ts,
        "distance": doc.distance,
        "similarity": round(similarity, 6),
        "age_days": round(age_days, 3),
        "recency": round(recency, 6),
        "score": round(score, 6),
    }
    return score, details


class RecencyWeightedRAGArchitecture(MemoryArchitecture):
    """Baseline C: combines semantic similarity with exponential recency decay."""

    architecture_id: ArchitectureID = "C_recency_rag"

    def __init__(
        self,
        llm: LLMProvider,
        settings: Settings,
        *,
        top_k: int = 5,
        recency_half_life_days: float = 30.0,
        recency_weight: float = 0.5,
        candidate_multiplier: int = 3,
        vector_store: VectorStore | None = None,
        collection_name: str = "chronomem_recency_rag",
    ) -> None:
        super().__init__(llm, settings)
        if not 0.0 <= recency_weight <= 1.0:
            raise ValueError("recency_weight must be between 0.0 and 1.0.")
        self.top_k = top_k
        self.recency_half_life_days = recency_half_life_days
        self.recency_weight = recency_weight
        self.candidate_multiplier = candidate_multiplier
        self._collection_name = collection_name
        self._vector_store: VectorStore | None = vector_store
        self._turns: list[ConversationTurn] = []

    def _store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = ChromaVectorStore(
                persist_dir=self.settings.chroma_path,
                collection_name=self._collection_name,
                embedding_model=self.settings.embedding_model,
            )
        return self._vector_store

    def reset(self) -> None:
        self._turns = []
        self._store().reset_collection()

    def ingest(self, turns: Sequence[ConversationTurn]) -> None:
        ordered = list(turns)
        if not ordered:
            return
        self._turns.extend(ordered)
        self._store().add_documents(
            ids=[t.turn_id for t in ordered],
            texts=[t.content for t in ordered],
            metadatas=[
                {
                    "turn_id": t.turn_id,
                    "timestamp": t.timestamp.isoformat(),
                    "role": t.role,
                }
                for t in ordered
            ],
        )

    def answer(self, question: str, *, query_timestamp: datetime) -> MemoryPrediction:
        candidate_k = max(self.top_k * self.candidate_multiplier, len(self._turns))
        candidates = self._store().search(question, top_k=candidate_k)
        scored = [
            (
                *compute_recency_score(
                    doc,
                    query_timestamp=query_timestamp,
                    half_life_days=self.recency_half_life_days,
                    recency_weight=self.recency_weight,
                ),
                doc,
            )
            for doc in candidates
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        top_items = scored[: self.top_k]
        top_docs = [item[2] for item in top_items]
        ranking = [item[1] for item in top_items]

        context = format_retrieved_context(top_docs)
        prompt = (
            f"Retrieved memories (ranked by semantic similarity and recency):\n{context}\n\n"
            f"Current date/time: {query_timestamp.isoformat()}\n"
            f"Question: {question}\n"
            "Answer concisely and accurately using the retrieved memories."
        )
        resp = self.llm.generate(prompt, system_instruction=SYSTEM_PROMPT)
        cost = self.settings.estimate_cost_usd(resp.input_tokens, resp.output_tokens)
        return MemoryPrediction(
            answer=resp.text,
            retrieved_memories=[d.text for d in top_docs],
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            total_tokens=resp.total_tokens,
            latency_ms=resp.latency_ms,
            cost_usd=cost,
            metadata={
                "top_k": self.top_k,
                "recency_half_life_days": self.recency_half_life_days,
                "recency_weight": self.recency_weight,
                "ranking": ranking,
            },
        )
