"""Architecture B: Traditional dense vector RAG (ChromaDB + all-MiniLM-L6-v2)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from chronomem.architectures.base import MemoryArchitecture
from chronomem.schemas import ArchitectureID, ConversationTurn, MemoryPrediction


class VectorRAGArchitecture(MemoryArchitecture):
    """Baseline B: retrieves top-k semantically similar turns with no temporal validity."""

    architecture_id: ArchitectureID = "B_vector_rag"

    def __init__(self, llm, settings, *, top_k: int = 5) -> None:  # type: ignore[no-untyped-def]
        super().__init__(llm, settings)
        self.top_k = top_k
        self._turns: list[ConversationTurn] = []

    def reset(self) -> None:
        self._turns = []

    def ingest(self, turns: Sequence[ConversationTurn]) -> None:
        self._turns.extend(turns)

    def answer(self, question: str, *, query_timestamp: datetime) -> MemoryPrediction:
        raise NotImplementedError(
            "Architecture B (vector RAG) is scheduled for Saturday 3 PM - 6 PM. "
            "Wire ChromaVectorStore retrieval here."
        )
