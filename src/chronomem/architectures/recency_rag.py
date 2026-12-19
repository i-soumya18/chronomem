"""Architecture C: Recency-weighted vector RAG."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from chronomem.architectures.base import MemoryArchitecture
from chronomem.schemas import ArchitectureID, ConversationTurn, MemoryPrediction


class RecencyWeightedRAGArchitecture(MemoryArchitecture):
    """Baseline C: combines semantic similarity with exponential recency decay."""

    architecture_id: ArchitectureID = "C_recency_rag"

    def __init__(  # type: ignore[no-untyped-def]
        self,
        llm,
        settings,
        *,
        top_k: int = 5,
        recency_half_life_days: float = 30.0,
    ) -> None:
        super().__init__(llm, settings)
        self.top_k = top_k
        self.recency_half_life_days = recency_half_life_days
        self._turns: list[ConversationTurn] = []

    def reset(self) -> None:
        self._turns = []

    def ingest(self, turns: Sequence[ConversationTurn]) -> None:
        self._turns.extend(turns)

    def answer(self, question: str, *, query_timestamp: datetime) -> MemoryPrediction:
        raise NotImplementedError(
            "Architecture C (recency-weighted RAG) is scheduled for Saturday 3 PM - 6 PM."
        )
