"""Architecture A: Full conversation history passed directly to the LLM."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from chronomem.architectures.base import SYSTEM_PROMPT, MemoryArchitecture
from chronomem.schemas import ArchitectureID, ConversationTurn, MemoryPrediction


class FullHistoryArchitecture(MemoryArchitecture):
    """Baseline A: concatenates the entire timestamped conversation history."""

    architecture_id: ArchitectureID = "A_full_history"

    def __init__(self, llm, settings) -> None:  # type: ignore[no-untyped-def]
        super().__init__(llm, settings)
        self._turns: list[ConversationTurn] = []

    def reset(self) -> None:
        self._turns = []

    def ingest(self, turns: Sequence[ConversationTurn]) -> None:
        self._turns.extend(sorted(turns, key=lambda t: t.timestamp))

    def answer(self, question: str, *, query_timestamp: datetime) -> MemoryPrediction:
        formatted_history = "\n".join(
            f"[{t.timestamp.isoformat()}] {t.role.upper()}: {t.content}" for t in self._turns
        )
        prompt = (
            f"Conversation history:\n{formatted_history}\n\n"
            f"Current date/time: {query_timestamp.isoformat()}\n"
            f"Question: {question}\n"
            "Answer concisely and accurately."
        )
        resp = self.llm.generate(prompt, system_instruction=SYSTEM_PROMPT)
        cost = self.settings.estimate_cost_usd(resp.input_tokens, resp.output_tokens)
        return MemoryPrediction(
            answer=resp.text,
            retrieved_memories=[t.content for t in self._turns],
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            total_tokens=resp.total_tokens,
            latency_ms=resp.latency_ms,
            cost_usd=cost,
        )
