"""Shared interface implemented by all four ChronoMem memory architectures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime

from chronomem.config import Settings
from chronomem.llm.base import LLMProvider
from chronomem.schemas import ArchitectureID, ConversationTurn, MemoryPrediction

SYSTEM_PROMPT = (
    "You are a careful AI assistant answering questions from a user's conversation history. "
    "Distinguish permanent updates from temporary states, respect timestamps, and flag "
    "contradictions or missing certainty when appropriate."
)


class MemoryArchitecture(ABC):
    """Base contract so all architectures receive identical inputs and LLM settings."""

    architecture_id: ArchitectureID

    def __init__(self, llm: LLMProvider, settings: Settings) -> None:
        self.llm = llm
        self.settings = settings

    @abstractmethod
    def reset(self) -> None:
        """Clear all stored state before evaluating a new test case."""

    @abstractmethod
    def ingest(self, turns: Sequence[ConversationTurn]) -> None:
        """Load conversation turns into this architecture's memory store."""

    @abstractmethod
    def answer(self, question: str, *, query_timestamp: datetime) -> MemoryPrediction:
        """Retrieve relevant context, reason with the shared LLM, and return a prediction."""
