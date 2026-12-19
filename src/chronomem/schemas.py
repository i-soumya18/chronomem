"""Core data schemas for conversations, temporal facts, evaluation cases, and results."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

ArchitectureID = Literal["A_full_history", "B_vector_rag", "C_recency_rag", "D_temporal_memory"]

EvalCategory = Literal[
    "changing_preferences",
    "relocation_and_travel",
    "cancelled_appointments",
    "updated_requirements",
    "contradictory_instructions",
    "historical_retrieval",
    "unresolvable_conflict",
]

FactStatus = Literal["active", "superseded", "temporary", "cancelled", "conflicted"]


class ConversationTurn(BaseModel):
    """A single timestamped turn in a user-agent conversation history."""

    turn_id: str
    timestamp: datetime
    role: Literal["user", "assistant"] = "user"
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class TemporalFact(BaseModel):
    """Structured memory entry tracked by the temporal SQLite store."""

    fact_id: str
    subject: str = "user"
    predicate: str
    value: str
    observed_at: datetime
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    status: FactStatus = "active"
    is_temporary: bool = False
    supersedes_fact_id: str | None = None
    source_turn_id: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    raw_text: str = ""


class EvalCase(BaseModel):
    """One synthetic benchmark test case shared identically across all architectures."""

    case_id: str
    category: EvalCategory
    query_timestamp: datetime
    history: list[ConversationTurn]
    question: str
    expected_answer: str
    expected_keywords: list[str] = Field(default_factory=list)
    stale_values: list[str] = Field(default_factory=list)
    has_conflict: bool = False
    is_historical_query: bool = False
    notes: str = ""


class MemoryPrediction(BaseModel):
    """Structured output returned by a memory architecture for a single query."""

    answer: str
    retrieved_memories: list[str] = Field(default_factory=list)
    detected_conflict: bool = False
    needs_recheck: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalResultRecord(BaseModel):
    """Per-case scored record produced by the benchmark runner."""

    case_id: str
    category: EvalCategory
    architecture: ArchitectureID
    provider: str
    model: str
    question: str
    expected_answer: str
    predicted_answer: str
    is_correct: bool
    used_stale_memory: bool
    expected_conflict: bool
    detected_conflict: bool
    conflict_correct: bool
    needs_recheck: bool
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float
    ingestion_tokens: int = 0
    query_tokens: int = 0
    ingestion_latency_ms: float = 0.0
    query_latency_ms: float = 0.0
    skipped_extraction_turns: int = 0
    cost_usd: float
    judge_used: bool = False
    judge_parse_failed: bool = False
    judge_reasoning: str = ""
    judge_tokens: int = 0
