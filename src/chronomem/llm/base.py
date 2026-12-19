"""Unified LLM provider interface for controlled cross-architecture benchmarking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(slots=True)
class LLMResponse:
    """Standardized response returned by every LLM backend."""

    text: str
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class LLMProvider(Protocol):
    """Minimal contract shared by Gemini, OpenAI, Local (Unsloth), and Mock backends."""

    provider_name: str
    model_name: str

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate a completion and report token usage and wall-clock latency."""
        ...
