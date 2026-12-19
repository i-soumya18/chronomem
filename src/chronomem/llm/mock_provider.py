"""Deterministic offline LLM provider for unit tests and benchmark dry runs."""

from __future__ import annotations

from chronomem.llm.base import LLMResponse


def _approx_tokens(text: str) -> int:
    return max(1, len(text.split())) if text.strip() else 0


class MockLLMProvider:
    """Zero-cost deterministic provider for verifying pipelines without API calls."""

    provider_name = "mock"

    def __init__(
        self,
        model_name: str = "mock-deterministic-v1",
        default_reply: str | None = None,
    ) -> None:
        self.model_name = model_name
        self._default_reply = default_reply
        self.calls: list[dict[str, str | None]] = []

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append({"prompt": prompt, "system_instruction": system_instruction})
        reply = (
            self._default_reply
            if self._default_reply is not None
            else "[MOCK_RESPONSE] Dry-run pipeline check succeeded."
        )
        in_tok = _approx_tokens(f"{system_instruction or ''} {prompt}")
        out_tok = _approx_tokens(reply)
        return LLMResponse(
            text=reply,
            model=self.model_name,
            provider=self.provider_name,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            latency_ms=0.1,
        )
