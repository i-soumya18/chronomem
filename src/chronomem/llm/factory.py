"""Factory for instantiating the configured LLM backend."""

from __future__ import annotations

from chronomem.config import LLMProviderName, Settings
from chronomem.llm.base import LLMProvider
from chronomem.llm.gemini_provider import GeminiProvider
from chronomem.llm.mock_provider import MockLLMProvider
from chronomem.llm.openai_provider import LocalOpenAIProvider, OpenAIProvider


def create_llm_provider(
    settings: Settings,
    *,
    provider_override: LLMProviderName | None = None,
) -> LLMProvider:
    """Return a configured LLMProvider instance matching settings or override."""
    provider = provider_override or settings.llm_provider
    if provider == "gemini":
        return GeminiProvider(settings)
    if provider == "openai":
        return OpenAIProvider(settings)
    if provider == "local":
        return LocalOpenAIProvider(settings)
    if provider == "mock":
        return MockLLMProvider(model_name=settings.resolved_model("mock"))
    raise ValueError(
        f"Unsupported LLM provider {provider!r}. Expected one of: gemini, openai, local, mock."
    )
