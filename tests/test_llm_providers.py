"""Unit tests for ChronoMem's configurable multi-backend LLM layer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from chronomem.config import Settings
from chronomem.llm import (
    GeminiProvider,
    LocalOpenAIProvider,
    MockLLMProvider,
    OpenAIProvider,
    create_llm_provider,
)


def test_settings_resolves_default_models_per_provider() -> None:
    s = Settings(
        _env_file=None,
        CHRONOMEM_GEMINI_MODEL="gemini-4-hydrogen",
        CHRONOMEM_OPENAI_MODEL="gpt-4o-mini",
        CHRONOMEM_LOCAL_MODEL="qwen-unsloth",
    )
    assert s.resolved_model("gemini") == "gemini-4-hydrogen"
    assert s.resolved_model("openai") == "gpt-4o-mini"
    assert s.resolved_model("local") == "qwen-unsloth"
    assert s.resolved_model("mock") == "mock-deterministic-v1"

    s_override = Settings(_env_file=None, CHRONOMEM_LLM_MODEL="custom-model")
    assert s_override.resolved_model("gemini") == "custom-model"
    assert s_override.resolved_model("openai") == "custom-model"
    assert s_override.resolved_model("local") == "custom-model"


def test_gemini_provider_calls_interactions_api_and_maps_usage() -> None:
    captured: dict[str, object] = {}

    class FakeInteractions:
        def create(self, **kwargs: object) -> object:
            captured.update(kwargs)
            return SimpleNamespace(
                output_text="Bhubaneswar",
                usage=SimpleNamespace(
                    total_input_tokens=42,
                    total_output_tokens=3,
                    total_tokens=45,
                    total_thought_tokens=0,
                    total_cached_tokens=0,
                ),
            )

    fake_client = SimpleNamespace(interactions=FakeInteractions())
    settings = Settings(
        _env_file=None,
        CHRONOMEM_LLM_PROVIDER="gemini",
        CHRONOMEM_GEMINI_VERTEXAI=False,
        CHRONOMEM_GEMINI_MODEL="gemini-4-hydrogen",
    )
    provider = GeminiProvider(settings, client=fake_client)

    resp = provider.generate("Where do I live?", system_instruction="Be brief.")
    assert resp.text == "Bhubaneswar"
    assert resp.provider == "gemini"
    assert resp.model == "gemini-4-hydrogen"
    assert resp.input_tokens == 42
    assert resp.output_tokens == 3
    assert resp.total_tokens == 45
    assert captured["store"] is False
    assert captured["system_instruction"] == "Be brief."


def test_gemini_provider_vertexai_mode_calls_generate_content() -> None:
    captured: dict[str, object] = {}

    class FakeModels:
        def generate_content(self, **kwargs: object) -> object:
            captured.update(kwargs)
            return SimpleNamespace(
                text="Bhubaneswar",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=20,
                    candidates_token_count=2,
                    total_token_count=22,
                ),
            )

    fake_client = SimpleNamespace(models=FakeModels())
    settings = Settings(
        _env_file=None,
        CHRONOMEM_LLM_PROVIDER="gemini",
        CHRONOMEM_GEMINI_VERTEXAI=True,
        CHRONOMEM_GEMINI_MODEL="gemini-3.8-flash",
    )
    provider = GeminiProvider(settings, client=fake_client)

    resp = provider.generate("Where do I live?", system_instruction="Be brief.")
    assert resp.text == "Bhubaneswar"
    assert resp.model == "gemini-3.8-flash"
    assert resp.total_tokens == 22
    assert resp.raw_metadata["vertexai"] is True
    assert captured["model"] == "gemini-3.8-flash"
    assert captured["config"]["system_instruction"] == "Be brief."


def test_openai_and_local_providers_share_chat_completions_contract() -> None:
    calls: list[dict[str, object]] = []

    class FakeCompletions:
        def create(self, **kwargs: object) -> object:
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Bhubaneswar"))],
                usage=SimpleNamespace(prompt_tokens=30, completion_tokens=2, total_tokens=32),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    settings = Settings(
        _env_file=None,
        OPENAI_API_KEY="sk-test",
        CHRONOMEM_LOCAL_BASE_URL="http://172.20.0.1:8000/v1",
        CHRONOMEM_LOCAL_MODEL="unsloth/qwen-local",
    )

    openai_p = OpenAIProvider(settings, client=fake_client)
    local_p = LocalOpenAIProvider(settings, client=fake_client)

    r1 = openai_p.generate("Where do I live?", system_instruction="System")
    r2 = local_p.generate("Where do I live?")

    assert r1.provider == "openai" and r1.total_tokens == 32
    assert r2.provider == "local" and r2.model == "unsloth/qwen-local"
    assert r2.raw_metadata["base_url"] == "http://172.20.0.1:8000/v1"
    assert calls[0]["messages"][0] == {"role": "system", "content": "System"}


def test_openai_provider_requires_api_key_without_injected_client() -> None:
    settings = Settings(_env_file=None, OPENAI_API_KEY="")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIProvider(settings)


def test_factory_creates_mock_provider() -> None:
    settings = Settings(_env_file=None, CHRONOMEM_LLM_PROVIDER="mock")
    provider = create_llm_provider(settings)
    assert isinstance(provider, MockLLMProvider)
    resp = provider.generate("hello world")
    assert resp.total_tokens > 0
