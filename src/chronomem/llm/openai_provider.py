"""OpenAI and OpenAI-compatible (Unsloth / vLLM / Ollama / LM Studio) providers."""

from __future__ import annotations

import time
from typing import Any

from chronomem.config import Settings
from chronomem.llm.base import LLMResponse


class OpenAICompatibleProvider:
    """Shared chat-completions adapter for OpenAI API and local Unsloth servers."""

    def __init__(
        self,
        settings: Settings,
        *,
        provider_name: str,
        model_name: str,
        api_key: str,
        base_url: str | None = None,
        client: Any | None = None,
    ) -> None:
        self._settings = settings
        self.provider_name = provider_name
        self.model_name = model_name
        self.base_url = base_url

        if client is not None:
            self._client = client
            return

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                f"{provider_name} backend requires `openai>=1.40.0`. "
                'Install with: uv pip install -e ".[openai]"'
            ) from exc

        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": settings.llm_timeout_s,
        }
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = OpenAI(**client_kwargs)

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        temp = self._settings.llm_temperature if temperature is None else temperature
        max_out = self._settings.llm_max_tokens if max_tokens is None else max_tokens

        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        request_kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temp,
        }
        if self.provider_name == "openai":
            request_kwargs["max_completion_tokens"] = max_out
        else:
            request_kwargs["max_tokens"] = max_out

        start = time.perf_counter()
        try:
            response = self._client.chat.completions.create(**request_kwargs)
        except Exception as exc:
            # Reasoning/next-gen OpenAI models (e.g. gpt-6-luna) only accept default temperature.
            if (
                self.provider_name == "openai"
                and "temperature" in request_kwargs
                and "temperature" in str(exc)
            ):
                request_kwargs.pop("temperature", None)
                response = self._client.chat.completions.create(**request_kwargs)
            else:
                raise
        latency_ms = (time.perf_counter() - start) * 1000.0

        text = ""
        if response.choices and response.choices[0].message:
            text = response.choices[0].message.content or ""

        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(
            getattr(usage, "total_tokens", 0) or (input_tokens + output_tokens)
        )

        return LLMResponse(
            text=text,
            model=self.model_name,
            provider=self.provider_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            raw_metadata={"base_url": self.base_url} if self.base_url else {},
        )


class OpenAIProvider(OpenAICompatibleProvider):
    """Official OpenAI API provider."""

    def __init__(self, settings: Settings, *, client: Any | None = None) -> None:
        if client is None and not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY must be set when CHRONOMEM_LLM_PROVIDER=openai.")
        super().__init__(
            settings,
            provider_name="openai",
            model_name=settings.resolved_model("openai"),
            api_key=settings.openai_api_key or "unused-with-injected-client",
            base_url=None,
            client=client,
        )


class LocalOpenAIProvider(OpenAICompatibleProvider):
    """Local OpenAI-compatible server (e.g. Unsloth / vLLM / Ollama on Windows host)."""

    def __init__(self, settings: Settings, *, client: Any | None = None) -> None:
        if not settings.local_base_url:
            raise ValueError(
                "CHRONOMEM_LOCAL_BASE_URL must be set when CHRONOMEM_LLM_PROVIDER=local."
            )
        super().__init__(
            settings,
            provider_name="local",
            model_name=settings.resolved_model("local"),
            api_key=settings.local_api_key or "local-no-key",
            base_url=settings.local_base_url,
            client=client,
        )
