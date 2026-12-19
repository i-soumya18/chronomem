"""Gemini API and Vertex AI provider built on the official google-genai SDK."""

from __future__ import annotations

import time
from typing import Any

from chronomem.config import Settings
from chronomem.llm.base import LLMResponse


class GeminiProvider:
    """Calls Vertex AI Express (api_key + vertexai=True) or standard Gemini API."""

    provider_name = "gemini"

    def __init__(self, settings: Settings, *, client: Any | None = None) -> None:
        self._settings = settings
        self.model_name = settings.resolved_model("gemini")

        if client is not None:
            self._client = client
            return

        try:
            from google import genai
        except ImportError as exc:
            raise ImportError(
                "Gemini/Vertex backend requires `google-genai>=3.8.0`. "
                'Install with: uv pip install -e ".[gemini]"'
            ) from exc

        api_key = (settings.google_api_key or settings.gemini_api_key).strip()
        if settings.gemini_vertexai:
            if api_key:
                # Vertex AI Express / API-key mode (https://aiplatform.googleapis.com/)
                self._client = genai.Client(vertexai=True, api_key=api_key)
            elif settings.google_cloud_project:
                # Standard ADC / project mode
                self._client = genai.Client(
                    vertexai=True,
                    project=settings.google_cloud_project,
                    location=settings.google_cloud_location,
                )
            else:
                raise ValueError(
                    "Set GOOGLE_API_KEY (or GEMINI_API_KEY) for Vertex AI Express mode, "
                    "or GOOGLE_CLOUD_PROJECT for ADC mode."
                )
        elif api_key:
            self._client = genai.Client(api_key=api_key)
        else:
            self._client = genai.Client()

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

        if self._settings.gemini_vertexai:
            return self._generate_content(
                prompt,
                system_instruction=system_instruction,
                temperature=temp,
                max_tokens=max_out,
            )
        return self._generate_interaction(
            prompt,
            system_instruction=system_instruction,
            temperature=temp,
            max_tokens=max_out,
        )

    def _generate_content(
        self,
        prompt: str,
        *,
        system_instruction: str | None,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        config: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if system_instruction:
            config["system_instruction"] = system_instruction

        start = time.perf_counter()
        response = self._client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=config,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        total_tokens = int(
            getattr(usage, "total_token_count", 0) or (input_tokens + output_tokens)
        )

        return LLMResponse(
            text=getattr(response, "text", None) or "",
            model=self.model_name,
            provider=self.provider_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            raw_metadata={"vertexai": True, "api_surface": "models.generate_content"},
        )

    def _generate_interaction(
        self,
        prompt: str,
        *,
        system_instruction: str | None,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "input": prompt,
            "store": False,
            "generation_config": {
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            },
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction

        start = time.perf_counter()
        interaction = self._client.interactions.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0

        usage = getattr(interaction, "usage", None)
        input_tokens = int(getattr(usage, "total_input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "total_output_tokens", 0) or 0)
        total_tokens = int(
            getattr(usage, "total_tokens", 0) or (input_tokens + output_tokens)
        )

        return LLMResponse(
            text=interaction.output_text or "",
            model=self.model_name,
            provider=self.provider_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            raw_metadata={
                "vertexai": False,
                "api_surface": "interactions.create",
                "thought_tokens": int(getattr(usage, "total_thought_tokens", 0) or 0),
                "cached_tokens": int(getattr(usage, "total_cached_tokens", 0) or 0),
            },
        )
