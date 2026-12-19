"""Application settings loaded from environment variables or .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProviderName = Literal["gemini", "openai", "local", "mock"]


class Settings(BaseSettings):
    """Central configuration for ChronoMem experiments.

    All four memory architectures share the same resolved LLM provider and model
    so benchmark comparisons stay controlled.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # --- Active LLM selection ---
    llm_provider: LLMProviderName = Field(default="gemini", alias="CHRONOMEM_LLM_PROVIDER")
    llm_model: str = Field(default="", alias="CHRONOMEM_LLM_MODEL")
    llm_temperature: float = Field(default=0.0, alias="CHRONOMEM_LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=1024, alias="CHRONOMEM_LLM_MAX_TOKENS")
    llm_timeout_s: float = Field(default=60.0, alias="CHRONOMEM_LLM_TIMEOUT_S")

    # --- Option 1: Gemini API / Vertex AI (google-genai) ---
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_vertexai: bool = Field(default=True, alias="CHRONOMEM_GEMINI_VERTEXAI")
    google_cloud_project: str = Field(default="", alias="GOOGLE_CLOUD_PROJECT")
    google_cloud_location: str = Field(default="us-central1", alias="GOOGLE_CLOUD_LOCATION")
    gemini_model: str = Field(default="gemini-3.8-flash", alias="CHRONOMEM_GEMINI_MODEL")

    # --- Option 2: OpenAI API ---
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="CHRONOMEM_OPENAI_MODEL")

    # --- Option 3: Local Unsloth API server (OpenAI-compatible) ---
    local_base_url: str = Field(
        default="http://127.0.0.1:8888/v1", alias="CHRONOMEM_LOCAL_BASE_URL"
    )
    local_api_key: str = Field(default="local-no-key", alias="CHRONOMEM_LOCAL_API_KEY")
    local_model: str = Field(
        default="unsloth/Qwen3.5-4B-GGUF:UD-Q2_K_XL", alias="CHRONOMEM_LOCAL_MODEL"
    )

    # --- Embeddings & Storage ---
    embedding_model: str = Field(default="all-MiniLM-L6-v2", alias="CHRONOMEM_EMBEDDING_MODEL")
    sqlite_path: Path = Field(default=Path("data/chronomem.db"), alias="CHRONOMEM_SQLITE_PATH")
    chroma_path: Path = Field(default=Path("data/chroma"), alias="CHRONOMEM_CHROMA_PATH")
    results_dir: Path = Field(default=Path("results"), alias="CHRONOMEM_RESULTS_DIR")

    # --- Cost accounting (USD per 1M tokens) ---
    input_cost_per_1m: float = Field(default=0.0, alias="CHRONOMEM_INPUT_COST_PER_1M")
    output_cost_per_1m: float = Field(default=0.0, alias="CHRONOMEM_OUTPUT_COST_PER_1M")

    def resolved_model(self, provider: LLMProviderName | None = None) -> str:
        """Return the effective model identifier for the chosen provider."""
        if self.llm_model:
            return self.llm_model
        active = provider or self.llm_provider
        if active == "gemini":
            return self.gemini_model
        if active == "openai":
            return self.openai_model
        if active == "local":
            return self.local_model
        return "mock-deterministic-v1"

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate query cost in USD from configured per-1M-token rates."""
        return (
            (input_tokens / 1_000_000) * self.input_cost_per_1m
            + (output_tokens / 1_000_000) * self.output_cost_per_1m
        )


def load_settings(**overrides: object) -> Settings:
    """Load settings from environment/.env with optional keyword overrides."""
    return Settings(**overrides)  # type: ignore[arg-type]
