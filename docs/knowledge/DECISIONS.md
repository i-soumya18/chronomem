# Architecture Decision Records (ADRs)

## ADR-001: Unified Multi-Backend LLM Abstraction
- **Date:** 2026-12-19
- **Status:** Accepted
- **Context:** Experiments need to run interchangeably on Gemini API / Vertex AI, OpenAI API, or a local OpenAI-compatible model server (e.g., Unsloth / vLLM / Ollama). Benchmarks require holding the LLM identical across architectures A, B, C, and D.
- **Decision:** Define a minimal `LLMProvider` protocol returning standardized `LLMResponse` (text, token counts, latency). Provide lazy-imported adapters for:
  - `gemini` (`google-genai` >= 3.8.0 Interactions API, API-key or Vertex AI mode)
  - `openai` (`openai` >= 1.40.0 Chat Completions API)
  - `local` (OpenAI-compatible HTTP endpoint via `CHRONOMEM_LOCAL_BASE_URL` for Unsloth / vLLM / Ollama)
  - `mock` (deterministic zero-cost backend for unit tests & dry runs)
- **Consequences:** Switching backends is a single env var change (`CHRONOMEM_LLM_PROVIDER`); optional SDK dependencies are only required for the chosen backend.

## ADR-002: Hybrid Storage (SQLite Temporal Store + Optional ChromaDB)
- **Date:** 2026-12-19
- **Status:** Accepted
- **Context:** Dense vector similarity cannot encode validity intervals (`valid_from`, `valid_until`), temporary vs. permanent flags, or supersession chains.
- **Decision:** Keep structured temporal state in `SQLiteTemporalStore` (zero external dependencies via stdlib `sqlite3`) and keep `ChromaVectorStore` (`all-MiniLM-L6-v2`) lazy-loaded behind the `.[memory]` extra.
- **Consequences:** Core repo and tests run instantaneously without heavy ML downloads; vector RAG installs cleanly via the optional `.[memory]` extra.
