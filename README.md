# ChronoMem — Time-Aware Memory for AI Agents

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/i-soumya18/chronomem/actions/workflows/ci.yml/badge.svg)](https://github.com/i-soumya18/chronomem/actions/workflows/ci.yml)

> **Research Question:** *When should AI agents forget?*  
> Reproducible empirical benchmark comparing full history, vector RAG, recency-weighted RAG, and temporal memory with conflict detection across changing facts, temporary states, cancellations, historical queries, and unresolvable conflicts.

---

## Headline Results (`n = 100` per architecture)

*Generator: `openai` (`gpt-6-luna`) | Fixed cross-family judge: `gemini` (`gemini-3.8-flash`) | Judge parse failures: `0.0%` (`0/400`)*

| Architecture | Answer Acc | Stale Rate | Conflict Acc | Avg Tokens *(incl. ingest)* | Avg Latency *(combined)* |
| --- | ---: | ---: | ---: | ---: | ---: |
| `A_full_history` | 79.0% | 0.0% | 85.0% | 343.2 | 2,937 ms |
| `B_vector_rag` | 82.0% | 0.0% | 87.0% | **309.7** | **2,905 ms** |
| `C_recency_rag` | 74.0% | 3.0% | 85.0% | 319.8 | 2,918 ms |
| **`D_temporal_memory`** | **96.0%** | **0.0%** | **96.0%** | 3,072.5 | 26,404 ms |

**Hypothesis Verdict — *Partially Supported*:** Explicit temporal validity and conflict detection (`D`) achieved **+14.0 pp** over `B_vector_rag` (exact McNemar `p = 5.19e-4`) and **100%** historical retention (`15/15`). Because `A`, `B`, and `D` all measured **0.0%** stale-memory endorsements (`C` regressed to `3.0%`), `D`'s strongest demonstrated advantage is handling **unresolvable conflicts (`90.0%` vs. `0–10%`)** and **cancelled appointments (`86.7%` vs. `13.3–40.0%`)**. However, unamortized **write-time ingestion** added **9.92× tokens / 9.09× latency** on short `6.43`-turn histories (estimated amortization: `1.45×` at `N = 20` and `1.18×` at `N = 50` reads/write using `B` as a query-time proxy — not a measured proof that `D` matches `B`'s query latency). The earlier 14-case cross-model slice (`matrix_v2`, pre-`8b3ba85`) showed `D` trailing `B` on `gemini-3.8-flash` and `unsloth/Qwen3.5-4B-GGUF:UD-Q2_K_XL` and predates the predicate-normalization fix, so updated cross-model performance remains untested.

See full forensics, Cohen's κ judge calibration (`168` predictions / `504` verdicts), amortization math, and all 6 documented limitations in:
- [docs/publish/article_beyond_rag.md](docs/publish/article_beyond_rag.md) — Publication article
- [docs/research/evaluation_audit.md](docs/research/evaluation_audit.md) — Programmatically verified evaluation audit
- [docs/research/hypothesis_and_protocol.md](docs/research/hypothesis_and_protocol.md) — Experimental protocol & configs
- [docs/research/literature_review.md](docs/research/literature_review.md) — Primary-source literature notes

---

## Architectures Benchmarked

| ID | Architecture | Approach |
| --- | --- | --- |
| **A** | `A_full_history` | Full timestamped conversation history passed verbatim |
| **B** | `B_vector_rag` | Dense vector RAG (`all-MiniLM-L6-v2` ONNX + ChromaDB, `top_k=5`) |
| **C** | `C_recency_rag` | Vector RAG with exponential recency decay (`half_life=30d`, `weight=0.5`) |
| **D** | `D_temporal_memory` | Fact extraction → conflict detection → SQLite lifecycle store + ChromaDB → validity check → recheck/clarify |

## Configurable LLM Backends

All four architectures use the **exact same active LLM** via `src/chronomem/llm/`:

| Provider (`CHRONOMEM_LLM_PROVIDER`) | Backend | Optional Extra |
| --- | --- | --- |
| `gemini` | Vertex AI Express (`vertexai=True` + API key) or Gemini API (`google-genai`) | `.[gemini]` |
| `openai` | OpenAI API (`openai`) | `.[openai]` |
| `local` | Local OpenAI-compatible server (Unsloth / vLLM / Ollama / LM Studio) | `.[openai]` |
| `mock` | Deterministic offline stub for unit tests & dry runs | *(none)* |

## Quick Start

```bash
# 1. Create venv & install dev + desired extras with uv
uv venv
uv pip install -e ".[dev]"
# Optional extras: .[gemini] .[openai] .[memory] .[agent] .[dashboard] .[ml] .[all]

# 2. Configure environment (never commit .env)
cp .env.example .env

# 3. Verify lint & tests (offline — no API keys needed)
.venv/bin/ruff check dashboard/app.py src tests
.venv/bin/pytest -v

# 4. Run a dry-run benchmark
.venv/bin/chronomem-bench --provider mock --dataset data/sample_eval.jsonl

# 5. Launch the interactive Streamlit dashboard
uv pip install -e ".[dashboard]"
.venv/bin/streamlit run dashboard/app.py
```

### Deploy on Streamlit Community Cloud

The repo includes [requirements.txt](requirements.txt), [.streamlit/config.toml](.streamlit/config.toml), and published read-only artifacts under `results/full_100/` and `results/matrix_v2/` (no secrets required). Connect `i-soumya18/chronomem` on [share.streamlit.io](https://share.streamlit.io/) with main file path `dashboard/app.py`.

---

## Project Layout

```text
chronomem/
├── .github/workflows/ci.yml   # GitHub Actions lint + pytest CI (Python 3.11/3.12)
├── src/chronomem/
│   ├── config.py              # Pydantic settings for LLM backends & storage paths
│   ├── schemas.py             # ConversationTurn, TemporalFact, EvalCase, EvalResultRecord
│   ├── cli.py                 # Benchmark CLI entrypoint
│   ├── llm/                   # Unified provider abstraction (gemini, openai, local, mock)
│   ├── storage/               # SQLite temporal store & ChromaDB ONNX vector store
│   ├── architectures/         # Implementations for A, B, C, and D
│   ├── classifier/            # Experimental ML temporal gate classifiers
│   └── evaluation/            # Metrics, LLMJudge, benchmark runner
├── dashboard/app.py           # Interactive 5-tab Streamlit + Altair dashboard
├── data/                      # Reproducible synthetic JSONL datasets
├── docs/
│   ├── publish/               # Publication research article
│   ├── research/              # Evaluation audit, protocol, literature review
│   └── knowledge/             # Architecture Decision Records (ADRs)
├── results/                   # Published benchmark JSON/CSV artifacts (zero secrets)
├── scripts/                   # Dataset generators, matrix runner, ablation scripts
└── tests/                     # Automated unit & invariant test suite
```

## Contributing, Security & Citation

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- **Security:** Report vulnerabilities or credential concerns via [SECURITY.md](SECURITY.md).
- **License:** [MIT License](LICENSE).

```bibtex
@software{chronomem2026,
  author  = {i-soumya18},
  title   = {ChronoMem: Time-Aware Memory for AI Agents},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/i-soumya18/chronomem},
  license = {MIT}
}
```
