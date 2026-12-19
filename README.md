# ChronoMem — Time-Aware Memory for AI Agents

> **Research Question:** *When should AI agents forget?*  
> Engineering long-term memory for AI agents in a changing world.

**Hypothesis:** Explicit temporal validity and conflict detection can reduce stale-memory errors while maintaining historical knowledge and reasonable inference costs.

---

## Architectures Benchmarked

| ID | Architecture | Approach |
| --- | --- | --- |
| **A** | `full_history` | Full conversation history passed to the LLM |
| **B** | `vector_rag` | Traditional dense vector RAG (`all-MiniLM-L6-v2` + ChromaDB) |
| **C** | `recency_rag` | Recency-weighted vector RAG |
| **D** | `temporal_memory` | Temporal memory store (SQLite) + conflict detection + validity check |

## Evaluation Categories (Target: 100 Synthetic Cases)

1. Changing personal preferences
2. Relocation and temporary travel
3. Cancelled appointments
4. Updated project requirements
5. Contradictory instructions
6. Historical information retrieval
7. Unresolvable conflicts

## Configurable LLM Backends

ChronoMem uses a single provider abstraction (`src/chronomem/llm/`) so all four architectures run against the **exact same LLM** for fair benchmarking:

| Provider (`CHRONOMEM_LLM_PROVIDER`) | Backend | Optional Extra |
| --- | --- | --- |
| `gemini` | Gemini API or Vertex AI (`google-genai` Interactions API) | `.[gemini]` |
| `openai` | OpenAI API (`openai`) | `.[openai]` |
| `local` | Local Unsloth / vLLM / Ollama / LM Studio (OpenAI-compatible endpoint on Windows host) | `.[openai]` |
| `mock` | Deterministic offline stub for unit tests & dry runs | *(none)* |

## Quick Start

```bash
# 1. Create venv & install dev + desired extras with uv
uv venv
uv pip install -e ".[dev]"
# Optional extras: .[gemini] .[openai] .[memory] .[agent] .[dashboard] .[all]

# 2. Configure environment
cp .env.example .env

# 3. Verify setup & tests
uv run pytest

# 4. Run a dry-run benchmark check on sample dataset
uv run chronomem-bench --provider mock --dataset data/sample_eval.jsonl
```

## Project Layout

```text
chronomem/
├── src/chronomem/
│   ├── config.py              # Pydantic settings for all 3 LLM backends & paths
│   ├── schemas.py             # TemporalFact, ConversationTurn, EvalCase, BenchmarkResult
│   ├── cli.py                 # Benchmark CLI entrypoint
│   ├── llm/                   # Unified provider abstraction (gemini, openai, local, mock)
│   ├── storage/               # SQLite temporal store, ChromaDB vector store, embeddings
│   ├── architectures/         # Interfaces & scaffolds for A, B, C, D
│   └── evaluation/            # Metrics, cost/latency accounting, benchmark runner
├── data/
│   └── sample_eval.jsonl      # Seed evaluation examples (expand to 100 cases on Sunday)
├── dashboard/
│   └── app.py                 # Streamlit dashboard placeholder
├── docs/
│   ├── research/              # Papers, hypothesis, weekend schedule & notes
│   └── knowledge/             # ADRs & experiment log
├── results/                   # Benchmark JSON/CSV outputs (gitignored)
└── tests/                     # Unit tests
```

## Research Docs

See [docs/research/literature_review.md](docs/research/literature_review.md) for the four primary-source arXiv papers and [docs/research/hypothesis_and_protocol.md](docs/research/hypothesis_and_protocol.md) for the controlled benchmark protocol.

## License

MIT
