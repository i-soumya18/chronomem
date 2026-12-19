# Contributing to ChronoMem

Thank you for contributing to ChronoMem! This project prioritizes reproducible, honest evaluation over cherry-picked benchmark scores.

## Local Setup

```bash
git clone https://github.com/i-soumya18/chronomem.git
cd chronomem
uv venv
uv pip install -e ".[dev]"
# Optional extras: .[gemini] .[openai] .[memory] .[agent] .[dashboard] .[ml] .[all]
```

Copy `.env.example` to `.env` if you plan to run live LLM benchmarks (offline tests use the built-in `mock` provider and need no API keys).

## Verification Commands

Run these before opening a pull request:

```bash
.venv/bin/ruff check dashboard/app.py src tests
.venv/bin/python -m py_compile dashboard/app.py
.venv/bin/pytest -v
```

## Adding a Memory Architecture

1. Subclass `MemoryArchitecture` in `src/chronomem/architectures/`.
2. Implement `reset()`, `ingest(turns)`, and `answer(question, query_timestamp=...)`.
3. Register it in `ARCHITECTURE_CLASSES` inside `src/chronomem/architectures/__init__.py` and update `ArchitectureID` in `src/chronomem/schemas.py`.
4. Track **both** write-time ingestion tokens/latency and read-time query tokens/latency so comparisons remain honest.
5. Add deterministic unit tests under `tests/` using `MockLLMProvider` or an in-memory store double.

## Adding Evaluation Cases or Categories

- Update the deterministic generator (`scripts/generate_dataset.py` or `scripts/generate_dataset_v2.py`) with a fixed seed so datasets remain reproducible.
- Validate dataset invariants (unique `case_id`, category counts, distractor turns, schema validation) in `tests/`.
- Keep all datasets synthetic and free of personal data or real user conversations.

## Pull Request Checklist

- [ ] No secrets, `.env` values, private tunnel URLs, local filesystem paths, or personal data in diffs.
- [ ] `ruff check`, `py_compile`, and `pytest -v` pass cleanly.
- [ ] Any reported benchmark numbers specify exact model IDs, judge configuration, dataset file, and sample size (`n`).
- [ ] Limitations, regressions, and ingestion vs. inference cost trade-offs are reported transparently.
