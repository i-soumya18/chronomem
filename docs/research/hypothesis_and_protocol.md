# Hypothesis & Experimental Protocol

## Research Question
> **When should AI agents forget?**  
> Can an agent distinguish permanent updates, temporary states, cancellations, historical queries, and unresolvable conflicts?

## Hypothesis
Explicit temporal validity and conflict detection (Architecture D) can reduce stale-memory errors while maintaining historical knowledge and reasonable inference costs compared to full history (A), vector RAG (B), and recency-weighted RAG (C).

## Controlled Variables
- **Underlying LLM:** Identical `CHRONOMEM_LLM_PROVIDER` and `CHRONOMEM_LLM_MODEL` across A, B, C, D within each benchmark run.
- **Decoding:** `temperature=0.0`, identical `max_tokens`.
- **Dataset:** Identical 100-case JSONL suite evaluated per architecture with `reset()` called before every case.
- **Embeddings:** `all-MiniLM-L6-v2` shared across B and C (and D's semantic fallback).

## Independent Variable: Memory Architecture
1. **A (`A_full_history`)**: Entire timestamped conversation passed verbatim.
2. **B (`B_vector_rag`)**: Top-k dense vector retrieval (ChromaDB) without temporal weighting or validity.
3. **C (`C_recency_rag`)**: Top-k dense vector retrieval re-ranked with exponential recency decay.
4. **D (`D_temporal_memory`)**: Extraction -> conflict detection -> SQLite temporal store (`active`, `superseded`, `temporary`, `cancelled`, `conflicted`) -> validity check -> recheck/clarify or grounded answer.

## Dependent Metrics
- Answer accuracy
- Stale memory usage rate (for non-historical queries)
- Conflict detection accuracy
- Input / output / total token consumption
- Wall-clock latency (ms)
- Estimated cost per query (USD)

## 100-Case Dataset Mix (Target)
| Category | Target Cases |
| --- | --- |
| `changing_preferences` | 15 |
| `relocation_and_travel` | 15 |
| `cancelled_appointments` | 15 |
| `updated_requirements` | 15 |
| `contradictory_instructions` | 15 |
| `historical_retrieval` | 15 |
| `unresolvable_conflict` | 10 |
| **Total** | **100** |
