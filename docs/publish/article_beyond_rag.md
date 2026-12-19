# Beyond RAG — Engineering Time-Aware Memory for Long-Running AI Agents

> **Research Question:** *When should AI agents forget?*  
> **Repository:** `chronomem`  
> **Benchmark:** 100 synthetic temporal-memory cases × 4 architectures, plus a 3-provider × 3-judge validation matrix (504 verdicts).

---

## 1. The Problem: Perfect Recall Isn't Truth

Imagine your personal AI assistant stores four conversations:

| Date | Message |
| --- | --- |
| January | *"I live in Bhubaneswar."* |
| March | *"I moved to Noida."* |
| June | *"I returned to Bhubaneswar."* |
| December | *"I'm temporarily visiting Bengaluru."* |

Now ask: **"Where do I live?"**

Standard vector RAG ranks memories by semantic similarity, not **temporal validity**. It treats a temporary weekend trip, a cancelled appointment, and an outdated address as equally true.

Three late-2026 preprints crystallized this exact failure mode:
- **Recall or Recheck?** (`arXiv:2611.37136`, Wang et al.): Across 513 tasks in 10 simulated mobile environments (Qwen3.8-Max), memory + device search reached **56.3%** task success vs. **29.2%** without persistent memory and **18.1%** without device search. Simple dense retrieval performed comparably to costlier LLM memory backends.
- **Multi-Agent Memory Inconsistency** (`arXiv:2611.22245`, Zhang et al.): Delegation improved retrieving both conflicting facts (**50.2% → 68.7%**) while *reducing* conflict detection (**16.2% → 13.2%**). Recall does not imply conflict awareness.
- **TRACE: Governing Memory Validity** (`arXiv:2609.33517`, Xiong et al.): Explores how returning agents determine which memories remain valid after environments evolve.
- **CTXAgent** (`arXiv:2610.34425`, Busch et al.): Frames context curation as a joint accuracy-and-token-cost problem.

---

## 2. Hypothesis & Architecture

**Hypothesis:** *Explicit temporal validity and conflict detection can reduce stale-memory errors while maintaining historical knowledge and reasonable inference costs.*

I built **ChronoMem** to compare four architectures against identical test cases and an identical underlying LLM:

| ID | Architecture | Approach |
| --- | --- | --- |
| **A** | `A_full_history` | Entire timestamped conversation passed verbatim |
| **B** | `B_vector_rag` | Dense vector RAG (`all-MiniLM-L6-v2` ONNX + ChromaDB, `top_k=5`) |
| **C** | `C_recency_rag` | Vector RAG re-ranked with exponential recency decay (half-life = 30 days) |
| **D** | `D_temporal_memory` | Fact extraction → conflict detection → SQLite temporal store + ChromaDB → validity check → recheck/clarify |

```mermaid
flowchart TD
    U[User Conversation] --> E[Memory Extraction]
    E --> C[Conflict Detection]
    C --> T[(SQLite Temporal Store)]
    C --> V[(ChromaDB Vector Store)]
    Q[User Query] --> R[Hybrid Memory Retrieval]
    T --> R
    V --> R
    R --> VC[Validity Check]
    VC --> D{Still valid?}
    D -- Yes --> L[LLM Reasoning]
    D -- Uncertain --> RC[Recheck or Clarify]
    RC --> L
    L --> G[Grounded Response]
```

**Key design choices in Architecture D:**
- **Lifecycle statuses:** `active`, `superseded`, `temporary`, `cancelled`, and `conflicted`.
- **Temporary ≠ permanent override:** A visit/trip is tagged `temporary` and never supersedes an `active` permanent fact.
- **Honest cost accounting:** Every token and millisecond spent on **ingestion extraction** is rolled into `D`'s `total_tokens` and `latency_ms` alongside query-time tokens.

---

## 3. Evaluation Methodology

I generated **100 deterministic synthetic cases** (`scripts/generate_dataset.py`, seed `42`) with 3–4 distractor turns per case across 7 categories:
- `changing_preferences` (15)
- `relocation_and_travel` (15)
- `cancelled_appointments` (15)
- `updated_requirements` (15)
- `contradictory_instructions` (15)
- `historical_retrieval` (15, `is_historical_query=True`)
- `unresolvable_conflict` (10, `has_conflict=True`)

**Why I replaced naive keyword scoring with `LLMJudge`:** Early runs showed substring checks falsely penalize *contrastive mentions* (e.g., *"You previously drank dark roast coffee, now you drink green tea"*). I implemented a calibrated JSON judge (`max_tokens=4096` after catching truncation at `256`!) that separates **stale-memory endorsement** from **contrastive mention**.

**Anti-self-preference validation (3×3 matrix):** On a stratified 14-case slice, I generated predictions **once per provider** (`openai` `gpt-6-luna`, `gemini` `gemini-3.8-flash`, `local` `unsloth/Qwen3.5-4B-GGUF:UD-Q2_K_XL`) and re-judged those exact 168 predictions with all 3 judges (**504 verdicts, `0.0%` parse failures**):

| Judge Pair | Accuracy Agreement | Stale-Memory Agreement | Conflict Agreement |
| --- | ---: | ---: | ---: |
| **`gemini` vs. `openai`** | **97.6%** | **99.4%** | **96.4%** |
| `gemini` vs. `local` (4B) | 95.2% | 86.9% | 92.3% |
| `openai` vs. `local` (4B) | 96.4% | 86.3% | 92.3% |

Frontier judges agreed near-unanimously (**99.4%** on stale memory), while the 4B local judge systematically over-flagged stale mentions. That justified pinning **cross-family `gemini-3.8-flash`** as the single fixed judge for the full 100-case `gpt-6-luna` benchmark.

---

## 4. Headline Results (`n = 100` per architecture)

*Generator: `openai` (`gpt-6-luna`) | Fixed Judge: `gemini` (`gemini-3.8-flash`) | Judge Parse Failures: **`0.0%` (0/400)***

| Architecture | Answer Acc | Stale Rate | Conflict Acc | Avg Tokens *(incl. ingest)* | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| `A_full_history` | 79.0% | **0.0%** | 85.0% | 343.2 | 2,937 ms |
| `B_vector_rag` | 82.0% | **0.0%** | 87.0% | **309.7** | **2,905 ms** |
| `C_recency_rag` | 74.0% | 3.0% | 85.0% | 319.8 | 2,918 ms |
| **`D_temporal_memory`** | **96.0%** | **0.0%** | **96.0%** | 3,072.5 | 26,404 ms |

- **+14.0 pp** over `B_vector_rag` (`96%` vs. `82%`)
- **+17.0 pp** over `A_full_history` (`96%` vs. `79%`)
- **+22.0 pp** over `C_recency_rag` (`96%` vs. `74%`)

### Per-Category Accuracy Breakdown (%)

| Category | `n` | `A_full_history` | `B_vector_rag` | `C_recency_rag` | **`D_temporal_memory`** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`unresolvable_conflict`** | 10 | **0.0%** | **10.0%** | **10.0%** | **90.0%** |
| **`cancelled_appointments`** | 15 | **33.3%** | **40.0%** | **13.3%** | **86.7%** |
| `relocation_and_travel` | 15 | 100.0% | 100.0% | **73.3%** | **100.0%** |
| `historical_retrieval` | 15 | 93.3% | 100.0% | 100.0% | **100.0%** |
| `changing_preferences` | 15 | 100.0% | 100.0% | 100.0% | 93.3% |
| `contradictory_instructions` | 15 | 100.0% | 100.0% | 100.0% | **100.0%** |
| `updated_requirements` | 15 | 100.0% | 100.0% | 100.0% | **100.0%** |

---

## 5. Key Takeaways & Documented Failure Cases

1. **Where RAG & Full History Actually Break:** On simple updates (`changing_preferences`, `updated_requirements`), frontier models read timestamps well even in flat RAG. Where they **collapse** is **cancellations** (`13–40%` vs. `86.7%`) and **unresolvable conflicts** (`0–10%` vs. `90.0%`), where LLMs silently pick one side instead of surfacing uncertainty.
2. **Recency Weighting Hurts Residence Queries:** `C_recency_rag` dropped to **73.3%** on `relocation_and_travel` and was the *only* architecture with non-zero stale rate (**3.0%**), because exponential decay boosts recent *temporary* trips over older permanent facts.
3. **Extractor Quality Matters (Cross-Model Finding):** On the 14-case slice, `D_temporal_memory` won outright with `gpt-6-luna` (**85.7%**), but trailed `B_vector_rag` on a quantized 4B local model (**71.4%** vs. **100.0%**) and on `gemini-3.8-flash` (**64.3%** vs. **85.7%**). Structured memory amplifies strong extractors and breaks under noisy extraction.
4. **Honest Engineering Trade-off:** `D_temporal_memory` cost **~9.9× total tokens** (`3,072.5` vs. `309.7`) and **~9.1× latency** (`26.4s` vs. `2.9s`) on short 6–8 turn histories because extraction runs per turn. In production, **write-time extraction should be amortized and selective** (trigger only on state-changing turns, or run a cheap fast extractor model).
5. **The `pref-002` Root-Cause Fix:** Across all 3 providers in the 14-case slice, `D` initially flagged a false conflict on `"preferred editor theme is light mode"` → `"Actually I switched my editor theme to dark mode now"`. Adding canonical predicate normalization (`preferred_`, `_preference`, `_setting`) plus a deterministic `_has_update_cue()` safety net fixed `pref-002` cleanly in the 100-case run (`ok=True, stale=False, conflict_detected=False`).
6. **The Remaining 4 Misses of `D` (out of 100):**
   - `pref-009`: Identified Firefox correctly, then hedged because an older Chrome turn remained.
   - `cancel-001` & `cancel-005`: Treated the cancellation *request* as unconfirmed rather than completed.
   - `conflict-001`: Silently picked Tuesday 2 AM instead of flagging the deployment-window conflict.

---

## 6. Reproduce the Benchmark

```bash
# Install core + memory + dashboard extras
uv pip install -e ".[gemini,openai,memory,dashboard,dev]"

# Verify unit tests (21 tests)
.venv/bin/pytest -v

# Regenerate the 100-case dataset (seed=42)
.venv/bin/python scripts/generate_dataset.py

# Run the full 100-case benchmark with fixed cross-family judge
.venv/bin/python scripts/run_matrix_eval.py \
  --stage all --dataset data/eval_100.jsonl \
  --out-dir results/full_100 --providers openai --judges gemini

# Launch the interactive Streamlit dashboard
.venv/bin/streamlit run dashboard/app.py
```

---

## Limitations & Next Steps
- **Short histories (6–8 turns):** `top_k=5` still surfaces most turns; a **long-history stress test (25–50 distractors)** is the natural next experiment.
- **Selective / batched extraction:** Reducing `D`'s write-time token multiplier from `9.9×` to `<2×` via cheap routing or turn batching would close the cost Pareto gap completely.
- **Multi-agent shared memory:** Extending `SQLiteTemporalStore` with agent provenance to test `TRACE`-style invalidation across multiple concurrent writers.
