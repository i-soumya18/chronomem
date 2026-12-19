# Beyond RAG — Engineering Time-Aware Memory for Long-Running AI Agents

> **Research Question:** *When should AI agents forget?*  
> **Hypothesis Verdict:** **Partially Supported** (see [Section 7](#7-hypothesis-verdict) & full audit in [evaluation_audit.md](../research/evaluation_audit.md))  
> **Repository:** `chronomem` | **Protocol:** [hypothesis_and_protocol.md](../research/hypothesis_and_protocol.md)  
> **Benchmark:** 100 synthetic temporal-memory cases × 4 architectures (`gpt-6-luna` generator, `gemini-3.8-flash` cross-family judge), plus a 3-provider × 3-judge validation matrix (`168` unique predictions × `3` judges = `504` verdicts).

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

Four late-2026 preprints crystallized this failure mode:
- **Recall or Recheck?** (`arXiv:2611.37136`, Wang et al.): Across 513 tasks in 10 simulated mobile environments (Qwen3.8-Max), memory + device search reached **56.3%** task success vs. **29.2%** without persistent memory and **18.1%** without device search. Simple dense retrieval performed comparably to costlier LLM memory backends.
- **Multi-Agent Memory Inconsistency** (`arXiv:2611.22245`, Zhang et al.): Delegation improved retrieving both conflicting facts (**50.2% → 68.7%**) while *reducing* conflict detection (**16.2% → 13.2%**). Recall does not imply conflict awareness.
- **TRACE: Governing Memory Validity** (`arXiv:2609.33517`, Xiong et al.): Explores how returning agents determine which memories remain valid after environments evolve.
- **CTXAgent** (`arXiv:2610.34425`, Busch et al.): Frames context curation as a joint accuracy-and-token-cost problem.

---

## 2. Hypothesis, Architectures & Exact Configurations

**Hypothesis:** *Explicit temporal validity and conflict detection (Architecture D) can reduce stale-memory errors while maintaining historical knowledge and reasonable inference costs compared to full history (A), vector RAG (B), and recency-weighted RAG (C).*

**ChronoMem** evaluates four architectures against identical test cases and an identical underlying LLM per run:

| ID | Architecture | Approach |
| --- | --- | --- |
| **A** | `A_full_history` | Entire timestamped conversation passed verbatim |
| **B** | `B_vector_rag` | Dense vector RAG (`all-MiniLM-L6-v2` ONNX + ChromaDB, `top_k=5`) |
| **C** | `C_recency_rag` | Vector RAG re-ranked with exponential recency decay (`half_life=30.0d`, `weight=0.5`, `candidate_multiplier=3`) |
| **D** | `D_temporal_memory` | Per-turn fact extraction → conflict detection → SQLite temporal store + ChromaDB → validity check → recheck/clarify |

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
- **All-turn extraction (ungated in `full_100`):** `temporal_gate=None` during both `matrix_v2` and `full_100`, so every ingested turn ran a structured extraction LLM call (`conflict_detection=True`, `temporary_tag=True`, `validity_check=True`, `raw_fallback=True`). Selective `TemporalGate`, ablation flags, and split write/read telemetry landed *after* `full_100` in commit `bfecbaf`.
- **Honest cost accounting:** Every token and millisecond spent on **write-time extraction** is rolled into `D`'s `total_tokens` and `latency_ms` alongside read-time query tokens.

### Model Versions, Packages & Decoding Configuration

Verified directly against saved artifacts and `.venv/bin/python` (full table in [evaluation_audit.md](../research/evaluation_audit.md#1-model-versions--experimental-configurations)):

| Component | Setting / Exact Version | Notes |
| --- | --- | --- |
| `openai` model | `gpt-6-luna` | `matrix_v2` gen+judge; `full_100` generator (`400` preds). Code default `gpt-4o-mini` overridden at runtime. |
| `gemini` model | `gemini-3.8-flash` | `matrix_v2` gen+judge; `full_100` fixed cross-family judge (`400` verdicts). |
| `local` model | `unsloth/Qwen3.5-4B-GGUF:UD-Q2_K_XL` | `matrix_v2` gen+judge via `http://127.0.0.1:8888/v1`; not run on `full_100`. |
| Runtime & SDKs | Python `3.13.18`, `google-genai 3.12.0`, `openai 3.74.1`, `chromadb 1.5.9`, `onnxruntime 1.32.0`, `tokenizers 0.23.3` | `streamlit 1.68.0`, `altair 6.4.0`, `pandas 3.1.2`, `pydantic 2.14.4`, `pydantic-settings 2.16.4`, `pytest 9.2.0`, `ruff 0.17.8`. |
| Embeddings | `all-MiniLM-L6-v2` (ChromaDB ONNX `DefaultEmbeddingFunction()`) | `sentence-transformers` not installed; shared by `B`, `C`, and `D`'s semantic fallback. |
| Decoding | `temperature=0.0`, answer `max_tokens=1024`, extraction `max_tokens=512`, judge `max_tokens=4096`, timeout `60.0s` | **Caveat:** `openai_provider.py` drops `temperature` and retries with API default when a model rejects non-default temperature (`gpt-6-luna`); thus `openai` runs cannot be assumed strictly deterministic. |
| RAG params | `top_k=5`; `C`: `recency_half_life_days=30.0`, `recency_weight=0.5`, `candidate_multiplier=3` | Score: `(1 - w) * (1 / (1 + d)) + w * 0.5^(age_days / half_life)`. |
| Dataset & isolation | `SEED=42`, `data/eval_100.jsonl` (`643` turns, `3` distractors/case, `5–8` turns/case, mean `6.43`) | Isolated `data/chronomem_{provider}.db` & `data/chroma_{provider}`; `arch.reset()` before every case. |

---

## 3. Evaluation Methodology & 168-Prediction Judge Matrix

I generated **100 deterministic synthetic cases** (`scripts/generate_dataset.py`, seed `42`, `3` distractor turns/case, `5–8` total turns, mean `6.43` turns, mean `57.9` chars/turn) across 7 categories: `changing_preferences` (15), `relocation_and_travel` (15), `cancelled_appointments` (15), `updated_requirements` (15), `contradictory_instructions` (15), `historical_retrieval` (15, `is_historical_query=True`), and `unresolvable_conflict` (10, `has_conflict=True`).

**Why `LLMJudge` replaced keyword scoring:** Substring checks falsely penalize *contrastive mentions* (e.g., *"You previously drank dark roast coffee, now you drink green tea"*). A JSON judge (`max_tokens=4096` after catching truncation at `256`) separates **stale-memory endorsement** from **contrastive mention**.

**Selection of the 168 Judge-Evaluated Predictions (Generate-Once, Judge-3×):**  
`data/eval_slice_14.jsonl` samples **14 stratified cases** — exactly **2 per category** across all 7 categories (`pref-001/002`, `reloc-001/002`, `cancel-001/002`, `req-001/002`, `contra-001/002`, `hist-001/002`, `conflict-001/002`; `5–8` turns, mean `6.36`). Running **3 providers × 4 architectures × 14 cases** generated **`168` unique predictions** once and fed the exact **byte-for-byte identical** strings to all 3 judges (**`168 × 3 = 504` verdicts, `0/504` parse failures**), eliminating generation-sampling noise from judge comparisons:

| Judge Pair (`N = 168`) | Accuracy Agreement (Cohen's $\kappa$) | Stale-Memory Agreement ($\kappa$) | Conflict Agreement ($\kappa$) |
| --- | ---: | ---: | ---: |
| **`gemini` vs. `openai`** | **97.62% (`0.929`)** | **99.40% (`0.854`)** | **96.43% (`0.889`)** |
| `local` (4B) vs. `openai` | 96.43% (`0.900`) | 86.31% (`0.173`) | 92.26% (`0.758`) |
| `gemini` vs. `local` (4B) | 95.24% (`0.862`) | 86.90% (`0.188`) | 92.26% (`0.758`) |

- **Why the 4B local judge failed stale calibration ($\kappa \approx 0.18$):** Of the `22` extra `used_stale_memory=True` flags emitted by `Qwen3.5-4B` (where `gemini` returned `False`), **19/22 (`86.4%`) occurred on `unresolvable_conflict`** where ground-truth `stale_values = []`. The 2-bit quantized 4B judge systematically conflated choosing one side of an unresolvable conflict with endorsing a stale fact.
- **Self-preference check & judge pinning:** Per-generator accuracy was identical across all 3 judges for `gemini` (`44/56 = 78.6%` each) and `openai` (`43/56 = 76.8%` each); all 4 `gemini`/`openai` accuracy disagreements occurred on hedged `local` outputs (`47/56` vs. `43/56`). This justified pinning **`gemini-3.8-flash`** as the independent **cross-family judge** on the 400 `gpt-6-luna` predictions (`judge_used=400/400`, `judge_parse_failed=0/400`, `185,667` judge tokens). *Note: this validates LLM-vs-LLM agreement only, not human-labeled $\kappa$.*

---

## 4. Headline Results (`n = 100` per architecture)

*Generator: `openai` (`gpt-6-luna`) | Fixed Judge: `gemini` (`gemini-3.8-flash`) | Parse Failures: `0/400` (`0.0%`) | `cost_usd = 0.0` (pricing env vars unset)*

| Architecture | Answer Acc (95% Wilson CI) | Paired McNemar vs. `D` | Stale Rate | Conflict Acc | Mean Tokens *(in / out, p95)* | Mean Latency *(p95)* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_full_history` | 79.0% `[70.0%, 85.8%]` | `p = 7.63e-5` (`D:18, A:1`) | **0.0%** | 85.0% | 343.17 *(291.98 / 51.19, p95 398.1)* | 2,937.23 ms *(4,292.85)* |
| `B_vector_rag` | 82.0% `[73.3%, 88.3%]` | `p = 5.19e-4` (`D:15, B:1`) | **0.0%** | 87.0% | **309.66** *(249.14 / 60.52, p95 370.0)* | **2,905.45 ms** *(3,774.72)* |
| `C_recency_rag` | 74.0% `[64.6%, 81.6%]` | `p = 2.98e-6` (`D:23, C:1`) | 3.0% | 85.0% | 319.84 *(258.67 / 61.17, p95 373.1)* | 2,917.82 ms *(3,465.61)* |
| **`D_temporal_memory`** | **96.0% `[90.2%, 98.4%]`** | — | **0.0%** *(same as `A`/`B`)* | **96.0%** | 3,072.50 *(2,116.42 / 956.08, p95 3,523.3)* | 26,403.90 ms *(31,571.49)* |

*(Note on stale-memory rate: `A_full_history` and `B_vector_rag` also recorded **`0.0%`** stale-memory endorsements on `full_100`; only `C_recency_rag` regressed to `3.0%`. ChronoMem's strongest demonstrated advantage is handling **cancelled appointments** and **unresolvable conflicts**, not reducing stale-memory errors relative to `A` or `B`.)*

### Per-Category Accuracy Breakdown (%)

| Category | `n` | `A_full_history` | `B_vector_rag` | `C_recency_rag` | **`D_temporal_memory`** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`unresolvable_conflict`** | 10 | 0.0% (`0/10`) | 10.0% (`1/10`) | 10.0% (`1/10`) | **90.0% (`9/10`)** |
| **`cancelled_appointments`** | 15 | 33.3% (`5/15`) | 40.0% (`6/15`) | 13.3% (`2/15`) | **86.7% (`13/15`)** |
| `relocation_and_travel` | 15 | 100.0% | 100.0% | 73.3% | **100.0%** |
| `historical_retrieval` | 15 | 93.3% (`14/15`) | 100.0% | 100.0% | **100.0% (`15/15`)** |
| `changing_preferences` | 15 | 100.0% | 100.0% | 100.0% | 93.3% (`14/15`) |
| `contradictory_instructions` | 15 | 100.0% | 100.0% | 100.0% | **100.0%** |
| `updated_requirements` | 15 | 100.0% | 100.0% | 100.0% | **100.0%** |

**Cross-model slice (`matrix_v2`, `n = 14`, `gemini-3.8-flash` judge) — *different code version from `full_100`*:**
> **Version separation:** `matrix_v2` was executed **before** commit `8b3ba85` (which added canonical predicate normalization and deterministic explicit-update cues to `D_temporal_memory`), whereas `full_100` ran **after** `8b3ba85`. Therefore, the 14-case cross-model comparison below **cannot establish how the updated `D_temporal_memory` architecture performs on `gemini-3.8-flash` or `Qwen3.5-4B`**.

- `gpt-6-luna` (pre-`8b3ba85`): `D` **12/14 (85.7%)** vs. `B` 11/14 (78.6%) — `D` led (`+7.1 pp`)
- `gemini-3.8-flash` (pre-`8b3ba85`): `D` **9/14 (64.3%, 2 stale)** vs. `B` **12/14 (85.7%, 0 stale)** — `D` **trailed by `−21.4 pp`**
- `Qwen3.5-4B-GGUF:UD-Q2_K_XL` (pre-`8b3ba85`): `D` **10/14 (71.4%, 1 stale)** vs. `B` **14/14 (100.0%, 0 stale)** — `D` **trailed by `−28.6 pp`**

On the pre-`8b3ba85` pipeline, weaker or differently-prompted extractors degraded accuracy *below* plain vector RAG. Re-running the updated `D` architecture across all three models remains future work.

---

## 5. Cost Analysis: Write-Time Ingestion vs. Read-Time Query Cost

Saved `full_100` JSON records **conflate** write-time ingestion ($W$, paid once per written turn — avg `6.43` LLM calls/case with `temporal_gate=None`) and read-time query ($Q$, paid once per user question) into a single `total_tokens` / `latency_ms` field; split fields arrived post-run in commit `bfecbaf`. Furthermore, `cost_usd == 0.0` across all `400/400` records (pricing env vars unset), so **no dollar figures are reported here**.

Unamortized (`N = 1` read per history write), `D` uses **`9.92×` `B`'s mean tokens** (`8.95×` `A`, **`15.80×` `B`'s output tokens**: `956.08` vs. `60.52`) and **`9.09×` `B`'s mean latency** (`8.99×` `A`). Ordinary least squares over `t = len(history)` shows linear per-turn write scaling in `D` (`1,092.02 + 308.01·t` tok; `9,366.04 + 2,649.74·t` ms) vs. flat read-time cost in `B` (`364.74 - 8.57·t` tok) and modest growth in `A` (`183.17 + 24.88·t` tok). Because unamortized `D` has both a higher intercept and a steeper per-turn slope than `A`, unamortized `D` does **not** become cheaper than `A` as history grows; reducing `D`'s cost requires amortizing write-time extraction across many reads or skipping non-factual turns via selective gating.

### Estimated Latency & Token Decomposition (Amortization Across $N$ Reads per Write)

> **Estimated decomposition:** Because `results/full_100` recorded **combined** `total_tokens` and `latency_ms` for `D`, the write/read split below is an **estimated decomposition** using `B_proxy` (`309.66` tok / `2,905.45` ms) as an assumed query-time baseline. It does **not** demonstrate that `D_temporal_memory` has identical measured query latency to `B_vector_rag`.

Using $\text{Amortized}(N) = W / N + Q_{\text{est}}$ where $W = D_{\text{mean}} - Q_{\text{est}}$ (mean `D = 3,072.50` tok / `26,403.90` ms, avg `6.43` turns):

| Read-Time Proxy $Q_{\text{est}}$ | Est. Write $W$ (`per turn`) | $N = 1$ | $N = 5$ | $N = 10$ | $N = 20$ | $N = 50$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`B_proxy` (`309.66` tok)** | `2,762.84` (`429.7`/t) | `3,072.5` (`9.92× B`) | `862.2` (`2.78× B`) | `585.9` (`1.89× B`) | `447.8` (`1.45× B`) | `364.9` (`1.18× B`) |
| `A_proxy` (`343.17` tok) | `2,729.33` (`424.5`/t) | `3,072.5` (`8.95× A`) | `889.0` (`2.59× A`) | `616.1` (`1.80× A`) | `479.6` (`1.40× A`) | `397.8` (`1.16× A`) |
| `400` tok (rules + tags) | `2,672.50` (`415.6`/t) | `3,072.5` (`9.92× B`) | `934.5` (`3.02× B`) | `667.2` (`2.15× B`) | `533.6` (`1.72× B`) | `453.4` (`1.46× B`) |
| `500` tok (worst-case Q) | `2,572.50` (`400.1`/t) | `3,072.5` (`9.92× B`) | `1,014.5` (`3.28× B`) | `757.2` (`2.45× B`) | `628.6` (`2.03× B`) | `551.5` (`1.78× B`) |
| **Latency (`B_proxy = 2,905.45` ms)** | `23,498.45` (`3,654.5`/t) | `26,403.9` (`9.09× B`) | `7,605.1` (`2.62× B`) | `5,255.3` (`1.81× B`) | `4,080.4` (`1.40× B`) | `3,375.4` (`1.16× B`) |

Under read-heavy reuse (`N = 20–50` queries per write cycle), `D`'s amortized overhead drops to **`1.16×–1.45×` of `B_vector_rag`** even *before* enabling a selective turn gate (`TemporalGate`).

---

## 6. Forensic Inspection of All 4 `D_temporal_memory` Failures

Across `full_100`, `D` achieved `conflict_correct = 96/100 (96.0%)` with confusion matrix **`TP=9, FN=1` (`conflict-001`), `FP=3` (`pref-009`, `req-010`, `contra-010`), `TN=87`**, and `used_stale_memory = 0/100`. The earlier `pref-002` failure (which failed **3/3 providers** in pre-`8b3ba85` `matrix_v2`) **passed cleanly** in `full_100` (`ok=True, stale=False, detected_conflict=False`).

The 4 remaining `is_correct = False` cases:

| Case | Category | Failure Taxonomy Class | Evidence (Predicted vs. Baseline `B`) | Proposed Remediation |
| --- | --- | --- | --- | --- |
| `pref-009` | `changing_preferences` | Preference-vs-usage hedging (`FP` conflict; 1/4 = 25%) | `D` (`3,060` tok, `detected_conflict=True`) named Firefox then hedged due to earlier *"enjoy Chrome whenever I'm busy"*. Sole case where `B` beat `D` (`"You currently use Firefox."`). | Canonicalize predicate families (`enjoys_browser`/`preferred_browser` → `browser`) and let explicit update cues supersede usage mentions. |
| `cancel-001` | `cancelled_appointments` | Cancellation request vs. completion epistemic hedging (2/4 = 50% w/ `cancel-005`) | `D` (`3,099` tok, `detected_conflict=False`) answered *"requested cancellation… don't have confirmation"*. Raw imperative `(source: "Please cancel…")` leaked into synthesis; `B` also failed. | Add explicit synthesis rule: items in `Cancelled Items (No Longer Active)` are treated as cancelled unless external confirmation is asked. |
| `cancel-005` | `cancelled_appointments` | Cancellation request vs. completion epistemic hedging | `D` (`3,419` tok, `detected_conflict=False`) said *"asked to cancel… can't tell whether it's still booked"* (identical mechanism to `cancel-001`); `B` also failed. | Same synthesis rule fix + omit raw `"Please cancel…"` phrasing when canonical status is `CANCELLED` (or split requested vs. confirmed status). |
| `conflict-001` | `unresolvable_conflict` | Same-day contradiction silently resolved to **earlier** value (`FN` conflict; 1/4 = 25%) | `D` (`2,639` tok, `detected_conflict=False`) returned *"Tuesday at 2 AM"* (whereas `B` picked later *"Friday at 2 AM"*). Also failed in `matrix_v2` for `openai` & `local`. **Observability gap:** `full_100` JSON omitted internal `metadata` (`active_fact_ids`, `conflicted_fact_ids`, `extraction_parse_failures`), so the exact internal branch (extraction miss vs. predicate mismatch vs. retrieval drop) **cannot be proven from saved JSON alone**. | Persist `metadata` in benchmark JSON; add deterministic raw same-day `(subject, predicate)` conflict check + intra-day timestamp precision; retry failed/empty extractions once. |

---

## 7. Hypothesis Verdict

> **Verdict: *Partially Supported***

- **Supported:** On `gpt-6-luna` (`n = 100`, `gemini-3.8-flash` judge), `D` reached **`96.0%` accuracy** (Wilson 95% CI `[90.2%, 98.4%]`), significantly beating `B` (`82.0%`, McNemar exact `p = 5.19×10⁻⁴`), `A` (`79.0%`, `p = 7.63×10⁻⁵`), and `C` (`74.0%`, `p = 2.98×10⁻⁶`), with **`100%` (`15/15`) historical retention** and its largest gains on **`unresolvable_conflict` (`90.0%` vs. `0–10%`)** and **`cancelled_appointments` (`86.7%` vs. `13.3–40.0%`)**. *(On stale-memory endorsements, `D`, `A`, and `B` all measured **`0.0%`**; only `C_recency_rag` regressed to `3.0%`.)*
- **Not Supported:** (1) Unamortized **`9.92×` token** and **`9.09×` latency** overhead (`15.80×` `B` output tokens) fails "reasonable inference costs" on short `6.43`-turn histories; (2) the earlier 14-case `matrix_v2` slice (pre-`8b3ba85`) showed `D` trailing `B` on `gemini-3.8-flash` (`−21.4 pp`) and `Qwen3.5-4B` (`−28.6 pp`), so cross-model performance of the updated architecture remains unestablished; and (3) `4/100` residual errors (including persistent `conflict-001`) plus `3` conflict false positives remain.

---

## 8. Limitations (6) & Next Steps

1. **Short histories (5–8 turns):** `eval_100.jsonl` averages `6.43` turns (`max = 8`, `57.9` chars/turn); `A` fits easily (`343` tok), hiding long-horizon context saturation.
2. **Single-generator 100-case benchmark (`gpt-6-luna` only):** The 14-case cross-model slice (`matrix_v2`) ran **before** the `8b3ba85` predicate-normalization fix, so neither `matrix_v2` nor `full_100` establishes how the updated `D` architecture performs on `gemini-3.8-flash` or `Qwen3.5-4B`.
3. **Single-judge 100-case benchmark (`gemini-3.8-flash` only, no human $\kappa$):** The 3×3 matrix measures LLM-vs-LLM agreement, not human-calibrated ground truth. A 20–30 item human-labeled audit is required next.
4. **Synthetic templated dataset (single seed `42`):** One deterministic generator with 12 fixed distractors creates correlated template failures (`pref-002`/`pref-009`, `cancel-001`/`cancel-005`) and may overstate gains over real user phrasing.
5. **Single-user, sequential writer assumption:** One isolated user per case with `reset()` between cases. Multi-agent concurrent writes, mixed sources, cross-session entity resolution, and out-of-order arrivals remain untested.
6. **Combined ingestion + query logging & missing trace/USD metadata:** `full_100` conflates write/read tokens & latency (split fields arrived post-run in `bfecbaf`), omits internal `metadata` (blocking definitive root-cause proof on `conflict-001`), logs `cost_usd = 0.0`, and is subject to `gpt-6-luna`'s default-temperature fallback.

---

## 9. Reproduce the Benchmark

```bash
# Install core + memory + dashboard extras
uv pip install -e ".[gemini,openai,memory,dashboard,dev]"

# Verify unit tests (24 collected tests)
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

*Full programmatic verification, raw per-case excerpts, OLS scaling regressions, and confusion matrices live in [docs/research/evaluation_audit.md](../research/evaluation_audit.md).*
