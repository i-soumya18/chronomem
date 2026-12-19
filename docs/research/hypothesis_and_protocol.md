# Hypothesis & Experimental Protocol

> **Audit & Verified Results:** [evaluation_audit.md](./evaluation_audit.md) | **Publication Write-Up:** [article_beyond_rag.md](../publish/article_beyond_rag.md)

## Research Question
> **When should AI agents forget?**  
> Can an agent distinguish permanent updates, temporary states, cancellations, historical queries, and unresolvable conflicts?

## Hypothesis
Explicit temporal validity and conflict detection (Architecture D) can reduce stale-memory errors while maintaining historical knowledge and reasonable inference costs compared to full history (A), vector RAG (B), and recency-weighted RAG (C).

### Verdict: **Partially Supported**
- **Supported (`full_100`, `gpt-6-luna` generator, `gemini-3.8-flash` cross-family judge):** `D` achieved **`96.0%` answer accuracy** (Wilson 95% CI `[90.2%, 98.4%]`), significantly exceeding `B` (`82.0%`, CI `[73.3%, 88.3%]`, McNemar exact `p = 5.19×10⁻⁴`), `A` (`79.0%`, CI `[70.0%, 85.8%]`, `p = 7.63×10⁻⁵`), and `C` (`74.0%`, CI `[64.6%, 81.6%]`, `p = 2.98×10⁻⁶`); **`0.0%` stale rate** (`0/100`, vs. `C` `3.0%`); **`100%` (`15/15`) historical retention**; **`90.0%` (`9/10`) unresolvable conflicts** (vs. `A` `0/10`, `B` `1/10`, `C` `1/10`); and **`86.7%` (`13/15`) cancelled appointments** (vs. `A` `5/15`, `B` `6/15`, `C` `2/15`).
- **Not Supported:** (1) Unamortized **`9.92×` token** (`3,072.50` vs. `309.66`, **`15.80×`** `B` output tokens) and **`9.09×` latency** (`26,403.90` ms vs. `2,905.45` ms) overhead violates "reasonable inference costs" on short `6.43`-turn histories; (2) on the 14-case validation slice, `D` **trailed `B_vector_rag`** on `gemini-3.8-flash` (`9/14 = 64.3%`, 2 stale vs. `12/14 = 85.7%`, 0 stale; `−21.4 pp`) and `Qwen3.5-4B-GGUF:UD-Q2_K_XL` (`10/14 = 71.4%`, 1 stale vs. `14/14 = 100.0%`, 0 stale; `−28.6 pp`); and (3) `4/100` residual errors remain on `gpt-6-luna`.

---

## Controlled Variables & Exact Experimental Configuration

### Models & Runtime Versions
| Provider / Layer | Exact Identifier / Version | Role / Notes |
| --- | --- | --- |
| `openai` | `gpt-6-luna` (overrides `config.py` default `gpt-4o-mini`) | `matrix_v2` generator + judge; `full_100` generator (`400` predictions) |
| `gemini` | `gemini-3.8-flash` | `matrix_v2` generator + judge; `full_100` cross-family judge (`400` verdicts) |
| `local` | `unsloth/Qwen3.5-4B-GGUF:UD-Q2_K_XL` | `matrix_v2` generator + judge (`http://127.0.0.1:8888/v1`); not run on `full_100` |
| Python & SDKs | Python `3.13.18`, `google-genai 3.12.0`, `openai 3.74.1`, `chromadb 1.5.9`, `onnxruntime 1.32.0`, `tokenizers 0.23.3` | `streamlit 1.68.0`, `altair 6.4.0`, `pandas 3.1.2`, `pydantic 2.14.4`, `pydantic-settings 2.16.4`, `pytest 9.2.0`, `ruff 0.17.8` |
| Embeddings | `all-MiniLM-L6-v2` via ChromaDB ONNX `DefaultEmbeddingFunction()` | `sentence-transformers` not installed; shared across `B`, `C`, and `D`'s semantic fallback |

### Decoding, RAG, Dataset & Isolation Parameters
- **Decoding:** global `llm_temperature=0.0`, answer `max_tokens=1024`, `D` extraction `max_tokens=512`, `LLMJudge` `max_tokens=4096`, `llm_timeout_s=60.0s`. **Temperature-fallback note:** `openai_provider.py` drops `temperature` and retries with API default when a model rejects non-default temperature (`gpt-6-luna`), so `openai` runs cannot be assumed strictly deterministic.
- **RAG (`B` / `C`):** `top_k=5`; `C_recency_rag` uses `recency_half_life_days=30.0`, `recency_weight=0.5`, `candidate_multiplier=3` (`(1 - w) * (1 / (1 + d)) + w * 0.5^(age_days / half_life)`).
- **`D_temporal_memory` flags in `matrix_v2` & `full_100`:** `top_k=5`, `temporal_gate=None` (every turn extracted), `conflict_detection=True`, `temporary_tag=True`, `validity_check=True`, `raw_fallback=True`. Commit `8b3ba85` added predicate normalization + explicit update cues before `full_100`; `TemporalGate`, ablation flags, and split write/read telemetry arrived *after* `full_100` in commit `bfecbaf`.
- **Dataset & isolation:** `scripts/generate_dataset.py` with `SEED=42` (`643` turns total, `3` distractors/case, `5–8` turns/case, mean `6.43`, mean `57.9` chars/turn). Per-provider isolated stores (`data/chronomem_{provider}.db`, `data/chroma_{provider}`) with `arch.reset()` called before every case.

---

## Independent Variable: Memory Architecture
1. **A (`A_full_history`)**: Entire timestamped conversation passed verbatim.
2. **B (`B_vector_rag`)**: Top-k dense vector retrieval (ChromaDB) without temporal weighting or validity.
3. **C (`C_recency_rag`)**: Top-k dense vector retrieval re-ranked with exponential recency decay.
4. **D (`D_temporal_memory`)**: Extraction -> conflict detection -> SQLite temporal store (`active`, `superseded`, `temporary`, `cancelled`, `conflicted`) -> validity check -> recheck/clarify or grounded answer.

## Dependent Metrics
- Answer accuracy (with Wilson 95% CI and paired exact McNemar vs. `D`)
- Stale memory usage rate (for non-historical queries)
- Conflict detection accuracy (`TP`, `FN`, `FP`, `TN`)
- Input / output / total token consumption (write-time ingestion vs. read-time query)
- Wall-clock latency (ms, mean / median / p95)
- Estimated cost per query (USD — **`cost_usd = 0.0` in `full_100` because pricing env vars were unset; no dollar claims are extrapolated**)

## 100-Case Dataset Mix (`data/eval_100.jsonl`, `SEED=42`)
| Category | Cases | Key Property |
| --- | ---: | --- |
| `changing_preferences` | 15 | Explicit preference updates |
| `relocation_and_travel` | 15 | Permanent move vs. temporary trip |
| `cancelled_appointments` | 15 | Scheduled then cancelled |
| `updated_requirements` | 15 | Spec / constraint override |
| `contradictory_instructions` | 15 | Explicit instruction override |
| `historical_retrieval` | 15 | `is_historical_query=True` |
| `unresolvable_conflict` | 10 | `has_conflict=True` (no resolution cue) |
| **Total** | **100** | `643` turns (`5–8` turns/case, mean `6.43`) |

---

## 3×3 Judge Calibration Protocol (`168` Unique Predictions, `504` Verdicts)

- **Sampling:** `data/eval_slice_14.jsonl` takes **14 stratified cases** (exactly **2 per category**; `5–8` turns, mean `6.36`).
- **Generate-once, judge-3×:** `3 providers × 4 architectures × 14 cases = 168` unique predictions cached once (`168/168` byte-for-byte identical strings across all 3 judges) and scored by `gemini-3.8-flash`, `gpt-6-luna`, and `Qwen3.5-4B-GGUF:UD-Q2_K_XL` (`504` verdicts, **`0/504` parse failures**).
- **Agreement & Cohen's $\kappa$:**
  - `gemini` vs. `openai`: `is_correct` **`97.62%` ($\kappa=0.929$)**, `used_stale_memory` **`99.40%` ($\kappa=0.854$)**, `conflict_correct` **`96.43%` ($\kappa=0.889$)**.
  - `local` (4B) vs. `gemini` / `openai`: `used_stale_memory` collapsed to **`86.90%` ($\kappa=0.188$)** / **`86.31%` ($\kappa=0.173$)** because **19/22 (`86.4%`)** extra stale flags occurred on `unresolvable_conflict` where `stale_values=[]`.
- **Self-preference check:** Identical aggregate accuracy across all 3 judges for `gemini` (`44/56`) and `openai` (`43/56`); all 4 `gemini`/`openai` accuracy disagreements occurred on hedged `local` outputs. This justified pinning `gemini-3.8-flash` as the cross-family judge for `full_100` (`400/400` verdicts, `0` parse failures, `185,667` judge tokens).

---

## Write-Time vs. Read-Time Cost Amortization Protocol

- **Write-time ingestion ($W$):** Paid once per written turn (`6.43` extraction LLM calls/case in `full_100` with `temporal_gate=None`).
- **Read-time query ($Q$):** Paid once per user query (retrieval + 1 synthesis LLM call).
- **Saved-artifact caveat:** `full_100` logs **combined** `total_tokens` / `latency_ms` (`D = 3,072.50` tok [`2,116.42` in / `956.08` out], `26,403.90` ms vs. `B = 309.66` tok, `2,905.45` ms). Separate write/read fields were added later in `bfecbaf`.
- **OLS scaling (`t = len(history)`):** `D = 1,092.02 + 308.01·t` tok (`9,366.04 + 2,649.74·t` ms) vs. `B = 364.74 - 8.57·t` tok and `A = 183.17 + 24.88·t` tok.
- **Amortization (`W/N + Q`, `B_proxy = 309.66` tok / `2,905.45` ms):**

| Reads per Write ($N$) | `1` | `5` | `10` | `20` | `50` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tokens (`B_proxy`, `W=2,762.84`) | `3,072.5` (`9.92× B`) | `862.2` (`2.78× B`) | `585.9` (`1.89× B`) | `447.8` (`1.45× B`) | `364.9` (`1.18× B`) |
| Latency (`B_proxy`, `W=23,498.45` ms) | `26,403.9` (`9.09× B`) | `7,605.1` (`2.62× B`) | `5,255.3` (`1.81× B`) | `4,080.4` (`1.40× B`) | `3,375.4` (`1.16× B`) |

*(Sensitivity rows for `A_proxy`, `400` tok, and `500` tok are tabulated in [evaluation_audit.md](./evaluation_audit.md#44-amortization-break-even-table-cost-per-query-across-n-reads-per-history-write).)*

---

## Forensic Summary (`D_temporal_memory`, `full_100`)

- **Conflict confusion matrix:** `TP=9`, `FN=1` (`conflict-001`), `FP=3` (`pref-009`, `req-010`, `contra-010`), `TN=87` → `96/100 (96.0%)`.
- **`pref-002` fix verified:** Failed `3/3` providers pre-`8b3ba85` → passed cleanly in `full_100` (`ok=True`, `stale=False`, `detected_conflict=False`).
- **All 4 residual `is_correct = False` cases:**

| Case | Taxonomy Class | Root Cause & Remediation |
| --- | --- | --- |
| `pref-009` | Preference-vs-usage hedging (`FP` conflict) | Usage mention split predicate from preference update; canonicalize predicate families + let explicit update cues supersede usage. |
| `cancel-001` | Cancellation request vs. completion hedging | Raw imperative `(source: "Please cancel…")` triggered epistemic hedging (`B` also failed); add explicit synthesis rule for `CANCELLED` items. |
| `cancel-005` | Cancellation request vs. completion hedging | Same mechanism as `cancel-001` (`2/4 = 50%` of `D` misses; `B` also failed); same synthesis fix + omit imperative phrasing when `CANCELLED`. |
| `conflict-001` | Same-day contradiction silently resolved (earlier value) | Returned *"Tuesday at 2 AM"* (`detected_conflict=False`, `matrix_v2` also failed on `openai` & `local`). Exact internal branch **cannot be proven from saved `full_100` JSON** because internal `metadata` (`active_fact_ids`, `conflicted_fact_ids`, `extraction_parse_failures`) was omitted. Persist `metadata`, add raw same-day conflict check, retry failed/empty extractions. |

---

## Benchmark Limitations (6)
1. **Short histories (5–8 turns, mean `6.43`, `57.9` chars/turn):** `A` easily fits in context (`343` tok), hiding long-horizon context saturation.
2. **Single-generator `full_100` (`gpt-6-luna` only) & version gap:** The 14-case `matrix_v2` slice predates commit `8b3ba85` (predicate normalization + explicit update cues), so it cannot establish how the updated `D` architecture performs on `gemini-3.8-flash` or `Qwen3.5-4B`.
3. **Single-judge `full_100` (`gemini-3.8-flash` only, no human $\kappa$):** LLM-vs-LLM agreement only; a 20–30 item human-labeled calibration slice is still needed.
4. **Synthetic templated dataset (single seed `42`):** Fixed pool of 12 distractors causes correlated template failures (`pref-002`/`pref-009`, `cancel-001`/`cancel-005`) and may overstate gains on messy real chats.
5. **Single-user sequential writer assumption:** One isolated user per case (`reset()` between cases); concurrent multi-agent writers, mixed provenance, and out-of-order arrivals are untested.
6. **Combined ingestion + query logging & missing trace/USD metadata:** `full_100` conflates write/read tokens and latency (`bfecbaf` split fields came post-run), omits internal `metadata`, records `cost_usd=0.0`, and is affected by `gpt-6-luna`'s default-temperature fallback.
