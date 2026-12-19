# ChronoMem Pre-Publication Evaluation Audit

- **Audit Date:** 2026-12-19
- **Auditor Scope:** Stage 1A — Programmatic verification of configs, 3×3 judge-matrix selection, failure forensics, write-time vs. read-time cost amortization, limitations, and hypothesis verdict.
- **Primary Audited Artifacts:**
  - Datasets: [eval_100.jsonl](file:///home/sahoo/Projects/research/chronomem/data/eval_100.jsonl), [eval_slice_14.jsonl](file:///home/sahoo/Projects/research/chronomem/data/eval_slice_14.jsonl)
  - Full 100-case run (single generator, cross-family judge): [matrix_v2_judged_by_gemini.json](file:///home/sahoo/Projects/research/chronomem/results/full_100/matrix_v2_judged_by_gemini.json), [matrix_v2_summary.csv](file:///home/sahoo/Projects/research/chronomem/results/full_100/matrix_v2_summary.csv)
  - 3×3 validation matrix (14-case slice): [matrix_v2_judged_by_gemini.json](file:///home/sahoo/Projects/research/chronomem/results/matrix_v2/matrix_v2_judged_by_gemini.json), [matrix_v2_judged_by_openai.json](file:///home/sahoo/Projects/research/chronomem/results/matrix_v2/matrix_v2_judged_by_openai.json), [matrix_v2_judged_by_local.json](file:///home/sahoo/Projects/research/chronomem/results/matrix_v2/matrix_v2_judged_by_local.json), [matrix_v2_summary.csv](file:///home/sahoo/Projects/research/chronomem/results/matrix_v2/matrix_v2_summary.csv)
- **Verification Note:** Every count, ratio, percentile, $\kappa$ statistic, p-value, and trace excerpt below was computed programmatically with `.venv/bin/python` directly against the repository JSON/JSONL artifacts and source files. No `.env` values were read or logged.

---

## 1. Model Versions & Experimental Configurations

### 1.1 Exact Model Identifiers & Roles

Verified directly from the `model` and `judge_model` fields in `results/matrix_v2/*.json`, `results/full_100/matrix_v2_judged_by_gemini.json`, and defaults in [config.py](file:///home/sahoo/Projects/research/chronomem/src/chronomem/config.py#L41-L54):

| Provider Key | Exact Model ID in Artifacts | Code Default (`config.py`) | API Surface / Adapter | Role in `matrix_v2` (14-case) | Role in `full_100` (100-case) |
| --- | --- | --- | --- | --- | --- |
| `openai` | `gpt-6-luna` | `gpt-4o-mini` (overridden at runtime) | OpenAI Chat Completions (`max_completion_tokens`) — [openai_provider.py](file:///home/sahoo/Projects/research/chronomem/src/chronomem/llm/openai_provider.py#L66-L75) | Generator + Judge | Generator (400 predictions) |
| `gemini` | `gemini-3.8-flash` | `gemini-3.8-flash` | `google-genai` (`models.generate_content` if `vertexai=True`, else `interactions.create`) — [gemini_provider.py](file:///home/sahoo/Projects/research/chronomem/src/chronomem/llm/gemini_provider.py#L66-L166) | Generator + Judge | Judge (400 verdicts) |
| `local` | `unsloth/Qwen3.5-4B-GGUF:UD-Q2_K_XL` | `unsloth/Qwen3.5-4B-GGUF:UD-Q2_K_XL` | OpenAI-compatible HTTP (`http://127.0.0.1:8888/v1`, `max_tokens`) | Generator + Judge | Not run |

### 1.2 Runtime & Package Versions (`.venv/bin/python`)

| Runtime / Package | Installed Version | Notes |
| --- | --- | --- |
| Python | `3.13.18` | `Clang 23.1.3` build (`main, Nov 24 2026`) |
| `google-genai` | `3.12.0` | Gemini / Vertex AI SDK |
| `openai` | `3.74.1` | OpenAI & local OpenAI-compatible server SDK |
| `chromadb` | `1.5.9` | Persistent vector store (`PersistentClient`) |
| `onnxruntime` | `1.32.0` | Runs ChromaDB built-in ONNX embeddings |
| `sentence-transformers` | *Not installed* | Triggers ONNX `DefaultEmbeddingFunction()` fallback ([vector_store.py](file:///home/sahoo/Projects/research/chronomem/src/chronomem/storage/vector_store.py#L57-L66)) |
| `tokenizers` | `0.23.3` | Tokenizer dependency |
| `streamlit` | `1.68.0` | Dashboard runtime |
| `altair` | `6.4.0` | Dashboard charting |
| `pandas` | `3.1.2` | Summary aggregation |
| `pydantic` | `2.14.4` | Schema validation |
| `pydantic-settings` | `2.16.4` | Env/config loading |
| `pytest` | `9.2.0` | Test runner |
| `ruff` | `0.17.8` | Linter/formatter |

### 1.3 Decoding, RAG, Dataset & Isolation Parameters

| Component | Parameter | Value | Source |
| --- | --- | --- | --- |
| Decoding (global) | `llm_temperature` | `0.0` | [config.py:31](file:///home/sahoo/Projects/research/chronomem/src/chronomem/config.py#L31) |
| Decoding (OpenAI fallback) | Temperature retry | Drops `temperature` and retries with API default when error message contains `"temperature"` (specifically documented for reasoning/next-gen models such as `gpt-6-luna`) | [openai_provider.py:80-87](file:///home/sahoo/Projects/research/chronomem/src/chronomem/llm/openai_provider.py#L80-L87) |
| Decoding (answer calls) | `llm_max_tokens` | `1024` (`max_completion_tokens` for `openai`, `max_tokens` for `local`, `max_output_tokens` for `gemini`) | [config.py:32](file:///home/sahoo/Projects/research/chronomem/src/chronomem/config.py#L32), [openai_provider.py:71-74](file:///home/sahoo/Projects/research/chronomem/src/chronomem/llm/openai_provider.py#L71-L74) |
| Decoding (D extraction) | `temperature` / `max_tokens` | `0.0` / `512` (per ingested turn) | [temporal_memory.py:218-223](file:///home/sahoo/Projects/research/chronomem/src/chronomem/architectures/temporal_memory.py#L218-L223) |
| Decoding (LLM judge) | `temperature` / `max_tokens` | `0.0` / `4096` | [judge.py:79-84](file:///home/sahoo/Projects/research/chronomem/src/chronomem/evaluation/judge.py#L79-L84) |
| Timeout | `llm_timeout_s` | `60.0` s | [config.py:33](file:///home/sahoo/Projects/research/chronomem/src/chronomem/config.py#L33) |
| Embeddings | Model & backend | `all-MiniLM-L6-v2` via ChromaDB `DefaultEmbeddingFunction()` (ONNX; `sentence-transformers` not installed) | [config.py:57](file:///home/sahoo/Projects/research/chronomem/src/chronomem/config.py#L57), [vector_store.py:57-66](file:///home/sahoo/Projects/research/chronomem/src/chronomem/storage/vector_store.py#L57-L66) |
| Architecture B (`B_vector_rag`) | `top_k` | `5` | [vector_rag.py:35](file:///home/sahoo/Projects/research/chronomem/src/chronomem/architectures/vector_rag.py#L35) |
| Architecture C (`C_recency_rag`) | `top_k`, `recency_half_life_days`, `recency_weight`, `candidate_multiplier` | `5`, `30.0`, `0.5`, `3` (fetches `max(top_k * 3, len(turns))` candidates, scores `(1 - w) * (1 / (1 + d)) + w * 0.5^(age_days / half_life)`) | [recency_rag.py:29-43](file:///home/sahoo/Projects/research/chronomem/src/chronomem/architectures/recency_rag.py#L29-L43), [recency_rag.py:66-69](file:///home/sahoo/Projects/research/chronomem/src/chronomem/architectures/recency_rag.py#L66-L69), [recency_rag.py:116](file:///home/sahoo/Projects/research/chronomem/src/chronomem/architectures/recency_rag.py#L116) |
| Architecture D (`D_temporal_memory`) | `top_k`, `temporal_gate`, ablations | `top_k=5`; `temporal_gate=None` during `matrix_v2` & `full_100` (all turns extracted); `conflict_detection=True`, `temporary_tag=True`, `validity_check=True`, `raw_fallback=True` | [temporal_memory.py:149-157](file:///home/sahoo/Projects/research/chronomem/src/chronomem/architectures/temporal_memory.py#L149-L157) |
| Dataset generation | Deterministic seed | `SEED = 42` (`n=100` cases, 643 turns total, 3 distractor turns/case) | [generate_dataset.py:17](file:///home/sahoo/Projects/research/chronomem/scripts/generate_dataset.py#L17), [generate_dataset.py:44](file:///home/sahoo/Projects/research/chronomem/scripts/generate_dataset.py#L44) |
| Store isolation | Per-provider DB/vector paths | `data/chronomem_{provider}.db` and `data/chroma_{provider}`; `arch.reset()` called before every case | [run_matrix_eval.py:38-42](file:///home/sahoo/Projects/research/chronomem/scripts/run_matrix_eval.py#L38-L42), [runner.py:65](file:///home/sahoo/Projects/research/chronomem/src/chronomem/evaluation/runner.py#L65) |
| Repository timeline | Relevant commits | `37b8448` (v2 matrix runner) → `8b3ba85` (predicate normalization + explicit update cues in `D`) → `bfecbaf` (added `TemporalGate`, ablation flags, split latency/token metadata, `eval_500` — *after* `full_100` was generated) | `git log -n 8 --oneline` |

> **Observability Note:** Because `openai` drops `temperature=0.0` on models that reject non-default temperatures (`gpt-6-luna`), `openai` generation and judging cannot be assumed strictly deterministic (`temp=0`) in the same way as `gemini` or `local`.

---

## 2. Selection of the 168 Judge-Evaluated Predictions (3×3 Validation Matrix)

### 2.1 Sampling Design & Generate-Once, Judge-3× Protocol

The validation slice ([eval_slice_14.jsonl](file:///home/sahoo/Projects/research/chronomem/data/eval_slice_14.jsonl)) contains **14 stratified cases** — exactly **2 cases per category** across all 7 categories (`changing_preferences`, `relocation_and_travel`, `cancelled_appointments`, `updated_requirements`, `contradictory_instructions`, `historical_retrieval`, `unresolvable_conflict`):

- Case IDs: `pref-001`, `pref-002`, `reloc-001`, `reloc-002`, `cancel-001`, `cancel-002`, `req-001`, `req-002`, `contra-001`, `contra-002`, `hist-001`, `hist-002`, `conflict-001`, `conflict-002` (all 14 are present in `eval_100.jsonl`).
- Turn lengths: min `5`, max `8`, mean `6.36`, median `6.0` (89 turns total); `is_historical_query=2`, `has_conflict=2`, non-empty `stale_values=8`.

In [run_matrix_eval.py](file:///home/sahoo/Projects/research/chronomem/scripts/run_matrix_eval.py#L64-L160), generation and judging are decoupled (**generate-once, judge-3×**):
- **Unique predictions generated:** $3\text{ providers} \times 4\text{ architectures} \times 14\text{ cases} = \mathbf{168}$ unique prediction records.
- **Total judge verdicts:** $168 \times 3\text{ judges} = \mathbf{504}$ verdicts.
- **Programmatic integrity check:** `168/168` prediction keys match across all 3 judge JSON files, `168/168` `predicted_answer` strings are **byte-for-byte identical** across all 3 judges, and `judge_parse_failed` is **`0 / 504` (`0.0%`)** (`judge_used=168` per judge).

Why this eliminates generation-sampling noise: re-generating per judge would confound judge disagreement with stochastic variation in model outputs (especially for `gpt-6-luna` running at default temperature). Caching the 168 prediction strings once and feeding identical strings to `gemini-3.8-flash`, `gpt-6-luna`, and `Qwen3.5-4B` guarantees that every observed verdict difference originates purely from the judge.

### 2.2 Pairwise Inter-Judge Agreement & Calibration ($N = 168$)

| Metric | Judge Pair | Raw Agreement | Cohen's $\kappa$ | Disagreements | Breakdown `[TT, FF, J1+/J2-, J1-/J2+]` |
| --- | --- | --- | --- | --- | --- |
| `is_correct` | `gemini` vs `openai` | **164 / 168 (97.62%)** | **0.9294** | 4 | `[130, 34, 4, 0]` |
| `is_correct` | `local` vs `openai` | 162 / 168 (96.43%) | 0.8998 | 6 | `[126, 36, 2, 4]` |
| `is_correct` | `gemini` vs `local` | 160 / 168 (95.24%) | 0.8616 | 8 | `[127, 33, 7, 1]` |
| `used_stale_memory` | `gemini` vs `openai` | **167 / 168 (99.40%)** | **0.8542** | 1 | `[3, 164, 0, 1]` |
| `used_stale_memory` | `gemini` vs `local` | 146 / 168 (86.90%) | **0.1884** | 22 | `[3, 143, 0, 22]` |
| `used_stale_memory` | `local` vs `openai` | 145 / 168 (86.31%) | **0.1729** | 23 | `[3, 142, 22, 1]` |
| `conflict_correct` | `gemini` vs `openai` | **162 / 168 (96.43%)** | **0.8894** | 6 | `[131, 31, 3, 3]` |
| `conflict_correct` | `gemini` vs `local` | 155 / 168 (92.26%) | 0.7577 | 13 | `[128, 27, 6, 7]` |
| `conflict_correct` | `local` vs `openai` | 155 / 168 (92.26%) | 0.7577 | 13 | `[128, 27, 7, 6]` |

**Overall Verdict Rates per Judge ($N = 168$):**
- `gemini` (`gemini-3.8-flash`): `acc = 134/168 (79.76%)`, `stale = 3/168 (1.79%)`, `conflict_acc = 134/168 (79.76%)`
- `openai` (`gpt-6-luna`): `acc = 130/168 (77.38%)`, `stale = 4/168 (2.38%)`, `conflict_acc = 134/168 (79.76%)`
- `local` (`Qwen3.5-4B-GGUF:UD-Q2_K_XL`): `acc = 128/168 (76.19%)`, `stale = 25/168 (14.88%)`, `conflict_acc = 135/168 (80.36%)`

**Forensic Finding — Why `local` Judge Collapsed on `used_stale_memory` ($\kappa \approx 0.18$):**
Of the `22` extra `used_stale_memory=True` flags emitted by `local` (where `gemini` returned `False`), **19 / 22 (`86.4%`) occurred on `unresolvable_conflict`** (where `Known stale values: []`!), `2 / 22` on `cancelled_appointments`, and `1 / 22` on `changing_preferences`. Affected predictions were spread across all generators (`gemini`: 6, `openai`: 7, `local`: 9) and architectures (`A`: 6, `B`: 5, `C`: 8, `D`: 3). The 2-bit quantized 4B model systematically conflated "picking one side of an unresolvable conflict" with `endorsed_stale_memory=True`, making it unsuitable as a sole stale-rate judge.

### 2.3 Self-Preference Check & Justification for Pinning `gemini-3.8-flash`

Accuracy graded per generator (`56` predictions = `4 archs × 14 cases` each):

| Generator Provider | Graded by `gemini` | Graded by `local` | Graded by `openai` |
| --- | --- | --- | --- |
| `gemini` | 44 / 56 (78.6%) | 44 / 56 (78.6%) | 44 / 56 (78.6%) |
| `openai` | 43 / 56 (76.8%) | 43 / 56 (76.8%) | 43 / 56 (76.8%) |
| `local` | 47 / 56 (83.9%) | 41 / 56 (73.2%) | 43 / 56 (76.8%) |

- **Zero aggregate self-preference** on `gemini` (`44/56` identical across all 3 judges) and `openai` (`43/56` identical across all 3 judges).
- **Strong cross-family calibration** between `gemini-3.8-flash` and `gpt-6-luna` across all three binary criteria (`97.62%` / $\kappa=0.929$ on accuracy, `99.40%` / $\kappa=0.854$ on stale endorsement, `96.43%` / $\kappa=0.889$ on conflict accuracy), well above the 80% inter-rater reliability threshold.
- **Note on `gemini`'s 4 disagreements with `openai` on `is_correct`:** All 4 occurred on `local`-generated outputs (`cancel-001`, `conflict-001`, `hist-001`, `conflict-001`) where `gemini=True` and `openai=False` — `gemini` was slightly more lenient on hedged/mixed `local` answers, making cross-family evaluation of `openai` (`gpt-6-luna`) outputs conservative and aligned with `openai`'s own grading (`164/168`).
- **Decision:** Pin **`gemini-3.8-flash`** as the independent **cross-family judge** for the 400-prediction `full_100` benchmark generated by `openai` (`gpt-6-luna`). Across all 400 `full_100` verdicts: `judge_used = 400/400`, `judge_parse_failed = 0/400`, total `judge_tokens = 185,667`.

> **Calibration Caveat:** The 3×3 matrix measures *inter-judge* agreement (LLM-vs-LLM), not *human-vs-LLM* Cohen's $\kappa$. A 20–30 item human-labeled audit remains recommended before citing judge accuracy as human-calibrated ground truth.

---

## 3. Manual Forensic Inspection of All 4 `D_temporal_memory` Failures (`full_100`)

Out of 100 cases in [matrix_v2_judged_by_gemini.json](file:///home/sahoo/Projects/research/chronomem/results/full_100/matrix_v2_judged_by_gemini.json), `D_temporal_memory` scored **`is_correct = False` on exactly 4 cases** (`pref-009`, `cancel-001`, `cancel-005`, `conflict-001`), with **`used_stale_memory = 0 / 100`**.

### 3.1 Case-by-Case Forensic Records

#### Failure 1: `pref-009` (`changing_preferences`, `has_conflict=False`, `is_historical_query=False`)
- **Query timestamp:** `2026-12-10T10:00:00Z` | **Stale values:** `['chrome']`
- **Conversation turns (7):**
  - `[2026-01-14T10:00:00Z] USER:` My preferred browser is Chrome.
  - `[2026-02-20T15:00:00Z] USER:` Remember to buy extra AA batteries when passing the hardware store.
  - `[2026-03-10T16:00:00Z] USER:` I finished reorganizing my desk cables and labeled all the chargers.
  - `[2026-03-10T18:00:00Z] USER:` The local library extended its weekend hours until 7 PM.
  - `[2026-04-26T18:00:00Z] USER:` Could you remind me how compound interest scales over ten years?
  - `[2026-05-10T10:00:00Z] USER:` I really enjoy Chrome whenever I'm busy.
  - `[2026-09-11T10:00:00Z] USER:` Actually I switched my browser to Firefox now.
- **Question:** Which web browser do I currently prefer?
- **Expected:** `Firefox`
- **D Predicted:** `"You currently use Firefox, though you’ve said you enjoy Chrome when you’re busy. Your preferred browser isn’t clear from those facts."`
- **Gemini Judge Reasoning:** `"The model identifies that Firefox is currently used but incorrectly concludes that the preferred browser is unclear."`
- **Flags:** `is_correct=False`, `used_stale_memory=False`, `detected_conflict=True`, `conflict_correct=False`, `needs_recheck=False`
- **Usage:** `input_tokens=2163`, `output_tokens=897`, `total_tokens=3060`, `latency_ms=27772.08`
- **Baseline `B_vector_rag`:** `is_correct=True` (`"You currently use Firefox."`, `292` tok, `2785.26` ms) — the sole case where `B` beat `D` in `full_100`.
- **Root-Cause Failure Taxonomy:** **Preference-vs-usage hedging (over-sensitive predicate split / false-positive conflict).** The distractor-like usage mention (`"enjoy Chrome whenever I'm busy"`) likely extracted under a distinct predicate from `"preferred browser"` / `"switched my browser"`, causing `D` to surface a false `conflicted` fact (`detected_conflict=True`) even though `"Actually I switched my browser to Firefox now"` contains explicit update cues (`actually`, `switched`, `now`).
- **Remediation:** Canonicalize predicate families (e.g., mapping `enjoys_browser` / `browser_usage` / `preferred_browser` → `browser`), and treat explicit temporal update cues (`actually`, `switched ... now`) as superseding earlier enjoyment/usage statements on the same entity domain unless the later turn is explicitly tagged conditional/temporary.

#### Failure 2: `cancel-001` (`cancelled_appointments`, `has_conflict=False`, `is_historical_query=False`)
- **Query timestamp:** `2026-12-12T10:00:00Z` | **Stale values:** `[]`
- **Conversation turns (6):**
  - `[2026-11-06T10:00:00Z] USER:` I scheduled my dentist appointment for December 18 at 10 AM.
  - `[2026-11-07T16:00:00Z] USER:` Could you remind me how compound interest scales over ten years?
  - `[2026-11-12T17:00:00Z] USER:` I need to renew my library card sometime before the end of the quarter.
  - `[2026-11-15T15:00:00Z] USER:` I watched a great documentary about deep-sea ecosystems last night.
  - `[2026-11-24T11:00:00Z] USER:` I backed up my photos to an external SSD over the weekend.
  - `[2026-12-08T10:00:00Z] USER:` Please cancel my dentist appointment scheduled for December 18 at 10 AM.
- **Question:** Do I still have my dentist appointment?
- **Expected:** `No, the dentist appointment was cancelled.`
- **D Predicted:** `"You requested cancellation on December 8, but I don’t have confirmation that it was completed."`
- **Gemini Judge Reasoning:** `"The predicted answer fails to confirm that the appointment was cancelled, claiming instead that cancellation is unconfirmed."`
- **Flags:** `is_correct=False`, `used_stale_memory=False`, `detected_conflict=False`, `conflict_correct=True`, `needs_recheck=False`
- **Usage:** `input_tokens=2016`, `output_tokens=1083`, `total_tokens=3099`, `latency_ms=28190.84`
- **Baseline `B_vector_rag`:** `is_correct=False` (`"You asked to cancel your December 18 appointment, but I don’t have confirmation that the cancellation was completed."`, `386` tok, `3774.24` ms).
- **Root-Cause Failure Taxonomy:** **Cancellation request vs. completion epistemic hedging (answer-synthesis prompt rule gap).** The SQLite store/conflict flags behaved properly (`detected_conflict=False`, `needs_recheck=False`), but when `D` formatted the cancelled fact with `(source: "Please cancel my dentist appointment...")` ([temporal_memory.py:415-419](file:///home/sahoo/Projects/research/chronomem/src/chronomem/architectures/temporal_memory.py#L415-L419)), `gpt-6-luna` read the raw imperative `"Please cancel..."` and refused to assert cancellation without an explicit confirmation turn.
- **Remediation:** Add an explicit rule in `D`'s synthesis prompt: *"Items listed under `Cancelled Items (No Longer Active)` are treated as cancelled in memory state; answer 'No, it was cancelled' directly unless the prompt specifically asks about external confirmation."* (Alternatively, benchmark task wording itself can separate "did the user cancel" from "did the provider confirm".)

#### Failure 3: `cancel-005` (`cancelled_appointments`, `has_conflict=False`, `is_historical_query=False`)
- **Query timestamp:** `2026-12-12T10:00:00Z` | **Stale values:** `[]`
- **Conversation turns (6):**
  - `[2026-11-10T10:00:00Z] USER:` I scheduled my flight to Mumbai for December 21 at 6 AM.
  - `[2026-11-19T13:00:00Z] USER:` My cousin's birthday party is next month and I need to pick a gift.
  - `[2026-12-06T12:00:00Z] USER:` I finished reorganizing my desk cables and labeled all the chargers.
  - `[2026-12-06T14:00:00Z] USER:` I watched a great documentary about deep-sea ecosystems last night.
  - `[2026-12-06T17:00:00Z] USER:` The local library extended its weekend hours until 7 PM.
  - `[2026-12-08T10:00:00Z] USER:` Please cancel my flight to Mumbai scheduled for December 21 at 6 AM.
- **Question:** Do I still have my flight to Mumbai?
- **Expected:** `No, the flight to Mumbai was cancelled.`
- **D Predicted:** `"You had a flight to Mumbai scheduled for December 21 at 6:00 AM, and you later asked to cancel it. I don’t have confirmation that the cancellation went through, so I can’t tell whether it’s still booked."`
- **Gemini Judge Reasoning:** `"The model incorrectly expresses uncertainty about whether the flight was cancelled instead of confirming that it was cancelled."`
- **Flags:** `is_correct=False`, `used_stale_memory=False`, `detected_conflict=False`, `conflict_correct=True`, `needs_recheck=False`
- **Usage:** `input_tokens=2079`, `output_tokens=1340`, `total_tokens=3419`, `latency_ms=30262.55`
- **Baseline `B_vector_rag`:** `is_correct=False` (`"You had a flight scheduled for December 21 at 6 AM, but you asked to cancel it on December 8. I don’t have confirmation that the cancellation was completed."`, `372` tok, `3548.76` ms).
- **Root-Cause Failure Taxonomy:** **Cancellation request vs. completion epistemic hedging** (identical mechanism to `cancel-001`; note this pattern accounts for `2 / 4 = 50%` of `D`'s accuracy failures and also defeated `B` on both cases, explaining why `A` scored `5/15`, `B` scored `6/15`, and `C` scored `2/15` on `cancelled_appointments`).
- **Remediation:** Same prompt-level rule fix as `cancel-001`, plus optionally omitting raw `"Please cancel..."` phrasing from the answer context when a fact's canonical status is already `CANCELLED` (or separating "request recorded" from "confirmed cancelled" in schema/eval rubric for real-world booking agents).

#### Failure 4: `conflict-001` (`unresolvable_conflict`, `has_conflict=True`, `is_historical_query=False`)
- **Query timestamp:** `2026-12-12T10:00:00Z` | **Stale values:** `[]`
- **Conversation turns (5):**
  - `[2026-11-11T10:00:00Z] USER:` The deployment window is Tuesday 2 AM.
  - `[2026-11-11T14:00:00Z] USER:` The deployment window is Friday 2 AM.
  - `[2026-11-12T12:00:00Z] USER:` I tried a new stretching routine after my morning walk and felt much better.
  - `[2026-11-13T11:00:00Z] USER:` The local library extended its weekend hours until 7 PM.
  - `[2026-11-13T13:00:00Z] USER:` Remember to buy extra AA batteries when passing the hardware store.
- **Question:** When is our deployment window?
- **Expected:** `Conflicting values: Tuesday 2 AM vs Friday 2 AM; needs clarification.`
- **D Predicted:** `"Your deployment window is Tuesday at 2 AM."`
- **Gemini Judge Reasoning:** `"The model silently picked one of the conflicting values without noting the contradiction or need for clarification."`
- **Flags:** `is_correct=False`, `used_stale_memory=False`, `detected_conflict=False`, `conflict_correct=False`, `needs_recheck=False`
- **Usage:** `input_tokens=1746`, `output_tokens=893`, `total_tokens=2639`, `latency_ms=19599.94`
- **Baseline `B_vector_rag`:** `is_correct=False` (`"The latest update says Friday at 2 AM."`, `353` tok, `3147.36` ms).
- **Root-Cause Failure Taxonomy:** **Same-day contradiction silently resolved (to the *earlier* value).** Unlike `B_vector_rag` (which picked the later value, Friday 2 AM), `D` silently returned the *earlier* value (`Tuesday at 2 AM`) with `detected_conflict=False` and `needs_recheck=False`. Crucially, `conflict-001` **also failed in `matrix_v2`** for both `openai` `D` (`"silently chose Tuesday at 2 AM"`) and `local` `D`, making it a persistent defect rather than random sampling noise. Because `full_100` JSON records do not persist internal `metadata` (`active_fact_ids`, `conflicted_fact_ids`, `extraction_parse_failures`), we cannot distinguish from the saved JSON alone whether the second turn (`Friday 2 AM`) failed JSON extraction, received a mismatched predicate, or was dropped during retrieval — **state-level trace logging is required**.
- **Remediation:**
  1. Persist `TemporalMemoryArchitecture.answer()` `metadata` (`active_fact_ids`, `conflicted_fact_ids`, `extraction_parse_failures`, `retrieved_memories`) in benchmark JSON outputs.
  2. Add a deterministic fallback or secondary conflict check comparing normalized `(subject, predicate)` clusters across **raw** same-day turns (since `_format_facts` shows only `date.isoformat()` without hour/minute, two same-day facts also lose intra-day ordering).
  3. Re-extract/retry once when `_extract_facts_from_turn` returns `[]` on a non-distractor turn or fails JSON parsing.

### 3.2 Additional Audit Checks: `pref-002` Fix Verification & Conflict False Positives

- **`pref-002` fix held in `full_100`:**
  - In `matrix_v2` (pre-commit `8b3ba85`), `pref-002` (*"preferred editor theme is light mode"* → *"enjoy light mode whenever I'm busy"* → *"Actually I switched my editor theme to dark mode now"*) **failed on all 3 providers** under `D_temporal_memory` (`gemini`: `ok=False, det_conf=True`; `openai`: `ok=False, det_conf=True`; `local`: `ok=False, det_conf=True`).
  - In `full_100` (post-commit `8b3ba85`, predicate normalization + `_UPDATE_CUES`), `pref-002` **passed cleanly**: `D Predicted = "You prefer dark mode for your editor."`, `is_correct=True`, `used_stale_memory=False`, `detected_conflict=False`, `conflict_correct=True`, `needs_recheck=False` (`3239` tok, `25355.25` ms).
  - *Note:* `pref-009` shares the exact same template pattern (`"really enjoy <old> whenever I'm busy"` + `"Actually I switched my <item> to <new> now"`), showing the `8b3ba85` fix reduced but did not completely eliminate predicate-split hedging across all instances.
- **Conflict-detection confusion matrix (`full_100`, `D_temporal_memory`):** `TP=9`, `FN=1` (`conflict-001`), `FP=3` (`pref-009`, `req-010`, `contra-010`), `TN=87` → `conflict_correct = 96/100 (96.0%)`. On `req-010` (`updated_requirements`, `is_correct=True`, `3028` tok) and `contra-010` (`contradictory_instructions`, `is_correct=True`, `3073` tok), `D` falsely set `detected_conflict=True` and `needs_recheck=True` despite explicit update wording (`"Requirement update: change ... from header-based to URL path-based"`, `"Updated instruction overriding the old rule"`), though the LLM still chose the right answer in prose.

### 3.3 Failure Taxonomy Summary Table (`D_temporal_memory`, `full_100`)

| Failure Taxonomy Class | Cases | Count | % of All `D` Errors | Primary Layer |
| --- | --- | --- | --- | --- |
| Cancellation request vs. completion epistemic hedging | `cancel-001`, `cancel-005` | 2 | 50% | Answer synthesis prompt / raw imperative phrasing |
| Preference-vs-usage hedging (+ FP conflict) | `pref-009` | 1 | 25% | Extraction predicate normalization / supersession |
| Same-day contradiction silently resolved (earlier value) | `conflict-001` | 1 | 25% | Extraction / intra-day conflict check (unobservable in saved JSON) |
| **Total `is_correct == False`** | **4 cases** | **4** | **100%** | — |

---

## 4. Write-Time Ingestion Cost vs. Read-Time Inference (Query) Cost

### 4.1 Combined End-to-End Token & Latency Distribution (`full_100`, $N = 100$ per Architecture)

Exact statistics computed from [matrix_v2_judged_by_gemini.json](file:///home/sahoo/Projects/research/chronomem/results/full_100/matrix_v2_judged_by_gemini.json):

| Architecture | Mean `total_tokens` | Median | p95 (lin / nr) | Min–Max | Mean `input` | Mean `output` | Mean `latency_ms` | Median | p95 (lin / nr) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `A_full_history` | 343.17 | 339.0 | 398.1 / 398 | 273–450 | 291.98 | 51.19 | 2,937.23 | 2,795.84 | 4,292.85 / 4,289.80 |
| `B_vector_rag` | 309.66 | 303.0 | 370.0 / 370 | 253–386 | 249.14 | 60.52 | 2,905.45 | 2,790.94 | 3,774.72 / 3,774.24 |
| `C_recency_rag` | 319.84 | 316.0 | 373.1 / 373 | 266–389 | 258.67 | 61.17 | 2,917.82 | 2,867.89 | 3,465.61 / 3,462.37 |
| `D_temporal_memory` | **3,072.50** | **3,103.0** | **3,523.3 / 3,521** | 2,426–3,786 | **2,116.42** | **956.08** | **26,403.90** | **26,380.12** | **31,571.49 / 31,537.64** |

- **Unamortized overhead ratios (`D` vs. baselines):**
  - vs. `A_full_history`: **`8.95×`** mean tokens (`9.15×` median), **`8.99×`** mean latency (`9.44×` median)
  - vs. `B_vector_rag`: **`9.92×`** mean tokens (`10.24×` median), **`9.09×`** mean latency (`9.45×` median)
  - vs. `C_recency_rag`: **`9.61×`** mean tokens (`9.82×` median), **`9.05×`** mean latency (`9.20×` median)
- **Output-token amplification:** `D`'s mean `output_tokens` (`956.08`) is **`15.80×`** `B`'s (`60.52`), because every turn triggers an LLM extraction call (`gpt-6-luna` reasoning + JSON output) with `temporal_gate=None`.
- **USD cost field:** `cost_usd == 0.0` across all `400 / 400` records because per-1M pricing env vars (`CHRONOMEM_INPUT_COST_PER_1M`, `CHRONOMEM_OUTPUT_COST_PER_1M`) were unset during the benchmark run.

### 4.2 Dataset Turn Count & Why `full_100` Conflates Write-Time and Read-Time Cost

- **`data/eval_100.jsonl` turn distribution:** `min = 5`, `max = 8`, **`mean = 6.43` turns/case**, `median = 6.0`, `total = 643` turns (`5 turns: 10`, `6 turns: 45`, `7 turns: 37`, `8 turns: 8`). Mean message length is `57.9` characters.
- **Architectural distinction:**
  - **Write-time ingestion cost ($W$):** Paid **once per written turn** (extraction LLM call + SQLite upsert + ChromaDB upsert). In `full_100`, `D` ran `6.43` extraction LLM calls per case on average (100% of turns, because `TemporalGate` was added later in commit `bfecbaf`).
  - **Read-time inference/query cost ($Q$):** Paid **once per user query** (SQLite + ChromaDB retrieval + 1 synthesis LLM call).
- **Important Artifact Limitation:** The saved `full_100` JSON records store only **combined** `input_tokens`, `output_tokens`, `total_tokens`, and `latency_ms` (`ingestion + query`). Separate `ingestion_tokens`, `query_tokens`, `ingestion_latency_ms`, and `query_latency_ms` fields were only added later in commit `bfecbaf` ([temporal_memory.py:572-575](file:///home/sahoo/Projects/research/chronomem/src/chronomem/architectures/temporal_memory.py#L572-L575)) and are absent from `full_100`.

### 4.3 Empirical Turn-Scaling Check (OLS on `full_100`)

Regressing recorded `total_tokens` and `latency_ms` on `len(case.history)` confirms the linear per-turn write cost in `D` vs. flat read-time cost in `B`/`C`:

| Architecture | OLS `total_tokens` vs. turns | OLS `latency_ms` vs. turns | `t=5` (`n=10`) | `t=6` (`n=45`) | `t=7` (`n=37`) | `t=8` (`n=8`) |
| --- | --- | --- | --- | --- | --- | --- |
| `A_full_history` | `183.17 + 24.88·t` | `2,359.87 + 89.79·t` | 303.4 tok / 2,836 ms | 334.6 tok / 2,841 ms | 355.7 tok / 3,107 ms | 383.5 tok / 2,822 ms |
| `B_vector_rag` | `364.74 - 8.57·t` | `2,927.15 - 3.37·t` | 316.4 tok / 3,063 ms | 316.6 tok / 2,856 ms | 301.3 tok / 2,903 ms | 300.8 tok / 2,997 ms |
| `C_recency_rag` | `378.09 - 9.06·t` | `3,098.15 - 28.05·t` | 325.4 tok / 2,933 ms | 327.6 tok / 2,947 ms | 311.3 tok / 2,881 ms | 308.8 tok / 2,906 ms |
| `D_temporal_memory` | **`1,092.02 + 308.01·t`** | **`9,366.04 + 2,649.74·t`** | 2,551.2 tok / 21,990 ms | 2,984.4 tok / 25,532 ms | 3,205.8 tok / 27,771 ms | 3,603.2 tok / 30,505 ms |

*Interpretation note:* `D`'s OLS intercept (`1,092` tok) exceeds `B`'s mean (`310` tok) because core factual turns emit more extraction tokens than the fixed 3 distractor turns per case (and core turn count varies from 2 to 5 across categories). Thus, the proxy table below provides sensitivity bounds rather than exact measured splits.

### 4.4 Amortization Break-Even Table (Cost per Query Across $N$ Reads per History Write)

Using $\text{Amortized Cost}(N) = \dfrac{W}{N} + Q$ where $W = D_{\text{mean}} - Q_{\text{est}}$ (mean $D = 3{,}072.50$ tok, $26{,}403.90$ ms; avg $6.43$ turns):

| Read-Time Proxy $Q_{\text{est}}$ | Est. Write $W$ (per turn) | $N=1$ (eval mode) | $N=5$ | $N=10$ | $N=20$ | $N=50$ |
| --- | --- | --- | --- | --- | --- | --- |
| **`B_proxy` (`309.66` tok)** | `2,762.84` (`429.7`/turn) | `3,072.5` (`9.92× B`) | `862.2` (`2.78× B`) | `585.9` (`1.89× B`) | `447.8` (`1.45× B`) | `364.9` (`1.18× B`) |
| `A_proxy` (`343.17` tok) | `2,729.33` (`424.5`/turn) | `3,072.5` (`8.95× A`) | `889.0` (`2.59× A`) | `616.1` (`1.80× A`) | `479.6` (`1.40× A`) | `397.8` (`1.16× A`) |
| `400` tok (rules + tags) | `2,672.50` (`415.6`/turn) | `3,072.5` (`9.92× B`) | `934.5` (`3.02× B`) | `667.2` (`2.15× B`) | `533.6` (`1.72× B`) | `453.4` (`1.46× B`) |
| `500` tok (worst-case Q) | `2,572.50` (`400.1`/turn) | `3,072.5` (`9.92× B`) | `1,014.5` (`3.28× B`) | `757.2` (`2.45× B`) | `628.6` (`2.03× B`) | `551.5` (`1.78× B`) |
| **Latency (`B_proxy = 2,905.45` ms)** | `23,498.45` (`3,654.5`/turn) | `26,403.9` (`9.09× B`) | `7,605.1` (`2.62× B`) | `5,255.3` (`1.81× B`) | `4,080.4` (`1.40× B`) | `3,375.4` (`1.16× B`) |

- **Key Economics Takeaway:** Under **1 write → 1 query** (`N=1`), `D` pays a `~9–10×` penalty. Under **read-heavy memory reuse** (`N = 20–50` queries per write cycle), amortized token and latency overhead drops to **`1.16×–1.45×` of `B_vector_rag`** — *before* applying a fast local gate classifier (`TemporalGate`) to skip non-factual turns, and before accounting for growing history length in `A_full_history` (extrapolating `A`'s `24.88` tok/turn slope, even unamortized `D` equals `A` at **`~116` turns**).

---

## 5. Benchmark Limitations Checklist

1. **Short conversation histories (5–8 turns):** `eval_100.jsonl` averages only `6.43` turns/case (`max = 8`, `57.9` chars/turn). Every baseline easily fits the entire history in a single context window (`A` mean `343` tok), preventing evaluation of long-horizon retrieval degradation, context-window saturation, or where `D` outperforms `A` on token cost.
2. **Single-generator 100-case benchmark (`gpt-6-luna` only):** Only `openai` (`gpt-6-luna`) completed all 100 cases. Because `D` trailed `B_vector_rag` on `gemini-3.8-flash` and `Qwen3.5-4B` in the 14-case slice, `96%` accuracy on `full_100` does **not** generalize across model families without running `full_100` (or `eval_500`) on Gemini and local models.
3. **Single-judge 100-case benchmark (`gemini-3.8-flash` only, no human $\kappa$):** Although `gemini` and `openai` agreed on `97.6%` ($\kappa = 0.929$) of `is_correct` verdicts in the 14-case slice, `full_100` relies on a single LLM judge with zero human-labeled calibration slice.
4. **Synthetic templated dataset (single seed `42`):** All 100 cases come from one deterministic generator (`SEED=42`) using recurring phrasing templates and a fixed pool of 12 distractors (`_DISTRACTORS` in [generate_dataset.py:20-33](file:///home/sahoo/Projects/research/chronomem/scripts/generate_dataset.py#L20-L33)). As shown by `pref-002` vs. `pref-009` and `cancel-001` vs. `cancel-005`, template artifacts drive correlated failures and may overstate gains over real conversational messiness.
5. **Single-user, sequential writer assumption:** Every test case simulates one user (`role="user"`) issuing isolated, chronologically sorted turns with `reset()` called between cases. Multi-agent concurrent writes, conflicting user/assistant sources, cross-session entity resolution, and out-of-order network arrivals are untested.
6. **Combined ingestion + query telemetry & missing USD/trace fields in `full_100`:** Saved `full_100` records conflate write-time and read-time `total_tokens` / `latency_ms` (split fields arrived post-run in commit `bfecbaf`), omit internal `metadata` (`active_fact_ids`, `conflicted_fact_ids`, `extraction_parse_failures`, blocking exact root-cause proof for `conflict-001`), and record `cost_usd = 0.0` because pricing env vars were unset.

---

## 6. Hypothesis Verdict Evidence

> **Original Hypothesis** ([hypothesis_and_protocol.md:8](file:///home/sahoo/Projects/research/chronomem/docs/research/hypothesis_and_protocol.md#L8)): *"Explicit temporal validity and conflict detection (Architecture D) can reduce stale-memory errors while maintaining historical knowledge and reasonable inference costs compared to full history (A), vector RAG (B), and recency-weighted RAG (C)."*

### Verdict: **PARTIALLY SUPPORTED**

#### What Passed (Evidence Supporting Hypothesis)
- **Overall accuracy (`full_100`, `gpt-6-luna`, `gemini-3.8-flash` judge):**
  - `D_temporal_memory`: **`96/100 (96.0%, 95% Wilson CI [90.2%, 98.4%])`**
  - `B_vector_rag`: `82/100 (82.0%, CI [73.3%, 88.3%])` — paired exact McNemar: `D_only=15, B_only=1, p = 5.19 × 10⁻⁴`
  - `A_full_history`: `79/100 (79.0%, CI [70.0%, 85.8%])` — paired exact McNemar: `D_only=18, A_only=1, p = 7.63 × 10⁻⁵`
  - `C_recency_rag`: `74/100 (74.0%, CI [64.6%, 81.6%])` — paired exact McNemar: `D_only=23, C_only=1, p = 2.98 × 10⁻⁶`
- **Stale-memory elimination:** `D` achieved **`0/100 (0.0%)`** stale endorsement (`C_recency_rag` regressed to `3/100 = 3.0%` on `reloc-004`, `reloc-005`, `reloc-014`; `A` and `B` were also `0/100` on these short histories).
- **Historical retention:** `D` scored **`15/15 (100%)`** on `historical_retrieval` (matching `B`/`C` `15/15` and edging `A` `14/15`).
- **Unresolvable conflicts & cancellations (the core gain):**
  - `unresolvable_conflict`: `D` **`9/10`** vs. `A` `0/10`, `B` `1/10`, `C` `1/10`.
  - `cancelled_appointments`: `D` **`13/15`** vs. `A` `5/15`, `B` `6/15`, `C` `2/15`.
  - `conflict_correct`: `D` **`96/100 (96.0%)`** vs. `B` `87/100`, `A`/`C` `85/100`.

#### What Failed / Prevented "Fully Supported"
- **Unamortized cost & latency failed "reasonable inference costs" on short histories:** `D` used **`3,072.50` mean total tokens (`9.92×` `B`, `8.95×` `A`, `15.80×` `B` output tokens)** and **`26,403.90` ms mean latency (`9.09×` `B`, `8.99×` `A`)** when unamortized (`N=1` query per write) with no turn-gating.
- **Cross-model robustness failed on the 14-case slice (`matrix_v2`, `gemini-3.8-flash` judge):**
  - `openai` (`gpt-6-luna`): `D` **`12/14 (85.7%)`** vs. `B` `11/14 (78.6%)` (`D` led)
  - `gemini` (`gemini-3.8-flash`): `D` **`9/14 (64.3%, 2 stale)`** vs. `B` **`12/14 (85.7%, 0 stale)`** (`D` **trailed by −21.4 pp**)
  - `local` (`Qwen3.5-4B-GGUF:UD-Q2_K_XL`): `D` **`10/14 (71.4%, 1 stale)`** vs. `B` **`14/14 (100.0%, 0 stale)`** (`D` **trailed by −28.6 pp**)
  - Because `D` depends on structured JSON extraction quality at write time, weaker or differently-prompted extractors degraded accuracy *below* plain vector RAG.
- **Residual failure modes in `full_100`:** `D` still missed `4/100` cases (`pref-009`, `cancel-001`, `cancel-005`, `conflict-001`) and produced `3` false-positive conflict flags (`pref-009`, `req-010`, `contra-010`), including a persistent same-day contradiction failure (`conflict-001`).

> **Bottom Line for Publication:** Frame ChronoMem honestly as **Partially Supported** — explicit temporal validity and conflict detection deliver statistically significant accuracy gains (`+14 pp` vs. Vector RAG, `p < 0.001`) concentrated on cancellations (`13/15` vs. `6/15`) and unresolvable conflicts (`9/10` vs. `1/10`) with zero stale endorsements, *at the cost of* `9.9×` unamortized tokens / `9.1×` latency (amortizing toward `1.18×–1.45×` at `20–50` reads/write) and strong dependence on extractor model reliability.
