"""Architecture D: ChronoMem temporal memory with conflict detection and validity checking.

Pipeline (mirrors architecture diagram):
  Ingest: Conversation -> Memory Extraction -> Conflict Detection
            ├──> SQLiteTemporalStore (validity intervals, status, supersession)
            └──> VectorStore (semantic fallback & hybrid retrieval)
  Query:  (SQLite + Vector + Query) -> Memory Retrieval -> Validity Check -> Still valid?
            ├── Yes       -> LLM Reasoning -> Grounded Response
            └── Uncertain -> Recheck or Clarify -> LLM Reasoning -> Grounded Response
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from chronomem.architectures.base import SYSTEM_PROMPT, MemoryArchitecture
from chronomem.classifier.gate import TemporalGate
from chronomem.config import Settings
from chronomem.llm.base import LLMProvider
from chronomem.schemas import (
    ArchitectureID,
    ConversationTurn,
    MemoryPrediction,
    TemporalFact,
)
from chronomem.storage.sqlite_store import SQLiteTemporalStore
from chronomem.storage.vector_store import ChromaVectorStore, VectorStore

_EXTRACTION_SYSTEM_PROMPT = (
    "You extract atomic factual memories from a single user message. "
    "Respond ONLY with a valid JSON array (no prose, no markdown fences). "
    "Each element must have keys: "
    '"subject" (string, default "user"), '
    '"predicate" (short snake_case verb/relation, e.g. "lives_in", "visiting", '
    '"morning_drink", "meeting", "project_requirement", "instruction"), '
    '"value" (concise string), '
    '"is_temporary" (boolean — true ONLY for short trips, visits, temporary stays, or '
    "this-week events), "
    '"is_cancellation" (boolean — true ONLY when cancelling/deleting an appointment, booking, '
    "or scheduled event; FALSE for updated rules or overriding instructions), "
    '"is_explicit_update" (boolean — true when explicitly replacing an older fact, e.g. '
    '"moved", "switched", "returned", "now", "changed from X to Y", "updated", '
    '"overriding the old rule"), '
    '"confidence" (float 0.0-1.0). '
    "If there are no factual memories (small talk/unrelated), return []."
)

_HISTORICAL_CUES = re.compile(
    r"\b("
    r"did i|was i|were we|used to|previously|before|earlier|last year|last month|"
    r"back in|originally|initially|formerly|prior to|when did|"
    r"in (january|february|march|april|may|june|july|august|september|october|november|december)"
    r")\b",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "do", "does", "did",
        "i", "my", "me", "in", "on", "at", "to", "for", "of", "and", "or",
        "what", "where", "when", "who", "how", "which", "now", "currently",
        "live", "lives", "still", "have", "has", "had",
    }
)


def _ensure_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _parse_json_array(raw_text: str) -> list[dict[str, Any]] | None:
    """Defensively parse a JSON array from LLM output (handles code fences & extra prose)."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, list) else None
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, list) else None
        except json.JSONDecodeError:
            return None


_UPDATE_CUES = re.compile(
    r"\b("
    r"actually|switched|moved to|returned to|changed|updated|overriding|override|"
    r"replaced|instead of|no longer|from .+ to|now\b"
    r")\b",
    re.IGNORECASE,
)

_PREDICATE_PREFIXES = ("preferred_", "current_", "favorite_", "favourite_", "active_")
_PREDICATE_SUFFIXES = ("_preference", "_setting", "_rule", "_value")


def _normalize_predicate(predicate: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", predicate.strip().lower()).strip("_")
    for prefix in _PREDICATE_PREFIXES:
        if cleaned.startswith(prefix) and len(cleaned) > len(prefix):
            cleaned = cleaned[len(prefix) :]
    for suffix in _PREDICATE_SUFFIXES:
        if cleaned.endswith(suffix) and len(cleaned) > len(suffix):
            cleaned = cleaned[: -len(suffix)]
    return cleaned or "fact"


def _has_update_cue(text: str) -> bool:
    return bool(_UPDATE_CUES.search(text))


def _normalize_value(value: str) -> str:
    return " ".join(value.strip().lower().split())


def is_historical_question(question: str) -> bool:
    """Heuristic check for questions asking about a past point in time."""
    return bool(_HISTORICAL_CUES.search(question))


def _query_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


class TemporalMemoryArchitecture(MemoryArchitecture):
    """Proposed ChronoMem architecture (SQLite temporal store + conflict check + hybrid RAG)."""

    architecture_id: ArchitectureID = "D_temporal_memory"

    def __init__(
        self,
        llm: LLMProvider,
        settings: Settings,
        *,
        temporal_store: SQLiteTemporalStore | None = None,
        vector_store: VectorStore | None = None,
        top_k: int = 5,
        collection_name: str = "chronomem_temporal_memory",
        owns_temporal_store: bool = False,
        temporal_gate: TemporalGate | None = None,
        gate_threshold: float = 0.5,
        enable_conflict_detection: bool = True,
        enable_temporary_tag: bool = True,
        enable_validity_check: bool = True,
        enable_raw_fallback: bool = True,
    ) -> None:
        super().__init__(llm, settings)
        self.top_k = top_k
        self._collection_name = collection_name
        self._temporal_store = temporal_store
        self._vector_store = vector_store
        self._owns_temporal_store = owns_temporal_store
        self._temporal_gate = temporal_gate
        self._gate_threshold = gate_threshold
        self.enable_conflict_detection = enable_conflict_detection
        self.enable_temporary_tag = enable_temporary_tag
        self.enable_validity_check = enable_validity_check
        self.enable_raw_fallback = enable_raw_fallback
        self._turns: list[ConversationTurn] = []

        # Per-case telemetry (accounted in prediction totals for honest A/B/C/D comparison)
        self._ingestion_input_tokens = 0
        self._ingestion_output_tokens = 0
        self._ingestion_total_tokens = 0
        self._ingestion_latency_ms = 0.0
        self._extraction_parse_failures = 0
        self._extracted_facts_count = 0
        self._skipped_extraction_turns = 0

    def _sql(self) -> SQLiteTemporalStore:
        if self._temporal_store is None:
            self._temporal_store = SQLiteTemporalStore(self.settings.sqlite_path)
            self._owns_temporal_store = True
        return self._temporal_store

    def _vec(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = ChromaVectorStore(
                persist_dir=self.settings.chroma_path,
                collection_name=self._collection_name,
                embedding_model=self.settings.embedding_model,
            )
        return self._vector_store

    def reset(self) -> None:
        self._turns = []
        self._ingestion_input_tokens = 0
        self._ingestion_output_tokens = 0
        self._ingestion_total_tokens = 0
        self._ingestion_latency_ms = 0.0
        self._extraction_parse_failures = 0
        self._extracted_facts_count = 0
        self._skipped_extraction_turns = 0
        self._sql().clear()
        self._vec().reset_collection()

    def _extract_facts_from_turn(
        self, turn: ConversationTurn
    ) -> list[tuple[TemporalFact, bool, bool]]:
        """Run LLM extraction on one turn. Returns (fact, is_cancellation, is_explicit_update)."""
        prompt = (
            f"Message timestamp: {turn.timestamp.isoformat()}\n"
            f"Role: {turn.role}\n"
            f"Message: {turn.content}"
        )
        resp = self.llm.generate(
            prompt,
            system_instruction=_EXTRACTION_SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=512,
        )
        self._ingestion_input_tokens += resp.input_tokens
        self._ingestion_output_tokens += resp.output_tokens
        self._ingestion_total_tokens += resp.total_tokens
        self._ingestion_latency_ms += resp.latency_ms

        items = _parse_json_array(resp.text)
        if items is None:
            self._extraction_parse_failures += 1
            return []

        results: list[tuple[TemporalFact, bool, bool]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            value = str(item.get("value", "")).strip()
            if not value:
                continue
            subject = str(item.get("subject", "user")).strip().lower() or "user"
            predicate = _normalize_predicate(str(item.get("predicate", "fact")))
            is_temp = bool(item.get("is_temporary", False))
            is_cancel = bool(item.get("is_cancellation", False))
            is_update = bool(item.get("is_explicit_update", False))
            raw_conf = item.get("confidence", 0.9)
            try:
                confidence = max(0.0, min(1.0, float(raw_conf)))
            except (TypeError, ValueError):
                confidence = 0.9

            fact = TemporalFact(
                fact_id=f"{turn.turn_id}_{uuid4().hex[:8]}",
                subject=subject,
                predicate=predicate,
                value=value,
                observed_at=_ensure_utc(turn.timestamp),
                valid_from=_ensure_utc(turn.timestamp),
                status="temporary" if is_temp else "active",
                is_temporary=is_temp,
                source_turn_id=turn.turn_id,
                confidence=confidence,
                raw_text=turn.content,
            )
            results.append((fact, is_cancel, is_update))
        return results

    def _resolve_and_store_fact(
        self,
        fact: TemporalFact,
        *,
        is_cancellation: bool,
        is_explicit_update: bool,
    ) -> TemporalFact:
        """Apply conflict detection & temporal validity rules before persisting to SQLite."""
        store = self._sql()
        existing = store.query_facts(
            subject=fact.subject,
            predicate=fact.predicate,
            statuses=("active", "conflicted"),
        )
        new_norm = _normalize_value(fact.value)

        if fact.is_temporary and self.enable_temporary_tag:
            # Temporary states (e.g. visiting Bengaluru) never overwrite permanent active facts.
            fact.status = "temporary"
            store.upsert_fact(fact)
            return fact

        if is_cancellation:
            for prev in existing:
                if (
                    _normalize_value(prev.value) == new_norm
                    or new_norm in _normalize_value(prev.value)
                    or _normalize_value(prev.value) in new_norm
                    or len(existing) == 1
                ):
                    store.mark_status(prev.fact_id, "cancelled", valid_until=fact.observed_at)
            fact.status = "cancelled"
            fact.valid_until = fact.observed_at
            store.upsert_fact(fact)
            return fact

        same_value = [p for p in existing if _normalize_value(p.value) == new_norm]
        if same_value and not any(p.status == "conflicted" for p in existing):
            # Re-confirmation of the same active fact (e.g. returning to a city after supersession)
            fact.status = "active"
            fact.supersedes_fact_id = same_value[-1].fact_id
            store.upsert_fact(fact)
            return fact

        differing = [p for p in existing if _normalize_value(p.value) != new_norm]
        if differing:
            if (
                not self.enable_conflict_detection
                or is_explicit_update
                or _has_update_cue(fact.raw_text)
            ):
                # Clear supersession (or conflict detection ablated): close out old values.
                for prev in differing:
                    store.mark_status(prev.fact_id, "superseded", valid_until=fact.observed_at)
                fact.status = "active"
                fact.supersedes_fact_id = differing[-1].fact_id
                store.upsert_fact(fact)
                return fact
            # Ambiguous / contradictory fact with no explicit update -> flag conflict!
            for prev in differing:
                store.mark_status(prev.fact_id, "conflicted")
            fact.status = "conflicted"
            store.upsert_fact(fact)
            return fact

        fact.status = "active"
        store.upsert_fact(fact)
        return fact

    def ingest(self, turns: Sequence[ConversationTurn]) -> None:
        ordered = sorted(turns, key=lambda t: _ensure_utc(t.timestamp))
        if not ordered:
            return
        self._turns.extend(ordered)

        vec_ids: list[str] = []
        vec_texts: list[str] = []
        vec_metas: list[dict[str, Any]] = []

        for turn in ordered:
            if self._temporal_gate is not None and not self._temporal_gate.needs_temporal(
                turn.content, threshold=self._gate_threshold
            ):
                self._skipped_extraction_turns += 1
                vec_ids.append(turn.turn_id)
                vec_texts.append(turn.content)
                vec_metas.append(
                    {
                        "turn_id": turn.turn_id,
                        "timestamp": turn.timestamp.isoformat(),
                        "role": turn.role,
                        "status": "gated_raw",
                    }
                )
                continue

            extracted = self._extract_facts_from_turn(turn)
            if not extracted:
                # Always index raw turn into vector store as fallback.
                vec_ids.append(turn.turn_id)
                vec_texts.append(turn.content)
                vec_metas.append(
                    {
                        "turn_id": turn.turn_id,
                        "timestamp": turn.timestamp.isoformat(),
                        "role": turn.role,
                        "status": "raw",
                    }
                )
                continue

            for fact, is_cancel, is_update in extracted:
                stored = self._resolve_and_store_fact(
                    fact,
                    is_cancellation=is_cancel,
                    is_explicit_update=is_update,
                )
                self._extracted_facts_count += 1
                vec_ids.append(stored.fact_id)
                vec_texts.append(
                    f"{stored.subject} {stored.predicate.replace('_', ' ')}: "
                    f"{stored.value} ({stored.raw_text})"
                )
                vec_metas.append(
                    {
                        "fact_id": stored.fact_id,
                        "turn_id": turn.turn_id,
                        "predicate": stored.predicate,
                        "status": stored.status,
                        "is_temporary": stored.is_temporary,
                        "timestamp": stored.observed_at.isoformat(),
                        "role": turn.role,
                    }
                )

        if vec_ids:
            self._vec().add_documents(ids=vec_ids, texts=vec_texts, metadatas=vec_metas)

    def _format_facts(self, facts: Sequence[TemporalFact], *, label: str) -> str:
        if not facts:
            return ""
        lines = [f"### {label}"]
        for f in facts:
            window = f"from {f.valid_from.date().isoformat()}" if f.valid_from else ""
            if f.valid_until:
                window += f" until {f.valid_until.date().isoformat()}"
            temp_tag = " [TEMPORARY]" if f.is_temporary else ""
            lines.append(
                f"- [{f.status.upper()}{temp_tag}] ({window.strip()}) "
                f"{f.subject} {f.predicate} = {f.value} "
                f'(source: "{f.raw_text}")'
            )
        return "\n".join(lines)

    def answer(self, question: str, *, query_timestamp: datetime) -> MemoryPrediction:
        historical = is_historical_question(question)
        all_facts = self._sql().query_facts()
        vec_hits = self._vec().search(question, top_k=self.top_k)

        # Match relevant facts via vector hits OR keyword overlap with predicate/value/raw_text.
        hit_fact_ids = {
            str(d.metadata["fact_id"]) for d in vec_hits if d.metadata.get("fact_id")
        }
        q_toks = _query_tokens(question)

        keyword_matched_facts: list[TemporalFact] = []
        relevant_facts: list[TemporalFact] = []
        for fact in all_facts:
            fact_text = f"{fact.predicate.replace('_', ' ')} {fact.value} {fact.raw_text}"
            has_kw = bool(q_toks and (q_toks & _query_tokens(fact_text)))
            if has_kw:
                keyword_matched_facts.append(fact)
            if fact.fact_id in hit_fact_ids or has_kw:
                relevant_facts.append(fact)

        # Fallback: also scan raw conversation turns if structured facts missed query keywords.
        raw_fallback_turns = [
            t
            for t in self._turns
            if q_toks and (q_toks & _query_tokens(t.content))
        ]
        if not relevant_facts:
            relevant_facts = all_facts

        active = [f for f in relevant_facts if f.status == "active"]
        temporary = [f for f in relevant_facts if f.status == "temporary"]
        conflicted = [f for f in relevant_facts if f.status == "conflicted"]
        superseded = [f for f in relevant_facts if f.status == "superseded"]
        cancelled = [f for f in relevant_facts if f.status == "cancelled"]

        detected_conflict = len(conflicted) > 0 if self.enable_validity_check else False
        needs_recheck = (
            detected_conflict
            or (
                not historical
                and len(active) == 0
                and len(cancelled) == 0
                and not raw_fallback_turns
            )
            if self.enable_validity_check
            else False
        )
        validity_state = "uncertain" if needs_recheck else "yes"

        sections: list[str] = []
        if historical:
            sections.append(
                self._format_facts(
                    sorted(relevant_facts, key=lambda f: f.observed_at),
                    label="Full Temporal Timeline (Historical Query)",
                )
            )
        else:
            if active:
                sections.append(
                    self._format_facts(active, label="Currently Valid Facts")
                )
            if temporary:
                sections.append(
                    self._format_facts(
                        temporary,
                        label="Temporary States (Do NOT Override Permanent Facts)",
                    )
                )
            if conflicted:
                sections.append(
                    self._format_facts(
                        conflicted,
                        label="CONFLICTED Facts (Unresolved Contradiction)",
                    )
                )
            if cancelled:
                sections.append(
                    self._format_facts(
                        cancelled,
                        label="Cancelled Items (No Longer Active)",
                    )
                )

        # Raw-turn fallback: protect against extraction misses masked by unrelated distractors.
        if self.enable_raw_fallback and (
            (not keyword_matched_facts and raw_fallback_turns)
            or (not any(sections) and (raw_fallback_turns or vec_hits))
        ):
            fallback_lines = [
                f"- [{t.timestamp.isoformat()}] {t.role.upper()}: {t.content}"
                for t in raw_fallback_turns
            ]
            if not fallback_lines:
                fallback_lines = [f"- {d.text}" for d in vec_hits]
            sections.append(
                "### Raw Matching Turns (Extraction Fallback)\n"
                + "\n".join(fallback_lines)
            )

        context = "\n\n".join(s for s in sections if s) or "(No memories available.)"
        recheck_instruction = ""
        if validity_state == "uncertain":
            recheck_instruction = (
                "\nValidity check status: UNCERTAIN. "
                "There is an unresolved conflict or missing current fact. "
                "Do NOT silently pick one value — explicitly point out the conflict/uncertainty "
                "and ask to recheck or clarify."
            )

        prompt = (
            f"Temporal memory context:\n{context}\n\n"
            f"Current date/time: {query_timestamp.isoformat()}\n"
            f"Historical query: {historical}\n"
            f"{recheck_instruction}\n"
            f"Question: {question}\n"
            "Rules:\n"
            "- For permanent-state questions (e.g. 'Where do I live?'), answer with the "
            "ACTIVE permanent fact, NEVER a TEMPORARY visit or trip.\n"
            "- If two matching facts conflict without an explicit override, report BOTH values "
            "and ask to clarify rather than guessing one.\n"
            "- Answer concisely and accurately based strictly on the valid temporal state."
        )

        resp = self.llm.generate(prompt, system_instruction=SYSTEM_PROMPT)

        total_in = self._ingestion_input_tokens + resp.input_tokens
        total_out = self._ingestion_output_tokens + resp.output_tokens
        total_tok = self._ingestion_total_tokens + resp.total_tokens
        total_lat = self._ingestion_latency_ms + resp.latency_ms
        cost = self.settings.estimate_cost_usd(total_in, total_out)

        retrieved_texts = [f"{f.predicate}: {f.value} [{f.status}]" for f in relevant_facts]
        return MemoryPrediction(
            answer=resp.text,
            retrieved_memories=retrieved_texts,
            detected_conflict=detected_conflict,
            needs_recheck=needs_recheck,
            input_tokens=total_in,
            output_tokens=total_out,
            total_tokens=total_tok,
            latency_ms=total_lat,
            cost_usd=cost,
            metadata={
                "validity_state": validity_state,
                "is_historical_query": historical,
                "extracted_facts_count": self._extracted_facts_count,
                "extraction_parse_failures": self._extraction_parse_failures,
                "skipped_extraction_turns": self._skipped_extraction_turns,
                "ingestion_tokens": self._ingestion_total_tokens,
                "query_tokens": resp.total_tokens,
                "ingestion_latency_ms": round(self._ingestion_latency_ms, 2),
                "query_latency_ms": round(resp.latency_ms, 2),
                "active_fact_ids": [f.fact_id for f in active],
                "temporary_fact_ids": [f.fact_id for f in temporary],
                "superseded_fact_ids": [f.fact_id for f in superseded],
                "cancelled_fact_ids": [f.fact_id for f in cancelled],
                "conflicted_fact_ids": [f.fact_id for f in conflicted],
            },
        )
