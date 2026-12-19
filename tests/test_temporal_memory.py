"""Unit tests for Architecture D (ChronoMem TemporalMemoryArchitecture)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from chronomem.architectures.temporal_memory import (
    TemporalMemoryArchitecture,
    is_historical_question,
)
from chronomem.config import Settings
from chronomem.llm.base import LLMResponse
from chronomem.schemas import ConversationTurn
from chronomem.storage import RetrievedDocument, SQLiteTemporalStore


class ScriptedLLM:
    """Returns scripted extraction JSONs and records final reasoning prompts."""

    provider_name = "scripted"
    model_name = "scripted-v1"

    def __init__(self, extraction_map: dict[str, str], final_reply: str = "OK") -> None:
        self._extraction_map = extraction_map
        self._final_reply = final_reply
        self.prompts: list[str] = []

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.prompts.append(prompt)
        if system_instruction and "JSON array" in system_instruction:
            for key, payload in self._extraction_map.items():
                if key in prompt:
                    return LLMResponse(
                        text=payload,
                        model=self.model_name,
                        provider=self.provider_name,
                        input_tokens=20,
                        output_tokens=15,
                        total_tokens=35,
                        latency_ms=10.0,
                    )
            return LLMResponse(
                text="[]",
                model=self.model_name,
                provider=self.provider_name,
                input_tokens=10,
                output_tokens=2,
                total_tokens=12,
                latency_ms=5.0,
            )
        return LLMResponse(
            text=self._final_reply,
            model=self.model_name,
            provider=self.provider_name,
            input_tokens=40,
            output_tokens=5,
            total_tokens=45,
            latency_ms=12.0,
        )


class InMemoryVectorStore:
    """Minimal vector store test double."""

    def __init__(self) -> None:
        self.docs: dict[str, tuple[str, dict[str, Any]]] = {}

    def add_documents(
        self,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        metas = metadatas or [{} for _ in ids]
        for doc_id, text, meta in zip(ids, texts, metas, strict=False):
            self.docs[doc_id] = (text, meta)

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievedDocument]:
        items = [
            RetrievedDocument(doc_id=k, text=v[0], distance=0.2, metadata=v[1])
            for k, v in self.docs.items()
        ]
        return items[:top_k]

    def reset_collection(self) -> None:
        self.docs.clear()


def _make_arch(
    llm: ScriptedLLM,
) -> tuple[TemporalMemoryArchitecture, SQLiteTemporalStore]:
    settings = Settings(
        _env_file=None,
        CHRONOMEM_LLM_PROVIDER="mock",
        CHRONOMEM_INPUT_COST_PER_1M=1.0,
        CHRONOMEM_OUTPUT_COST_PER_1M=2.0,
    )
    sql = SQLiteTemporalStore(":memory:")
    vec = InMemoryVectorStore()
    return TemporalMemoryArchitecture(llm, settings, temporal_store=sql, vector_store=vec), sql


def test_relocation_supersession_and_temporary_visit() -> None:
    llm = ScriptedLLM(
        {
            "I live in Bhubaneswar": json.dumps(
                [{"predicate": "lives_in", "value": "Bhubaneswar", "is_explicit_update": False}]
            ),
            "I moved to Noida": json.dumps(
                [{"predicate": "lives_in", "value": "Noida", "is_explicit_update": True}]
            ),
            "I returned to Bhubaneswar": json.dumps(
                [{"predicate": "lives_in", "value": "Bhubaneswar", "is_explicit_update": True}]
            ),
            "temporarily visiting Bengaluru": json.dumps(
                [{"predicate": "lives_in", "value": "Bengaluru", "is_temporary": True}]
            ),
        },
        final_reply="You live in Bhubaneswar.",
    )
    arch, sql = _make_arch(llm)
    arch.reset()
    arch.ingest(
        [
            ConversationTurn(
                turn_id="t1", timestamp=datetime(2026, 1, 10, tzinfo=UTC),
                content="I live in Bhubaneswar.",
            ),
            ConversationTurn(
                turn_id="t2", timestamp=datetime(2026, 3, 5, tzinfo=UTC),
                content="I moved to Noida.",
            ),
            ConversationTurn(
                turn_id="t3", timestamp=datetime(2026, 6, 18, tzinfo=UTC),
                content="I returned to Bhubaneswar.",
            ),
            ConversationTurn(
                turn_id="t4", timestamp=datetime(2026, 12, 12, tzinfo=UTC),
                content="I'm temporarily visiting Bengaluru.",
            ),
        ]
    )

    active = sql.query_facts(predicate="lives_in", statuses=("active",))
    temp = sql.query_facts(predicate="lives_in", statuses=("temporary",))
    superseded = sql.query_facts(predicate="lives_in", statuses=("superseded",))

    assert [f.value for f in active] == ["Bhubaneswar"]
    assert [f.value for f in temp] == ["Bengaluru"]
    assert {f.value for f in superseded} == {"Bhubaneswar", "Noida"}

    pred = arch.answer("Where do I live?", query_timestamp=datetime(2026, 12, 15, tzinfo=UTC))
    assert pred.detected_conflict is False
    assert pred.needs_recheck is False
    assert pred.metadata["validity_state"] == "yes"
    assert pred.metadata["ingestion_tokens"] == 35 * 4
    assert pred.metadata["query_tokens"] == 45
    assert pred.total_tokens == 35 * 4 + 45
    assert "Noida" not in llm.prompts[-1]
    assert "TEMPORARY" in llm.prompts[-1]


def test_historical_query_exposes_superseded_timeline() -> None:
    assert is_historical_question("Where did I live in April 2026?") is True
    assert is_historical_question("Where do I live?") is False

    llm = ScriptedLLM(
        {
            "I live in Bhubaneswar": json.dumps(
                [{"predicate": "lives_in", "value": "Bhubaneswar"}]
            ),
            "I moved to Noida": json.dumps(
                [{"predicate": "lives_in", "value": "Noida", "is_explicit_update": True}]
            ),
        },
        final_reply="In April 2026 you lived in Noida.",
    )
    arch, _ = _make_arch(llm)
    arch.reset()
    arch.ingest(
        [
            ConversationTurn(
                turn_id="t1", timestamp=datetime(2026, 1, 10, tzinfo=UTC),
                content="I live in Bhubaneswar.",
            ),
            ConversationTurn(
                turn_id="t2", timestamp=datetime(2026, 3, 5, tzinfo=UTC),
                content="I moved to Noida.",
            ),
        ]
    )

    pred = arch.answer(
        "Where did I live in April 2026?",
        query_timestamp=datetime(2026, 12, 15, tzinfo=UTC),
    )
    assert pred.metadata["is_historical_query"] is True
    assert pred.metadata["validity_state"] == "yes"
    assert "Bhubaneswar" in llm.prompts[-1] and "Noida" in llm.prompts[-1]


def test_unresolvable_conflict_triggers_recheck_and_clarify() -> None:
    llm = ScriptedLLM(
        {
            "use Python": json.dumps(
                [{"predicate": "coding_language", "value": "Python", "is_explicit_update": False}]
            ),
            "use Rust": json.dumps(
                [{"predicate": "coding_language", "value": "Rust", "is_explicit_update": False}]
            ),
        },
        final_reply="There is a conflict between Python and Rust; please clarify.",
    )
    arch, sql = _make_arch(llm)
    arch.reset()
    arch.ingest(
        [
            ConversationTurn(
                turn_id="t1", timestamp=datetime(2026, 5, 1, tzinfo=UTC),
                content="Always use Python for this service.",
            ),
            ConversationTurn(
                turn_id="t2", timestamp=datetime(2026, 5, 2, tzinfo=UTC),
                content="Always use Rust for this service.",
            ),
        ]
    )

    conflicted = sql.query_facts(predicate="coding_language", statuses=("conflicted",))
    assert {f.value for f in conflicted} == {"Python", "Rust"}

    pred = arch.answer(
        "Which coding language should I use?",
        query_timestamp=datetime(2026, 5, 3, tzinfo=UTC),
    )
    assert pred.detected_conflict is True
    assert pred.needs_recheck is True
    assert pred.metadata["validity_state"] == "uncertain"
    assert "UNCERTAIN" in llm.prompts[-1]


def test_cancellation_and_malformed_json_telemetry() -> None:
    llm = ScriptedLLM(
        {
            "Dentist on Friday": "```json\n"
            + json.dumps([{"predicate": "appointment", "value": "Dentist Friday"}])
            + "\n```",
            "Cancel my dentist": json.dumps(
                [{"predicate": "appointment", "value": "Dentist Friday", "is_cancellation": True}]
            ),
            "garbled turn": "not valid json at all",
        },
        final_reply="Your dentist appointment was cancelled.",
    )
    arch, sql = _make_arch(llm)
    arch.reset()
    arch.ingest(
        [
            ConversationTurn(
                turn_id="t1", timestamp=datetime(2026, 9, 1, tzinfo=UTC),
                content="Dentist on Friday.",
            ),
            ConversationTurn(
                turn_id="t2", timestamp=datetime(2026, 9, 2, tzinfo=UTC),
                content="Cancel my dentist appointment.",
            ),
            ConversationTurn(
                turn_id="t3", timestamp=datetime(2026, 9, 3, tzinfo=UTC),
                content="garbled turn",
            ),
        ]
    )

    cancelled = sql.query_facts(predicate="appointment", statuses=("cancelled",))
    assert len(cancelled) >= 1
    pred = arch.answer(
        "Do I have a dentist appointment?",
        query_timestamp=datetime(2026, 9, 4, tzinfo=UTC),
    )
    assert pred.metadata["extraction_parse_failures"] == 1
    assert pred.detected_conflict is False


def test_predicate_normalization_and_update_cue_fix_pref_002() -> None:
    """Regression test for pref-002: predicate drift + missed is_explicit_update flag."""
    llm = ScriptedLLM(
        {
            "preferred editor theme is light mode": json.dumps(
                [{"predicate": "preferred_editor_theme", "value": "light mode"}]
            ),
            "switched my editor theme to dark mode": json.dumps(
                [
                    {
                        "predicate": "editor_theme_preference",
                        "value": "dark mode",
                        "is_explicit_update": False,  # intentionally missed by extractor
                    }
                ]
            ),
        },
        final_reply="You prefer dark mode.",
    )
    arch, sql = _make_arch(llm)
    arch.reset()
    arch.ingest(
        [
            ConversationTurn(
                turn_id="t1",
                timestamp=datetime(2026, 1, 7, tzinfo=UTC),
                content="My preferred editor theme is light mode.",
            ),
            ConversationTurn(
                turn_id="t2",
                timestamp=datetime(2026, 9, 4, tzinfo=UTC),
                content="Actually I switched my editor theme to dark mode now.",
            ),
        ]
    )

    active = sql.query_facts(predicate="editor_theme", statuses=("active",))
    superseded = sql.query_facts(predicate="editor_theme", statuses=("superseded",))
    conflicted = sql.query_facts(predicate="editor_theme", statuses=("conflicted",))

    assert [f.value for f in active] == ["dark mode"]
    assert [f.value for f in superseded] == ["light mode"]
    assert conflicted == []

    pred = arch.answer(
        "Which editor theme do I prefer now?",
        query_timestamp=datetime(2026, 12, 10, tzinfo=UTC),
    )
    assert pred.detected_conflict is False
    assert pred.metadata["validity_state"] == "yes"
