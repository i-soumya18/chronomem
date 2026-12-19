"""Unit tests for temporal gatekeepers, ablation flags, latency splits, and eval_500."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from chronomem.architectures.temporal_memory import TemporalMemoryArchitecture
from chronomem.classifier import RuleBasedTemporalGate
from chronomem.config import Settings
from chronomem.evaluation import load_eval_dataset, score_case
from chronomem.llm.base import LLMResponse
from chronomem.schemas import ConversationTurn
from chronomem.storage import RetrievedDocument, SQLiteTemporalStore


class CountingLLM:
    provider_name = "counting"
    model_name = "counting-v1"

    def __init__(self, reply: str = "OK") -> None:
        self.calls = 0
        self._reply = reply

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls += 1
        if system_instruction and "JSON array" in system_instruction:
            if "Python" in prompt:
                text = json.dumps([{"predicate": "language", "value": "Python"}])
            elif "Rust" in prompt:
                text = json.dumps([{"predicate": "language", "value": "Rust"}])
            elif "Bengaluru" in prompt:
                text = json.dumps(
                    [{"predicate": "lives_in", "value": "Bengaluru", "is_temporary": True}]
                )
            else:
                text = "[]"
            return LLMResponse(
                text=text, model=self.model_name, provider=self.provider_name,
                input_tokens=15, output_tokens=10, total_tokens=25, latency_ms=100.0,
            )
        return LLMResponse(
            text=self._reply, model=self.model_name, provider=self.provider_name,
            input_tokens=30, output_tokens=5, total_tokens=35, latency_ms=50.0,
        )


class DummyVectorStore:
    def __init__(self) -> None:
        self.docs: dict[str, tuple[str, dict]] = {}

    def add_documents(self, ids: list[str], texts: list[str], metadatas=None) -> None:
        metas = metadatas or [{} for _ in ids]
        for i, t, m in zip(ids, texts, metas, strict=False):
            self.docs[i] = (t, m)

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievedDocument]:
        return [
            RetrievedDocument(doc_id=k, text=v[0], distance=0.2, metadata=v[1])
            for k, v in list(self.docs.items())[:top_k]
        ]

    def reset_collection(self) -> None:
        self.docs.clear()


def test_rule_based_gate_skips_distractors_and_splits_latency() -> None:
    gate = RuleBasedTemporalGate()
    assert gate.needs_temporal("I permanently moved to Noida.") is True
    assert gate.needs_temporal("I watched a documentary about deep-sea ecosystems.") is False

    llm = CountingLLM()
    settings = Settings(_env_file=None, CHRONOMEM_LLM_PROVIDER="mock")
    arch = TemporalMemoryArchitecture(
        llm,
        settings,
        temporal_store=SQLiteTemporalStore(":memory:"),
        vector_store=DummyVectorStore(),
        temporal_gate=gate,
    )
    arch.reset()
    arch.ingest(
        [
            ConversationTurn(
                turn_id="t1", timestamp=datetime(2026, 1, 1, tzinfo=UTC),
                content="I watched a documentary about deep-sea ecosystems.",
            ),
            ConversationTurn(
                turn_id="t2", timestamp=datetime(2026, 1, 2, tzinfo=UTC),
                content="I prefer Python for scripting.",
            ),
        ]
    )
    # Only 1 extraction call should have fired (t1 was gated out).
    assert llm.calls == 1
    pred = arch.answer(
        "Which language do I prefer?",
        query_timestamp=datetime(2026, 1, 3, tzinfo=UTC),
    )
    assert pred.metadata["skipped_extraction_turns"] == 1
    assert pred.metadata["ingestion_latency_ms"] == 100.0
    assert pred.metadata["query_latency_ms"] == 50.0

    case = load_eval_dataset(Path("data/eval_100.jsonl"))[0]
    rec = score_case(case, pred, architecture="D_temporal_memory", provider="counting", model="v1")
    assert rec.ingestion_latency_ms == 100.0
    assert rec.query_latency_ms == 50.0
    assert rec.skipped_extraction_turns == 1


def test_ablation_disable_conflict_detection_supersedes_silently() -> None:
    llm = CountingLLM()
    settings = Settings(_env_file=None, CHRONOMEM_LLM_PROVIDER="mock")
    sql = SQLiteTemporalStore(":memory:")
    arch = TemporalMemoryArchitecture(
        llm,
        settings,
        temporal_store=sql,
        vector_store=DummyVectorStore(),
        enable_conflict_detection=False,
    )
    arch.reset()
    arch.ingest(
        [
            ConversationTurn(
                turn_id="t1", timestamp=datetime(2026, 5, 1, tzinfo=UTC),
                content="Use Python.",
            ),
            ConversationTurn(
                turn_id="t2", timestamp=datetime(2026, 5, 2, tzinfo=UTC),
                content="Use Rust.",
            ),
        ]
    )
    assert sql.query_facts(predicate="language", statuses=("conflicted",)) == []
    active = sql.query_facts(predicate="language", statuses=("active",))
    assert [f.value for f in active] == ["Rust"]


def test_eval_500_is_separate_and_preserves_eval_100() -> None:
    c100 = load_eval_dataset(Path("data/eval_100.jsonl"))
    c500 = load_eval_dataset(Path("data/eval_500.jsonl"))
    assert len(c100) == 100
    assert len(c500) == 500
    assert not ({c.case_id for c in c100} & {c.case_id for c in c500})
    assert all(len(c.history) >= 10 for c in c500)  # core turns + 8 distractors
