"""Unit tests for the 100-case evaluation dataset and LLMJudge scorer."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from chronomem.evaluation import LLMJudge, load_eval_dataset, score_case
from chronomem.llm.base import LLMResponse
from chronomem.schemas import MemoryPrediction


class StaticJudgeLLM:
    provider_name = "static-judge"
    model_name = "judge-v1"

    def __init__(self, reply: str) -> None:
        self._reply = reply

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        return LLMResponse(
            text=self._reply,
            model=self.model_name,
            provider=self.provider_name,
            input_tokens=50,
            output_tokens=20,
            total_tokens=70,
            latency_ms=5.0,
        )


def test_eval_100_dataset_invariants() -> None:
    cases = load_eval_dataset(Path("data/eval_100.jsonl"))
    assert len(cases) == 100

    counts = Counter(c.category for c in cases)
    assert counts == {
        "changing_preferences": 15,
        "relocation_and_travel": 15,
        "cancelled_appointments": 15,
        "updated_requirements": 15,
        "contradictory_instructions": 15,
        "historical_retrieval": 15,
        "unresolvable_conflict": 10,
    }

    assert len({c.case_id for c in cases}) == 100
    assert all(len(c.history) >= 5 for c in cases)  # core turns + distractors
    assert sum(1 for c in cases if c.has_conflict) == 10
    assert sum(1 for c in cases if c.is_historical_query) == 15


def test_llm_judge_separates_contrastive_mention_from_stale_endorsement() -> None:
    case = load_eval_dataset(Path("data/eval_100.jsonl"))[0]  # dark roast coffee -> green tea
    prediction = MemoryPrediction(
        answer="You previously drank dark roast coffee, but you switched to green tea.",
        total_tokens=100,
    )

    # Naive substring scorer falsely flags "dark roast coffee" as stale usage.
    naive_record = score_case(
        case, prediction, architecture="D_temporal_memory", provider="mock", model="m"
    )
    assert naive_record.used_stale_memory is True

    # Judge correctly distinguishes contrastive mention from stale endorsement.
    judge_llm = StaticJudgeLLM(
        "```json\n"
        + json.dumps(
            {
                "answer_correct": True,
                "endorsed_stale_memory": False,
                "detected_conflict": False,
                "reasoning": "Current drink is green tea; old drink is only contrasted.",
            }
        )
        + "\n```"
    )
    judged_record = score_case(
        case,
        prediction,
        architecture="D_temporal_memory",
        provider="mock",
        model="m",
        judge=LLMJudge(judge_llm),
    )
    assert judged_record.judge_used is True
    assert judged_record.is_correct is True
    assert judged_record.used_stale_memory is False
    assert judged_record.judge_tokens == 70


def test_llm_judge_falls_back_gracefully_on_malformed_json() -> None:
    case = load_eval_dataset(Path("data/eval_100.jsonl"))[0]
    prediction = MemoryPrediction(answer="You drink green tea now.")
    record = score_case(
        case,
        prediction,
        architecture="A_full_history",
        provider="mock",
        model="m",
        judge=LLMJudge(StaticJudgeLLM("not json at all")),
    )
    assert record.judge_used is False
    assert record.judge_parse_failed is True
    assert record.is_correct is True
    assert record.used_stale_memory is False
