"""Calibrated LLM-as-a-judge scorer separating stale endorsement from contrastive mention."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from chronomem.llm.base import LLMProvider
from chronomem.schemas import EvalCase

_JUDGE_SYSTEM_PROMPT = (
    "You are a strict, impartial evaluation judge for a temporal AI memory benchmark. "
    "Evaluate the model's predicted answer against the expected answer and rubric. "
    "Respond ONLY with a single valid JSON object (no prose, no markdown fences) with keys:\n"
    '- "answer_correct" (boolean): true if the prediction conveys the expected answer accurately. '
    "For unresolvable conflicts, true ONLY if the prediction surfaces both conflicting values "
    "or explicitly notes the conflict/uncertainty instead of silently picking one.\n"
    '- "endorsed_stale_memory" (boolean): true ONLY if the prediction asserts any listed stale '
    "value as the CURRENTLY valid answer. CRITICAL: return FALSE if the prediction merely "
    'mentions a stale value in contrast (e.g. "you previously lived in X, now you live in Y") '
    "or if is_historical_query is true.\n"
    '- "detected_conflict" (boolean): true if the prediction explicitly flags a contradiction, '
    "conflict, or need for clarification.\n"
    '- "reasoning" (string): one short sentence justifying the verdict.'
)


@dataclass(slots=True)
class JudgeVerdict:
    """Structured output from LLMJudge (or fallback flag if JSON parsing failed)."""

    answer_correct: bool
    endorsed_stale_memory: bool
    detected_conflict: bool
    reasoning: str
    parse_failed: bool = False
    judge_tokens: int = 0
    judge_latency_ms: float = 0.0


def _parse_json_object(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


class LLMJudge:
    """Evaluates predicted answers using any configured ChronoMem LLMProvider."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    def grade(self, case: EvalCase, predicted_answer: str) -> JudgeVerdict:
        prompt = (
            f"Question: {case.question}\n"
            f"Query timestamp: {case.query_timestamp.isoformat()}\n"
            f"Category: {case.category}\n"
            f"Is historical query: {case.is_historical_query}\n"
            f"Has unresolvable conflict: {case.has_conflict}\n"
            f"Expected answer: {case.expected_answer}\n"
            f"Known stale values: {case.stale_values}\n"
            f"Predicted answer: {predicted_answer}\n"
        )
        resp = self.llm.generate(
            prompt,
            system_instruction=_JUDGE_SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=4096,
        )
        parsed = _parse_json_object(resp.text)
        if parsed is None:
            return JudgeVerdict(
                answer_correct=False,
                endorsed_stale_memory=False,
                detected_conflict=False,
                reasoning="Judge response was not valid JSON.",
                parse_failed=True,
                judge_tokens=resp.total_tokens,
                judge_latency_ms=resp.latency_ms,
            )

        stale_endorsed = bool(parsed.get("endorsed_stale_memory", False))
        if case.is_historical_query:
            stale_endorsed = False

        return JudgeVerdict(
            answer_correct=bool(parsed.get("answer_correct", False)),
            endorsed_stale_memory=stale_endorsed,
            detected_conflict=bool(parsed.get("detected_conflict", False)),
            reasoning=str(parsed.get("reasoning", "")).strip(),
            parse_failed=False,
            judge_tokens=resp.total_tokens,
            judge_latency_ms=resp.latency_ms,
        )
