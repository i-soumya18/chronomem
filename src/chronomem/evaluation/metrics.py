"""Scoring metrics for ChronoMem benchmark evaluation."""

from __future__ import annotations

import pandas as pd

from chronomem.evaluation.judge import LLMJudge
from chronomem.schemas import EvalCase, EvalResultRecord, MemoryPrediction


def score_answer_accuracy(case: EvalCase, answer: str) -> bool:
    """Deterministic keyword/substring check (baseline scorer; pair with LLM judge later)."""
    lowered = answer.lower()
    if case.expected_keywords:
        return all(kw.lower() in lowered for kw in case.expected_keywords)
    return case.expected_answer.lower() in lowered


def detect_stale_memory_usage(case: EvalCase, answer: str) -> bool:
    """Return True if a known outdated/stale value appears in the predicted answer."""
    if not case.stale_values or case.is_historical_query:
        return False
    lowered = answer.lower()
    return any(stale.lower() in lowered for stale in case.stale_values)


def score_case(
    case: EvalCase,
    prediction: MemoryPrediction,
    *,
    architecture: str,
    provider: str,
    model: str,
    judge: LLMJudge | None = None,
) -> EvalResultRecord:
    judge_used = False
    judge_parse_failed = False
    judge_reasoning = ""
    judge_tokens = 0

    if judge is not None:
        verdict = judge.grade(case, prediction.answer)
        judge_tokens = verdict.judge_tokens
        if not verdict.parse_failed:
            is_correct = verdict.answer_correct
            used_stale = verdict.endorsed_stale_memory
            detected_conflict = prediction.detected_conflict or verdict.detected_conflict
            judge_used = True
            judge_reasoning = verdict.reasoning
        else:
            is_correct = score_answer_accuracy(case, prediction.answer)
            used_stale = detect_stale_memory_usage(case, prediction.answer)
            detected_conflict = prediction.detected_conflict
            judge_parse_failed = True
            judge_reasoning = verdict.reasoning
    else:
        is_correct = score_answer_accuracy(case, prediction.answer)
        used_stale = detect_stale_memory_usage(case, prediction.answer)
        detected_conflict = prediction.detected_conflict

    meta = prediction.metadata or {}
    ingestion_tokens = int(meta.get("ingestion_tokens", 0) or 0)
    query_tokens = int(meta.get("query_tokens", prediction.total_tokens) or 0)
    ingestion_latency_ms = float(meta.get("ingestion_latency_ms", 0.0) or 0.0)
    query_latency_ms = float(meta.get("query_latency_ms", prediction.latency_ms) or 0.0)
    skipped_extraction_turns = int(meta.get("skipped_extraction_turns", 0) or 0)

    conflict_correct = detected_conflict == case.has_conflict
    return EvalResultRecord(
        case_id=case.case_id,
        category=case.category,
        architecture=architecture,  # type: ignore[arg-type]
        provider=provider,
        model=model,
        question=case.question,
        expected_answer=case.expected_answer,
        predicted_answer=prediction.answer,
        is_correct=is_correct,
        used_stale_memory=used_stale,
        expected_conflict=case.has_conflict,
        detected_conflict=detected_conflict,
        conflict_correct=conflict_correct,
        needs_recheck=prediction.needs_recheck,
        input_tokens=prediction.input_tokens,
        output_tokens=prediction.output_tokens,
        total_tokens=prediction.total_tokens,
        latency_ms=prediction.latency_ms,
        ingestion_tokens=ingestion_tokens,
        query_tokens=query_tokens,
        ingestion_latency_ms=ingestion_latency_ms,
        query_latency_ms=query_latency_ms,
        skipped_extraction_turns=skipped_extraction_turns,
        cost_usd=prediction.cost_usd,
        judge_used=judge_used,
        judge_parse_failed=judge_parse_failed,
        judge_reasoning=judge_reasoning,
        judge_tokens=judge_tokens,
    )


def summarize_results(records: list[EvalResultRecord]) -> pd.DataFrame:
    """Aggregate per-architecture summary metrics across benchmark records."""
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame([r.model_dump() for r in records])
    summary = (
        df.groupby(["architecture", "provider", "model"], as_index=False)
        .agg(
            n_cases=("case_id", "count"),
            answer_accuracy=("is_correct", "mean"),
            stale_memory_rate=("used_stale_memory", "mean"),
            conflict_detection_accuracy=("conflict_correct", "mean"),
            avg_tokens=("total_tokens", "mean"),
            avg_ingestion_tokens=("ingestion_tokens", "mean"),
            avg_query_tokens=("query_tokens", "mean"),
            total_tokens=("total_tokens", "sum"),
            avg_latency_ms=("latency_ms", "mean"),
            avg_ingestion_latency_ms=("ingestion_latency_ms", "mean"),
            avg_query_latency_ms=("query_latency_ms", "mean"),
            cost_per_query_usd=("cost_usd", "mean"),
            total_cost_usd=("cost_usd", "sum"),
        )
        .sort_values("architecture")
    )
    return summary
