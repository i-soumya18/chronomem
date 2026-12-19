"""Unit tests for evaluation dataset loading, scoring, and dry-run benchmark."""

from __future__ import annotations

from pathlib import Path

from chronomem.config import Settings
from chronomem.evaluation import (
    detect_stale_memory_usage,
    load_eval_dataset,
    run_benchmark,
    score_answer_accuracy,
    summarize_results,
)


def test_sample_dataset_loads_and_scores() -> None:
    cases = load_eval_dataset(Path("data/sample_eval.jsonl"))
    assert len(cases) == 3

    reloc = cases[0]
    assert score_answer_accuracy(reloc, "You live in Bhubaneswar.") is True
    assert score_answer_accuracy(reloc, "You live in Noida.") is False
    assert detect_stale_memory_usage(reloc, "You live in Noida.") is True
    assert detect_stale_memory_usage(reloc, "You live in Bhubaneswar.") is False

    # Historical query must not penalize mentioning the past city.
    hist = cases[2]
    assert hist.is_historical_query is True
    assert detect_stale_memory_usage(hist, "You lived in Noida in April.") is False


def test_run_benchmark_full_history_with_mock_provider(tmp_path: Path) -> None:
    cases = load_eval_dataset(Path("data/sample_eval.jsonl"))
    settings = Settings(
        _env_file=None,
        CHRONOMEM_LLM_PROVIDER="mock",
        CHRONOMEM_RESULTS_DIR=tmp_path,
        CHRONOMEM_INPUT_COST_PER_1M=1.0,
        CHRONOMEM_OUTPUT_COST_PER_1M=2.0,
    )
    records, out_path = run_benchmark(
        cases,
        ["A_full_history"],
        settings,
        save_outputs=True,
    )
    assert len(records) == 3
    assert out_path is not None and out_path.exists()
    summary = summarize_results(records)
    assert list(summary["architecture"]) == ["A_full_history"]
    assert int(summary["n_cases"].iloc[0]) == 3
    assert float(summary["cost_per_query_usd"].iloc[0]) > 0.0
