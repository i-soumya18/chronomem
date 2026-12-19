"""Command-line entrypoint for running ChronoMem benchmarks."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from chronomem.config import LLMProviderName, load_settings
from chronomem.evaluation import load_eval_dataset, run_benchmark, summarize_results
from chronomem.schemas import ArchitectureID

ALL_ARCHS: tuple[ArchitectureID, ...] = (
    "A_full_history",
    "B_vector_rag",
    "C_recency_rag",
    "D_temporal_memory",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="chronomem-bench",
        description="Run ChronoMem evaluation benchmarks across memory architectures.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/sample_eval.jsonl"),
        help="Path to JSONL evaluation dataset.",
    )
    parser.add_argument(
        "--arch",
        nargs="+",
        default=["A_full_history"],
        choices=[*ALL_ARCHS, "all"],
        help="Architecture IDs to evaluate, or 'all'.",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai", "local", "mock"],
        default=None,
        help="Override CHRONOMEM_LLM_PROVIDER from .env.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override CHRONOMEM_LLM_MODEL from .env.",
    )
    parser.add_argument(
        "--use-judge",
        action="store_true",
        help="Score answers with LLMJudge to separate stale endorsement from contrastive mention.",
    )
    parser.add_argument(
        "--judge-provider",
        choices=["gemini", "openai", "local", "mock"],
        default=None,
        help="Optional separate LLM provider for --use-judge.",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Optional model override for --use-judge.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write JSON results to results/.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    overrides: dict[str, object] = {}
    if args.provider:
        overrides["llm_provider"] = args.provider
    if args.model:
        overrides["llm_model"] = args.model
    settings = load_settings(**overrides)

    archs: list[ArchitectureID] = list(ALL_ARCHS) if "all" in args.arch else args.arch
    cases = load_eval_dataset(args.dataset)
    provider_override: LLMProviderName | None = args.provider
    records, out_path = run_benchmark(
        cases,
        archs,
        settings,
        provider_override=provider_override,
        use_judge=args.use_judge,
        judge_provider_override=args.judge_provider,
        judge_model_override=args.judge_model,
        save_outputs=not args.no_save,
    )
    summary = summarize_results(records)
    print(summary.to_string(index=False))
    if out_path is not None:
        print(f"\nSaved benchmark report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
