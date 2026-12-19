"""Run leave-one-component-out ablation studies and multi-trial variability checks on D.

Usage:
    .venv/bin/python scripts/run_ablations.py --dataset data/eval_slice_14.jsonl \
        --provider local --trials 2
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from chronomem.architectures.temporal_memory import TemporalMemoryArchitecture
from chronomem.classifier import (
    MiniLMLogRegTemporalGate,
    RuleBasedTemporalGate,
    TfidfLogRegTemporalGate,
)
from chronomem.config import LLMProviderName, load_settings
from chronomem.evaluation import LLMJudge, load_eval_dataset, score_case
from chronomem.llm import create_llm_provider


def _build_variants(minilm_path: Path, tfidf_path: Path) -> list[tuple[str, dict[str, Any]]]:
    if minilm_path.exists():
        gate = MiniLMLogRegTemporalGate.load(minilm_path)
    elif tfidf_path.exists():
        gate = TfidfLogRegTemporalGate.load(tfidf_path)
    else:
        gate = RuleBasedTemporalGate()
    return [
        ("D_full", {}),
        ("D_with_minilm_gate", {"temporal_gate": gate}),
        ("D_no_conflict_detection", {"enable_conflict_detection": False}),
        ("D_no_temporary_tag", {"enable_temporary_tag": False}),
        ("D_no_validity_check", {"enable_validity_check": False}),
        ("D_no_raw_fallback", {"enable_raw_fallback": False}),
    ]


def _ci95(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return 1.96 * math.sqrt(var / len(values))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ChronoMem component ablation + multi-trial runner"
    )
    parser.add_argument("--dataset", type=Path, default=Path("data/eval_slice_14.jsonl"))
    parser.add_argument("--provider", choices=["gemini", "openai", "local", "mock"], default="mock")
    parser.add_argument("--use-judge", action="store_true")
    parser.add_argument(
        "--judge-provider",
        choices=["gemini", "openai", "local", "mock"],
        default=None,
    )
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("results/ablation_report.json"))
    args = parser.parse_args()

    provider: LLMProviderName = args.provider
    settings = load_settings(
        llm_provider=provider,
        sqlite_path=Path(f"data/ablation_{provider}.db"),
        chroma_path=Path(f"data/chroma_ablation_{provider}"),
    )
    llm = create_llm_provider(settings, provider_override=provider)
    judge = (
        LLMJudge(create_llm_provider(settings, provider_override=args.judge_provider or provider))
        if args.use_judge
        else None
    )
    cases = load_eval_dataset(args.dataset)
    variants = _build_variants(
        Path("models/gate_minilm_logreg.joblib"),
        Path("models/gate_tfidf_logreg.joblib"),
    )

    all_rows: list[dict[str, Any]] = []
    for variant_name, kwargs in variants:
        print(
            f"[{variant_name}] running {args.trials} trial(s) x {len(cases)} cases...",
            flush=True,
        )
        trial_accs: list[float] = []
        trial_stales: list[float] = []
        trial_toks: list[float] = []
        trial_ingest_ms: list[float] = []
        trial_query_ms: list[float] = []
        trial_skipped: list[float] = []

        for _ in range(args.trials):
            arch = TemporalMemoryArchitecture(llm, settings, **kwargs)
            recs = []
            for case in cases:
                arch.reset()
                arch.ingest(case.history)
                pred = arch.answer(case.question, query_timestamp=case.query_timestamp)
                recs.append(
                    score_case(
                        case,
                        pred,
                        architecture="D_temporal_memory",
                        provider=llm.provider_name,
                        model=llm.model_name,
                        judge=judge,
                    )
                )
            trial_accs.append(sum(r.is_correct for r in recs) / len(recs))
            trial_stales.append(sum(r.used_stale_memory for r in recs) / len(recs))
            trial_toks.append(sum(r.total_tokens for r in recs) / len(recs))
            trial_ingest_ms.append(sum(r.ingestion_latency_ms for r in recs) / len(recs))
            trial_query_ms.append(sum(r.query_latency_ms for r in recs) / len(recs))
            trial_skipped.append(sum(r.skipped_extraction_turns for r in recs) / len(recs))

        all_rows.append(
            {
                "variant": variant_name,
                "trials": args.trials,
                "acc_mean": round(sum(trial_accs) / len(trial_accs), 4),
                "acc_ci95": round(_ci95(trial_accs), 4),
                "stale_mean": round(sum(trial_stales) / len(trial_stales), 4),
                "avg_tokens": round(sum(trial_toks) / len(trial_toks), 1),
                "avg_ingest_ms": round(sum(trial_ingest_ms) / len(trial_ingest_ms), 1),
                "avg_query_ms": round(sum(trial_query_ms) / len(trial_query_ms), 1),
                "avg_skipped_turns": round(sum(trial_skipped) / len(trial_skipped), 2),
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"results": all_rows}, indent=2), encoding="utf-8")
    print("\n=== ABLATION SUMMARY ===")
    print(pd.DataFrame(all_rows).to_string(index=False))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
