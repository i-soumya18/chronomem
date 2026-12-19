"""Dataset loader and reproducible benchmark runner across architectures."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from chronomem.architectures import build_architecture
from chronomem.config import LLMProviderName, Settings
from chronomem.evaluation.metrics import score_case, summarize_results
from chronomem.llm import create_llm_provider
from chronomem.schemas import ArchitectureID, EvalCase, EvalResultRecord


def load_eval_dataset(path: str | Path) -> list[EvalCase]:
    """Load evaluation cases from a JSONL file (one EvalCase JSON object per line)."""
    cases: list[EvalCase] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                cases.append(EvalCase.model_validate(json.loads(line)))
            except Exception as exc:
                raise ValueError(f"Invalid EvalCase at {path}:{line_no}: {exc}") from exc
    return cases


def run_benchmark(
    cases: Sequence[EvalCase],
    architectures: Sequence[ArchitectureID],
    settings: Settings,
    *,
    provider_override: LLMProviderName | None = None,
    save_outputs: bool = True,
) -> tuple[list[EvalResultRecord], Path | None]:
    """Execute identical test cases across selected architectures with one shared LLM."""
    llm = create_llm_provider(settings, provider_override=provider_override)
    records: list[EvalResultRecord] = []

    for arch_id in architectures:
        arch = build_architecture(arch_id, llm, settings)
        for case in cases:
            arch.reset()
            arch.ingest(case.history)
            prediction = arch.answer(case.question, query_timestamp=case.query_timestamp)
            records.append(
                score_case(
                    case,
                    prediction,
                    architecture=arch_id,
                    provider=llm.provider_name,
                    model=llm.model_name,
                )
            )

    out_path: Path | None = None
    if save_outputs and records:
        settings.results_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out_path = settings.results_dir / f"benchmark_{llm.provider_name}_{stamp}.json"
        summary = summarize_results(records).to_dict(orient="records")
        payload = {
            "provider": llm.provider_name,
            "model": llm.model_name,
            "n_cases": len(cases),
            "architectures": list(architectures),
            "summary": summary,
            "records": [r.model_dump(mode="json") for r in records],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return records, out_path
