"""Generate-once, judge-3x matrix runner for ChronoMem (3 providers x 3 judges).

Separating generation from judging:
  1. Cuts generation cost & latency by 3x (each provider runs each case once).
  2. Guarantees apples-to-apples inter-judge agreement & self-preference analysis
     because every judge grades the exact same prediction strings.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from chronomem.config import LLMProviderName, load_settings
from chronomem.evaluation import LLMJudge, load_eval_dataset, run_benchmark, score_case
from chronomem.llm import create_llm_provider
from chronomem.schemas import ArchitectureID, EvalCase, EvalResultRecord, MemoryPrediction

ALL_PROVIDERS: tuple[LLMProviderName, ...] = ("gemini", "openai", "local")
ALL_ARCHS: tuple[ArchitectureID, ...] = (
    "A_full_history",
    "B_vector_rag",
    "C_recency_rag",
    "D_temporal_memory",
)


def _gen_one_provider(
    provider: LLMProviderName,
    cases: list[EvalCase],
    out_dir: Path,
) -> Path:
    settings = load_settings(
        llm_provider=provider,
        sqlite_path=Path(f"data/chronomem_{provider}.db"),
        chroma_path=Path(f"data/chroma_{provider}"),
    )
    out_path = out_dir / f"matrix_v2_gen_{provider}.json"
    records, _ = run_benchmark(
        cases,
        ALL_ARCHS,
        settings,
        provider_override=provider,
        use_judge=False,
        save_outputs=False,
    )
    payload = {
        "provider": provider,
        "model": settings.resolved_model(provider),
        "n_cases": len(cases),
        "architectures": list(ALL_ARCHS),
        "records": [r.model_dump(mode="json") for r in records],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[GEN DONE] provider={provider} -> {out_path}", flush=True)
    return out_path


def run_generation_stage(dataset: Path, out_dir: Path, providers: list[LLMProviderName]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = load_eval_dataset(dataset)
    print(
        f"Stage 1 (generate-once): {len(providers)} providers x {len(ALL_ARCHS)} archs "
        f"x {len(cases)} cases",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=len(providers)) as pool:
        futs = {pool.submit(_gen_one_provider, p, cases, out_dir): p for p in providers}
        for fut in as_completed(futs):
            prov = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                print(f"[GEN FAIL] provider={prov}: {type(exc).__name__}: {exc}", flush=True)
                raise


def _judge_one_combo(
    judge_provider: LLMProviderName,
    gen_providers: list[LLMProviderName],
    case_map: dict[str, EvalCase],
    out_dir: Path,
) -> Path:
    settings = load_settings(llm_provider=judge_provider)
    judge_llm = create_llm_provider(settings, provider_override=judge_provider)
    judge = LLMJudge(judge_llm)

    all_judged: list[EvalResultRecord] = []
    for gen_p in gen_providers:
        gen_path = out_dir / f"matrix_v2_gen_{gen_p}.json"
        if not gen_path.exists():
            continue
        payload = json.loads(gen_path.read_text(encoding="utf-8"))
        for idx, rec_dict in enumerate(payload["records"], start=1):
            case = case_map[rec_dict["case_id"]]
            pred = MemoryPrediction(
                answer=rec_dict["predicted_answer"],
                detected_conflict=rec_dict["detected_conflict"],
                needs_recheck=rec_dict["needs_recheck"],
                input_tokens=rec_dict["input_tokens"],
                output_tokens=rec_dict["output_tokens"],
                total_tokens=rec_dict["total_tokens"],
                latency_ms=rec_dict["latency_ms"],
                cost_usd=rec_dict["cost_usd"],
            )
            scored = score_case(
                case,
                pred,
                architecture=rec_dict["architecture"],
                provider=rec_dict["provider"],
                model=rec_dict["model"],
                judge=judge,
            )
            all_judged.append(scored)
            if idx % 14 == 0:
                print(
                    f"  [JUDGE={judge_provider}] gen={gen_p} {idx}/{len(payload['records'])}",
                    flush=True,
                )

    out_path = out_dir / f"matrix_v2_judged_by_{judge_provider}.json"
    out_payload: dict[str, Any] = {
        "judge_provider": judge_provider,
        "judge_model": judge_llm.model_name,
        "records": [r.model_dump(mode="json") for r in all_judged],
    }
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[JUDGE DONE] judge={judge_provider} -> {out_path}", flush=True)
    return out_path


def run_judge_stage(
    dataset: Path,
    out_dir: Path,
    gen_providers: list[LLMProviderName],
    judge_providers: list[LLMProviderName],
) -> None:
    case_map = {c.case_id: c for c in load_eval_dataset(dataset)}
    print(
        f"Stage 2 (judge-3x): {len(judge_providers)} judges x {len(gen_providers)} gen files",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=len(judge_providers)) as pool:
        futs = {
            pool.submit(_judge_one_combo, jp, gen_providers, case_map, out_dir): jp
            for jp in judge_providers
        }
        for fut in as_completed(futs):
            jp = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                print(f"[JUDGE FAIL] judge={jp}: {type(exc).__name__}: {exc}", flush=True)
                raise


def print_matrix_summary(out_dir: Path, judge_providers: list[LLMProviderName]) -> None:
    rows: list[dict[str, Any]] = []
    for jp in judge_providers:
        path = out_dir / f"matrix_v2_judged_by_{jp}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for r in payload["records"]:
            rows.append(
                {
                    "judge": jp,
                    "provider": r["provider"],
                    "architecture": r["architecture"],
                    "is_correct": r["is_correct"],
                    "used_stale_memory": r["used_stale_memory"],
                    "conflict_correct": r["conflict_correct"],
                    "judge_parse_failed": r["judge_parse_failed"],
                    "total_tokens": r["total_tokens"],
                    "latency_ms": r["latency_ms"],
                }
            )
    if not rows:
        print("No judged matrix records found.")
        return

    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["provider", "architecture", "judge"], as_index=False)
        .agg(
            n=("is_correct", "count"),
            acc=("is_correct", "mean"),
            stale=("used_stale_memory", "mean"),
            conflict_acc=("conflict_correct", "mean"),
            j_fail=("judge_parse_failed", "mean"),
            avg_tok=("total_tokens", "mean"),
            avg_lat_ms=("latency_ms", "mean"),
        )
        .sort_values(["provider", "architecture", "judge"])
    )
    print("\n=== FULL 3x3 PROVIDER x JUDGE MATRIX (14-case slice, v2 fixes) ===")
    print(summary.to_string(index=False))
    summary.to_csv(out_dir / "matrix_v2_summary.csv", index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="ChronoMem 3-provider x 3-judge matrix runner")
    parser.add_argument("--dataset", type=Path, default=Path("data/eval_slice_14.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/matrix_v2"))
    parser.add_argument("--stage", choices=["gen", "judge", "summary", "all"], default="all")
    parser.add_argument("--providers", nargs="+", default=list(ALL_PROVIDERS))
    parser.add_argument("--judges", nargs="+", default=list(ALL_PROVIDERS))
    args = parser.parse_args()

    if args.stage in ("gen", "all"):
        run_generation_stage(args.dataset, args.out_dir, args.providers)
    if args.stage in ("judge", "all"):
        run_judge_stage(args.dataset, args.out_dir, args.providers, args.judges)
    if args.stage in ("summary", "all"):
        print_matrix_summary(args.out_dir, args.judges)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
