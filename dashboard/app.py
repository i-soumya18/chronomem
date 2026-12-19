"""Interactive Streamlit dashboard for ChronoMem benchmark results.

Run (after installing dashboard extras):
    uv pip install -e ".[dashboard]"
    .venv/bin/streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

ARCH_LABELS = {
    "A_full_history": "A: Full History",
    "B_vector_rag": "B: Vector RAG",
    "C_recency_rag": "C: Recency RAG",
    "D_temporal_memory": "D: Temporal Memory",
}

st.set_page_config(
    page_title="ChronoMem — Time-Aware Memory Benchmark",
    page_icon="🕰️",
    layout="wide",
)

st.title("ChronoMem — Time-Aware Memory for AI Agents")
st.caption(
    "Controlled benchmark comparing Full History (A), Vector RAG (B), Recency-Weighted RAG (C), "
    "and Temporal Memory with Conflict Detection (D)."
)


@st.cache_data
def load_json(path_str: str) -> dict[str, Any]:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def discover_result_files() -> list[Path]:
    patterns = [
        "results/full_100/matrix_v2_judged_by_*.json",
        "results/matrix_v2/matrix_v2_judged_by_*.json",
        "results/benchmark_*.json",
    ]
    found: list[Path] = []
    for pattern in patterns:
        found.extend(sorted(Path(".").glob(pattern)))
    return found


def build_summary_df(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("architecture", as_index=False)
        .agg(
            n_cases=("case_id", "count"),
            answer_accuracy=("is_correct", "mean"),
            stale_memory_rate=("used_stale_memory", "mean"),
            conflict_detection_accuracy=("conflict_correct", "mean"),
            judge_fail_rate=("judge_parse_failed", "mean"),
            avg_tokens=("total_tokens", "mean"),
            avg_latency_ms=("latency_ms", "mean"),
        )
        .sort_values("architecture")
    )
    summary["label"] = summary["architecture"].map(lambda a: ARCH_LABELS.get(a, a))
    return summary


def compute_pairwise_agreement(matrix_dir: Path) -> pd.DataFrame:
    judges = ["gemini", "openai", "local"]
    by_j: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    for j in judges:
        p = matrix_dir / f"matrix_v2_judged_by_{j}.json"
        if p.exists():
            recs = load_json(str(p)).get("records", [])
            by_j[j] = {(r["provider"], r["architecture"], r["case_id"]): r for r in recs}

    available = [j for j in judges if j in by_j]
    rows: list[dict[str, Any]] = []
    for i, a in enumerate(available):
        for b in available[i + 1 :]:
            keys = sorted(set(by_j[a]) & set(by_j[b]))
            if not keys:
                continue
            rows.append(
                {
                    "Judge Pair": f"{a} vs {b}",
                    "n_predictions": len(keys),
                    "Accuracy Agreement": round(
                        sum(by_j[a][k]["is_correct"] == by_j[b][k]["is_correct"] for k in keys)
                        / len(keys)
                        * 100,
                        1,
                    ),
                    "Stale-Memory Agreement": round(
                        sum(
                            by_j[a][k]["used_stale_memory"] == by_j[b][k]["used_stale_memory"]
                            for k in keys
                        )
                        / len(keys)
                        * 100,
                        1,
                    ),
                    "Conflict Agreement": round(
                        sum(
                            by_j[a][k]["conflict_correct"] == by_j[b][k]["conflict_correct"]
                            for k in keys
                        )
                        / len(keys)
                        * 100,
                        1,
                    ),
                }
            )
    return pd.DataFrame(rows)


result_files = discover_result_files()
if not result_files:
    st.info(
        "No benchmark reports found under `results/` yet. "
        "Run `chronomem-bench --arch all --provider mock --dataset data/sample_eval.jsonl` "
        "to generate one."
    )
    st.stop()

with st.sidebar:
    st.header("Dataset Selection")
    selected_path = st.selectbox(
        "Benchmark Report",
        result_files,
        format_func=lambda p: str(p),
    )
    payload = load_json(str(selected_path))
    records = payload.get("records", [])
    df = pd.DataFrame(records)
    if df.empty:
        st.warning("Selected report contains no records.")
        st.stop()

    providers = sorted(df["provider"].unique())
    selected_provider = st.selectbox("Generator Provider", providers)
    df = df[df["provider"] == selected_provider].copy()
    df["arch_label"] = df["architecture"].map(lambda a: ARCH_LABELS.get(a, a))

    judge_name = payload.get("judge_provider") or (
        "LLMJudge" if df["judge_used"].any() else "deterministic"
    )
    judge_model = payload.get("judge_model", "")
    st.markdown(f"**Model:** `{df['model'].iloc[0]}`")
    st.markdown(f"**Judge:** `{judge_name}` {f'(`{judge_model}`)' if judge_model else ''}")
    st.markdown(f"**Total Records:** `{len(df)}` ({df['case_id'].nunique()} unique cases)")

summary = build_summary_df(df)

tab_overview, tab_cat, tab_pareto, tab_matrix, tab_failures = st.tabs(
    [
        "Headline Results",
        "Category Heatmap",
        "Token & Latency Pareto",
        "3×3 Judge Agreement",
        "Failure Explorer",
    ]
)

with tab_overview:
    st.subheader("Architecture Comparison")
    d_row = summary[summary["architecture"] == "D_temporal_memory"]
    b_row = summary[summary["architecture"] == "B_vector_rag"]
    if not d_row.empty:
        d_acc = float(d_row["answer_accuracy"].iloc[0]) * 100
        d_stale = float(d_row["stale_memory_rate"].iloc[0]) * 100
        d_conf = float(d_row["conflict_detection_accuracy"].iloc[0]) * 100
        d_tok = float(d_row["avg_tokens"].iloc[0])
        delta_vs_b = (
            f"{d_acc - float(b_row['answer_accuracy'].iloc[0]) * 100:+.1f} pp vs B"
            if not b_row.empty
            else None
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("D Answer Accuracy", f"{d_acc:.1f}%", delta=delta_vs_b)
        c2.metric("D Stale Memory Rate", f"{d_stale:.1f}%")
        c3.metric("D Conflict Detection Acc", f"{d_conf:.1f}%")
        c4.metric("D Avg Tokens (incl. ingest)", f"{d_tok:,.0f}")

    melted = summary.melt(
        id_vars=["label"],
        value_vars=["answer_accuracy", "stale_memory_rate", "conflict_detection_accuracy"],
        var_name="metric",
        value_name="rate",
    )
    metric_names = {
        "answer_accuracy": "Answer Accuracy",
        "stale_memory_rate": "Stale Memory Rate",
        "conflict_detection_accuracy": "Conflict Detection Accuracy",
    }
    melted["metric"] = melted["metric"].map(metric_names)
    melted["pct"] = (melted["rate"] * 100).round(1)

    bar_chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("label:N", title="Architecture", sort=list(ARCH_LABELS.values())),
            y=alt.Y("pct:Q", title="Rate (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("metric:N", title="Metric"),
            xOffset="metric:N",
            tooltip=["label:N", "metric:N", "pct:Q"],
        )
        .properties(height=360)
    )
    st.altair_chart(bar_chart, use_container_width=True)

    display_summary = summary.copy()
    for col in [
        "answer_accuracy",
        "stale_memory_rate",
        "conflict_detection_accuracy",
        "judge_fail_rate",
    ]:
        display_summary[col] = (display_summary[col] * 100).round(1).astype(str) + "%"
    display_summary["avg_tokens"] = display_summary["avg_tokens"].round(1)
    display_summary["avg_latency_ms"] = display_summary["avg_latency_ms"].round(0)
    st.dataframe(
        display_summary[
            [
                "label",
                "n_cases",
                "answer_accuracy",
                "stale_memory_rate",
                "conflict_detection_accuracy",
                "judge_fail_rate",
                "avg_tokens",
                "avg_latency_ms",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

with tab_cat:
    st.subheader("Per-Category Accuracy Heatmap (%)")
    cat_df = (
        df.groupby(["category", "arch_label"], as_index=False)
        .agg(acc=("is_correct", "mean"), n=("case_id", "count"))
    )
    cat_df["pct"] = (cat_df["acc"] * 100).round(1)

    heatmap = (
        alt.Chart(cat_df)
        .mark_rect(cornerRadius=4)
        .encode(
            x=alt.X(
                "arch_label:N",
                title="Architecture",
                sort=list(ARCH_LABELS.values()),
                axis=alt.Axis(labelAngle=0, labelLimit=200),
            ),
            y=alt.Y(
                "category:N",
                title="Category",
                axis=alt.Axis(labelLimit=260),
            ),
            color=alt.Color(
                "pct:Q",
                title="Accuracy (%)",
                scale=alt.Scale(scheme="tealblues", domain=[0, 100]),
            ),
            tooltip=["category:N", "arch_label:N", "pct:Q", "n:Q"],
        )
        .properties(height=380)
    )
    text = (
        alt.Chart(cat_df)
        .mark_text(fontWeight="bold", fontSize=13)
        .encode(
            x=alt.X("arch_label:N", sort=list(ARCH_LABELS.values())),
            y=alt.Y("category:N"),
            text=alt.Text("pct:Q", format=".1f"),
            color=alt.condition(alt.datum.pct > 55, alt.value("white"), alt.value("#111827")),
        )
    )
    st.altair_chart(heatmap + text, use_container_width=True)

    st.subheader("Error Reduction by Category (ChronoMem D vs. Vector RAG B)")
    err_piv = cat_df.pivot(index="category", columns="arch_label", values="pct")
    b_col = ARCH_LABELS["B_vector_rag"]
    d_col = ARCH_LABELS["D_temporal_memory"]
    if b_col in err_piv.columns and d_col in err_piv.columns:
        err_rows = []
        for cat_name, r in err_piv.iterrows():
            b_err = 100.0 - float(r[b_col])
            d_err = 100.0 - float(r[d_col])
            reduction_pp = b_err - d_err
            err_rows.append(
                {
                    "category": cat_name,
                    "B Error (%)": round(b_err, 1),
                    "D Error (%)": round(d_err, 1),
                    "Error Reduction (pp)": round(reduction_pp, 1),
                    "Direction": "D reduces errors" if reduction_pp >= 0 else "D increases errors",
                }
            )
        err_df = pd.DataFrame(err_rows).sort_values("Error Reduction (pp)", ascending=False)
        err_bar = (
            alt.Chart(err_df)
            .mark_bar(cornerRadius=4)
            .encode(
                y=alt.Y("category:N", title="Category", sort="-x", axis=alt.Axis(labelLimit=260)),
                x=alt.X("Error Reduction (pp):Q", title="Error Rate Reduction vs. Vector RAG (pp)"),
                color=alt.Color(
                    "Direction:N",
                    scale=alt.Scale(
                        domain=["D reduces errors", "D increases errors"],
                        range=["#10B981", "#EF4444"],
                    ),
                    legend=alt.Legend(title=""),
                ),
                tooltip=[
                    "category:N",
                    "B Error (%):Q",
                    "D Error (%):Q",
                    "Error Reduction (pp):Q",
                ],
            )
            .properties(height=300)
        )
        zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q")
        st.altair_chart(err_bar + zero_rule, use_container_width=True)
    else:
        st.info("Run both `B_vector_rag` and `D_temporal_memory` to view error reduction.")

with tab_pareto:
    st.subheader("Accuracy vs. Token Cost (Bubble Size = Avg Latency)")
    pareto_df = summary.copy()
    pareto_df["acc_pct"] = (pareto_df["answer_accuracy"] * 100).round(1)
    pareto_df["avg_lat_s"] = (pareto_df["avg_latency_ms"] / 1000.0).round(2)

    pareto_df["label_dy"] = pareto_df["architecture"].map(
        {
            "A_full_history": -18,
            "B_vector_rag": -28,
            "C_recency_rag": 24,
            "D_temporal_memory": -24,
        }
    )
    scatter = (
        alt.Chart(pareto_df)
        .mark_circle(opacity=0.88)
        .encode(
            x=alt.X("avg_tokens:Q", title="Avg Total Tokens per Case (Ingestion + Query)"),
            y=alt.Y("acc_pct:Q", title="Answer Accuracy (%)", scale=alt.Scale(domain=[60, 106])),
            size=alt.Size(
                "avg_lat_s:Q",
                title="Avg Latency (s)",
                scale=alt.Scale(range=[180, 1600]),
            ),
            color=alt.Color("label:N", title="Architecture"),
            tooltip=["label:N", "acc_pct:Q", "avg_tokens:Q", "avg_lat_s:Q"],
        )
        .properties(height=380)
    )
    labels = (
        alt.Chart(pareto_df)
        .mark_text(fontSize=12, fontWeight="bold", align="left", dx=14, dy=-4)
        .encode(
            x="avg_tokens:Q",
            y="acc_pct:Q",
            text="label:N",
            color=alt.Color("label:N", legend=None),
        )
    )
    st.altair_chart(scatter + labels, use_container_width=True)

    st.subheader("Ingestion vs. Query Latency Breakdown")
    b_lat = (
        float(
            pareto_df.loc[pareto_df["architecture"] == "B_vector_rag", "avg_latency_ms"].iloc[0]
        )
        if (pareto_df["architecture"] == "B_vector_rag").any()
        else float(pareto_df["avg_latency_ms"].min())
    )
    lat_rows: list[dict[str, Any]] = []
    for _, row in pareto_df.iterrows():
        total_s = float(row["avg_latency_ms"]) / 1000.0
        if row["architecture"] == "D_temporal_memory":
            query_s = min(total_s, b_lat / 1000.0)
            ingest_s = max(0.0, total_s - query_s)
        else:
            query_s = total_s
            ingest_s = 0.0
        lat_rows.append(
            {"label": row["label"], "Phase": "Query LLM Latency", "Seconds": round(query_s, 2)}
        )
        lat_rows.append(
            {
                "label": row["label"],
                "Phase": "Ingestion LLM Extraction (est.)",
                "Seconds": round(ingest_s, 2),
            }
        )
    lat_df = pd.DataFrame(lat_rows)
    lat_chart = (
        alt.Chart(lat_df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("label:N", title="Architecture", sort=list(ARCH_LABELS.values())),
            x=alt.X("Seconds:Q", title="Avg Latency per Case (seconds)"),
            color=alt.Color(
                "Phase:N",
                scale=alt.Scale(
                    domain=["Query LLM Latency", "Ingestion LLM Extraction (est.)"],
                    range=["#3B82F6", "#F59E0B"],
                ),
            ),
            tooltip=["label:N", "Phase:N", "Seconds:Q"],
        )
        .properties(height=240)
    )
    st.altair_chart(lat_chart, use_container_width=True)
    st.info(
        "**Honest trade-off:** `D_temporal_memory` pays ingestion extraction tokens & latency "
        "up front (amortized per turn written). For `D`, `latency_ms` records combined ingestion "
        "+ query time; the split above is estimated against `B_vector_rag`'s query baseline."
    )

with tab_matrix:
    st.subheader("3×3 Provider × Judge Matrix & Inter-Judge Agreement")
    matrix_dir = Path("results/matrix_v2")
    agreement_df = compute_pairwise_agreement(matrix_dir)
    if not agreement_df.empty:
        st.markdown("**Pairwise Inter-Judge Agreement (identical saved predictions)**")
        st.dataframe(agreement_df, use_container_width=True, hide_index=True)

        st.subheader("Judge Agreement Heatmap")
        metric_choice = st.selectbox(
            "Agreement Metric",
            ["Accuracy Agreement", "Stale-Memory Agreement", "Conflict Agreement"],
        )
        judges_present = sorted(
            {
                j
                for pair in agreement_df["Judge Pair"]
                for j in pair.split(" vs ")
            }
        )
        heat_rows: list[dict[str, Any]] = [
            {"Judge A": j, "Judge B": j, "Agreement (%)": 100.0} for j in judges_present
        ]
        for _, r in agreement_df.iterrows():
            ja, jb = r["Judge Pair"].split(" vs ")
            val = float(r[metric_choice])
            heat_rows.append({"Judge A": ja, "Judge B": jb, "Agreement (%)": val})
            heat_rows.append({"Judge A": jb, "Judge B": ja, "Agreement (%)": val})
        j_heat_df = pd.DataFrame(heat_rows)
        j_rect = (
            alt.Chart(j_heat_df)
            .mark_rect(cornerRadius=4)
            .encode(
                x=alt.X("Judge A:N", title="Judge A", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Judge B:N", title="Judge B"),
                color=alt.Color(
                    "Agreement (%):Q",
                    scale=alt.Scale(scheme="blues", domain=[80, 100]),
                ),
                tooltip=["Judge A:N", "Judge B:N", "Agreement (%):Q"],
            )
            .properties(height=280)
        )
        j_txt = (
            alt.Chart(j_heat_df)
            .mark_text(fontWeight="bold", fontSize=14)
            .encode(
                x="Judge A:N",
                y="Judge B:N",
                text=alt.Text("Agreement (%):Q", format=".1f"),
                color=alt.condition(
                    alt.datum["Agreement (%)"] > 90,
                    alt.value("white"),
                    alt.value("#111827"),
                ),
            )
        )
        st.altair_chart(j_rect + j_txt, use_container_width=True)
    else:
        st.info("No `results/matrix_v2/matrix_v2_judged_by_*.json` files found.")

    summary_csv = matrix_dir / "matrix_v2_summary.csv"
    if summary_csv.exists():
        st.markdown("**Full 3×3 Matrix Summary (`14-case stratified slice, v2 fixes`)**")
        m_df = pd.read_csv(summary_csv)
        st.dataframe(m_df, use_container_width=True, hide_index=True)

with tab_failures:
    st.subheader("Failure-Case Explorer")
    f_col1, f_col2, f_col3 = st.columns(3)
    arch_filter = f_col1.multiselect(
        "Architecture",
        options=sorted(df["architecture"].unique()),
        default=sorted(df["architecture"].unique()),
    )
    cat_filter = f_col2.multiselect(
        "Category",
        options=sorted(df["category"].unique()),
        default=sorted(df["category"].unique()),
    )
    outcome_filter = f_col3.selectbox(
        "Outcome Filter",
        ["Incorrect only", "Stale memory only", "Conflict mismatch", "All cases"],
    )

    filtered = df[df["architecture"].isin(arch_filter) & df["category"].isin(cat_filter)]
    if outcome_filter == "Incorrect only":
        filtered = filtered[~filtered["is_correct"]]
    elif outcome_filter == "Stale memory only":
        filtered = filtered[filtered["used_stale_memory"]]
    elif outcome_filter == "Conflict mismatch":
        filtered = filtered[~filtered["conflict_correct"]]

    st.caption(f"Showing **{len(filtered)}** record(s)")
    for _, row in filtered.iterrows():
        header = (
            f"[{row['arch_label']}] {row['case_id']} ({row['category']}) — "
            f"ok={row['is_correct']} | stale={row['used_stale_memory']} | "
            f"conflict_ok={row['conflict_correct']}"
        )
        with st.expander(header):
            st.markdown(f"**Question:** {row['question']}")
            st.markdown(f"**Expected:** {row['expected_answer']}")
            st.markdown(f"**Predicted:** {row['predicted_answer']}")
            if row.get("judge_reasoning"):
                st.markdown(f"**Judge Reasoning:** {row['judge_reasoning']}")
            st.caption(
                f"tokens={row['total_tokens']} | latency={row['latency_ms']:.0f} ms | "
                f"judge_used={row['judge_used']}"
            )
