"""Interactive Streamlit dashboard for ChronoMem benchmark results.

Run (after installing dashboard extras):
    uv pip install -e ".[dashboard]"
    .venv/bin/streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import math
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

CATEGORY_LABELS = {
    "cancelled_appointments": "Cancelled Appointments",
    "changing_preferences": "Changing Preferences",
    "contradictory_instructions": "Contradictory Instructions",
    "historical_retrieval": "Historical Retrieval",
    "relocation_and_travel": "Relocation & Travel",
    "unresolvable_conflict": "Unresolvable Conflict",
    "updated_requirements": "Updated Requirements",
}


def format_pp(val: float) -> str:
    if val > 0:
        return f"+{val:.1f} pp"
    if val < 0:
        return f"{val:.1f} pp"
    return "0.0 pp"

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
    df["category_label"] = df["category"].map(lambda c: CATEGORY_LABELS.get(c, c))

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
        c4.metric(
            "D Avg Tokens (incl. ingest)",
            f"{d_tok:,.0f}",
            help=(
                "Combined write-time ingestion extraction + "
                "read-time query inference tokens per case."
            ),
        )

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
            x=alt.X(
                "label:N",
                title="Architecture",
                sort=list(ARCH_LABELS.values()),
                axis=alt.Axis(
                    labelAngle=0,
                    labelLimit=200,
                    labelPadding=8,
                    titlePadding=10,
                    labelOverlap=False,
                    labelFontSize=11,
                    labelExpr="[split(datum.label, ': ')[0], split(datum.label, ': ')[1]]",
                ),
            ),
            y=alt.Y(
                "pct:Q",
                title="Rate (%)",
                scale=alt.Scale(domain=[0, 100]),
                axis=alt.Axis(labelPadding=6, titlePadding=10),
            ),
            color=alt.Color(
                "metric:N",
                title="Metric",
                legend=alt.Legend(orient="top", columns=2, columnPadding=16, labelLimit=240),
            ),
            xOffset="metric:N",
            tooltip=[
                alt.Tooltip("label:N", title="Architecture"),
                alt.Tooltip("metric:N", title="Metric"),
                alt.Tooltip("pct:Q", title="Rate (%)", format=".1f"),
            ],
        )
        .properties(height=380, padding={"top": 12, "right": 16, "bottom": 12, "left": 8})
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
        column_config={
            "label": "Architecture",
            "n_cases": "Cases",
            "answer_accuracy": "Answer Accuracy",
            "stale_memory_rate": "Stale Memory Rate",
            "conflict_detection_accuracy": "Conflict Detection Acc",
            "judge_fail_rate": "Judge Parse Fail",
            "avg_tokens": "Avg Tokens (incl. ingest)",
            "avg_latency_ms": "Avg Latency (ms, combined)",
        },
    )

with tab_cat:
    st.subheader("Per-Category Accuracy Heatmap (%)")
    cat_df = (
        df.groupby(["category", "category_label", "arch_label"], as_index=False)
        .agg(acc=("is_correct", "mean"), n=("case_id", "count"))
    )
    cat_df["pct"] = (cat_df["acc"] * 100).round(1)

    cat_order = sorted(cat_df["category_label"].unique())
    heatmap = (
        alt.Chart(cat_df)
        .mark_rect(cornerRadius=4)
        .encode(
            x=alt.X(
                "arch_label:N",
                title="Architecture",
                sort=list(ARCH_LABELS.values()),
                axis=alt.Axis(
                    labelAngle=0,
                    labelLimit=200,
                    labelPadding=8,
                    titlePadding=10,
                    labelOverlap=False,
                    labelFontSize=11,
                    labelExpr="[split(datum.label, ': ')[0], split(datum.label, ': ')[1]]",
                ),
            ),
            y=alt.Y(
                "category_label:N",
                title="Category",
                sort=cat_order,
                axis=alt.Axis(labelLimit=260, labelPadding=8, titlePadding=10),
            ),
            color=alt.Color(
                "pct:Q",
                title="Accuracy (%)",
                scale=alt.Scale(scheme="tealblues", domain=[0, 100]),
                legend=alt.Legend(orient="top", gradientLength=200),
            ),
            tooltip=[
                alt.Tooltip("category_label:N", title="Category"),
                alt.Tooltip("arch_label:N", title="Architecture"),
                alt.Tooltip("pct:Q", title="Accuracy (%)", format=".1f"),
                alt.Tooltip("n:Q", title="Cases"),
            ],
        )
    )
    text = (
        alt.Chart(cat_df)
        .mark_text(fontWeight="bold", fontSize=13)
        .encode(
            x=alt.X("arch_label:N", sort=list(ARCH_LABELS.values())),
            y=alt.Y("category_label:N", sort=cat_order),
            text=alt.Text("pct:Q", format=".1f"),
            color=alt.condition(alt.datum.pct >= 65, alt.value("white"), alt.value("#111827")),
        )
    )
    st.altair_chart(
        (heatmap + text).properties(
            height=390,
            padding={"top": 12, "right": 16, "bottom": 12, "left": 8},
        ),
        use_container_width=True,
    )

    st.subheader("Error Reduction by Category (ChronoMem D vs. Vector RAG B)")
    err_piv = cat_df.pivot(index="category_label", columns="arch_label", values="pct")
    b_col = ARCH_LABELS["B_vector_rag"]
    d_col = ARCH_LABELS["D_temporal_memory"]
    if b_col in err_piv.columns and d_col in err_piv.columns:
        err_rows = []
        for cat_label, r in err_piv.iterrows():
            b_err = 100.0 - float(r[b_col])
            d_err = 100.0 - float(r[d_col])
            reduction_pp = round(b_err - d_err, 1)
            err_rows.append(
                {
                    "category_label": cat_label,
                    "B Error (%)": round(b_err, 1),
                    "D Error (%)": round(d_err, 1),
                    "Error Reduction (pp)": reduction_pp,
                    "label_text": format_pp(reduction_pp),
                    "Direction": "D reduces errors" if reduction_pp >= 0 else "D increases errors",
                }
            )
        err_df = pd.DataFrame(err_rows).sort_values("Error Reduction (pp)", ascending=False)
        err_min = float(err_df["Error Reduction (pp)"].min())
        err_max = float(err_df["Error Reduction (pp)"].max())
        x_dom_min = min(-20.0, math.floor((err_min - 18.0) / 5.0) * 5.0)
        x_dom_max = max(95.0, math.ceil((err_max + 18.0) / 5.0) * 5.0)
        y_sort = alt.EncodingSortField(field="Error Reduction (pp)", order="descending")

        err_bar = (
            alt.Chart(err_df)
            .mark_bar(cornerRadius=4)
            .encode(
                y=alt.Y(
                    "category_label:N",
                    title="Category",
                    sort=y_sort,
                    axis=alt.Axis(labelLimit=260, labelPadding=8, titlePadding=10),
                ),
                x=alt.X(
                    "Error Reduction (pp):Q",
                    title="Error Rate Reduction vs. Vector RAG (pp)",
                    scale=alt.Scale(domain=[x_dom_min, x_dom_max]),
                    axis=alt.Axis(labelPadding=6, titlePadding=10),
                ),
                color=alt.Color(
                    "Direction:N",
                    scale=alt.Scale(
                        domain=["D reduces errors", "D increases errors"],
                        range=["#10B981", "#EF4444"],
                    ),
                    legend=alt.Legend(orient="top", title="", labelLimit=240),
                ),
                tooltip=[
                    alt.Tooltip("category_label:N", title="Category"),
                    alt.Tooltip("B Error (%):Q", format=".1f"),
                    alt.Tooltip("D Error (%):Q", format=".1f"),
                    alt.Tooltip("Error Reduction (pp):Q", format="+.1f"),
                ],
            )
        )
        err_labels_pos = (
            alt.Chart(err_df)
            .transform_filter(alt.datum["Error Reduction (pp)"] >= 0)
            .mark_text(
                align="left",
                dx=6,
                fontSize=12,
                fontWeight="bold",
                color="#E5E7EB",
                clip=False,
            )
            .encode(
                y=alt.Y("category_label:N", sort=y_sort),
                x=alt.X("Error Reduction (pp):Q"),
                text="label_text:N",
            )
        )
        err_labels_neg = (
            alt.Chart(err_df)
            .transform_filter(alt.datum["Error Reduction (pp)"] < 0)
            .mark_text(
                align="right",
                dx=-6,
                fontSize=12,
                fontWeight="bold",
                color="#E5E7EB",
                clip=False,
            )
            .encode(
                y=alt.Y("category_label:N", sort=y_sort),
                x=alt.X("Error Reduction (pp):Q"),
                text="label_text:N",
            )
        )
        zero_rule = (
            alt.Chart(pd.DataFrame({"x": [0]}))
            .mark_rule(strokeDash=[4, 4], color="#9CA3AF", strokeWidth=1.5)
            .encode(x="x:Q")
        )
        st.altair_chart(
            (err_bar + zero_rule + err_labels_pos + err_labels_neg).properties(
                height=340,
                padding={"top": 12, "right": 28, "bottom": 12, "left": 8},
            ),
            use_container_width=True,
        )
    else:
        st.info("Run both `B_vector_rag` and `D_temporal_memory` to view error reduction.")

with tab_pareto:
    st.subheader("Accuracy vs. Token Cost (Bubble Size = Avg Combined Latency)")
    pareto_df = summary.copy()
    pareto_df["acc_pct"] = (pareto_df["answer_accuracy"] * 100).round(1)
    pareto_df["avg_lat_s"] = (pareto_df["avg_latency_ms"] / 1000.0).round(2)

    min_tok = float(pareto_df["avg_tokens"].min())
    max_tok = float(pareto_df["avg_tokens"].max())
    use_default_log_ticks = min_tok >= 200 and max_tok <= 6000
    x_log_min = 200.0 if use_default_log_ticks else max(10.0, min_tok * 0.65)
    x_log_max = 6000.0 if use_default_log_ticks else max_tok * 1.85
    x_axis = (
        alt.Axis(
            values=[250, 500, 1000, 2000, 4000],
            format=",.0f",
            labelPadding=8,
            titlePadding=10,
        )
        if use_default_log_ticks
        else alt.Axis(format=",.0f", labelPadding=8, titlePadding=10)
    )
    min_acc = float(pareto_df["acc_pct"].min())
    max_acc = float(pareto_df["acc_pct"].max())
    y_dom_min = min(60.0, math.floor((min_acc - 8.0) / 5.0) * 5.0)
    y_dom_max = max(106.0, math.ceil((max_acc + 6.0) / 2.0) * 2.0)

    arch_color_scale = alt.Scale(
        domain=list(ARCH_LABELS.values()),
        range=["#60A5FA", "#F59E0B", "#A78BFA", "#10B981"],
    )
    x_enc = alt.X(
        "avg_tokens:Q",
        title="Avg Total Tokens per Case — Log Scale (Write-Time Ingest + Read-Time Query)",
        scale=alt.Scale(type="log", domain=[x_log_min, x_log_max]),
        axis=x_axis,
    )
    y_enc = alt.Y(
        "acc_pct:Q",
        title="Answer Accuracy (%)",
        scale=alt.Scale(domain=[y_dom_min, y_dom_max]),
        axis=alt.Axis(labelPadding=6, titlePadding=10),
    )

    scatter = (
        alt.Chart(pareto_df)
        .mark_circle(opacity=0.9, stroke="#0E1117", strokeWidth=1.5)
        .encode(
            x=x_enc,
            y=y_enc,
            size=alt.Size(
                "avg_lat_s:Q",
                title="Avg Latency (s)",
                scale=alt.Scale(range=[180, 1600]),
                legend=alt.Legend(orient="top"),
            ),
            color=alt.Color(
                "label:N",
                title="Architecture",
                scale=arch_color_scale,
                legend=alt.Legend(orient="top", columns=2, columnPadding=16, labelLimit=240),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Architecture"),
                alt.Tooltip("acc_pct:Q", title="Answer Accuracy (%)", format=".1f"),
                alt.Tooltip("avg_tokens:Q", title="Avg Tokens (incl. ingest)", format=",.1f"),
                alt.Tooltip("avg_lat_s:Q", title="Avg Combined Latency (s)", format=".2f"),
            ],
        )
    )

    def _pareto_label(
        arch_key: str,
        align: str,
        dx: int,
        dy: int,
    ) -> alt.Chart:
        return (
            alt.Chart(pareto_df)
            .transform_filter(alt.datum.architecture == arch_key)
            .mark_text(
                fontSize=12,
                fontWeight="bold",
                align=align,
                dx=dx,
                dy=dy,
                color="#F3F4F6",
                clip=False,
            )
            .encode(x="avg_tokens:Q", y="acc_pct:Q", text="label:N")
        )

    label_layers = (
        _pareto_label("B_vector_rag", align="left", dx=0, dy=-20)
        + _pareto_label("A_full_history", align="left", dx=16, dy=4)
        + _pareto_label("C_recency_rag", align="left", dx=0, dy=22)
        + _pareto_label("D_temporal_memory", align="right", dx=-28, dy=4)
    )
    known_archs = set(ARCH_LABELS.keys())
    extra_df = pareto_df[~pareto_df["architecture"].isin(known_archs)]
    if not extra_df.empty:
        extra_labels = (
            alt.Chart(extra_df)
            .mark_text(
                fontSize=12,
                fontWeight="bold",
                align="left",
                dx=14,
                dy=-4,
                color="#F3F4F6",
                clip=False,
            )
            .encode(x="avg_tokens:Q", y="acc_pct:Q", text="label:N")
        )
        label_layers = label_layers + extra_labels

    st.altair_chart(
        (scatter + label_layers).properties(
            height=400,
            padding={"top": 12, "right": 28, "bottom": 12, "left": 8},
        ),
        use_container_width=True,
    )

    st.subheader("Write-Time Ingestion vs. Read-Time Query Inference Latency Breakdown")
    read_phase = "Read-Time Query Inference (per query)"
    write_phase = "Write-Time Ingestion Extraction (est., once per turn written)"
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
            {"label": row["label"], "Phase": read_phase, "Seconds": round(query_s, 2)}
        )
        lat_rows.append(
            {"label": row["label"], "Phase": write_phase, "Seconds": round(ingest_s, 2)}
        )
    lat_df = pd.DataFrame(lat_rows)
    lat_chart = (
        alt.Chart(lat_df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y(
                "label:N",
                title="Architecture",
                sort=list(ARCH_LABELS.values()),
                axis=alt.Axis(labelLimit=200, labelPadding=8, titlePadding=10),
            ),
            x=alt.X(
                "Seconds:Q",
                title="Avg Combined Latency per Case (seconds)",
                axis=alt.Axis(labelPadding=6, titlePadding=10),
            ),
            color=alt.Color(
                "Phase:N",
                scale=alt.Scale(
                    domain=[read_phase, write_phase],
                    range=["#3B82F6", "#F59E0B"],
                ),
                legend=alt.Legend(orient="top", title="Cost Phase", labelLimit=420, columns=1),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Architecture"),
                alt.Tooltip("Phase:N", title="Cost Phase"),
                alt.Tooltip("Seconds:Q", title="Avg Latency (s)", format=".2f"),
            ],
        )
        .properties(height=270, padding={"top": 12, "right": 20, "bottom": 12, "left": 8})
    )
    st.altair_chart(lat_chart, use_container_width=True)
    st.info(
        "**Write-time vs. read-time cost trade-off:** `D_temporal_memory` pays **write-time "
        "ingestion extraction** tokens and latency once per turn written; that upfront cost "
        "**amortizes across repeated read queries** (so in read-heavy workloads, steady-state "
        "latency and token cost per query approach `B_vector_rag`). Note: `results/full_100` "
        "logs **combined** `latency_ms` and `total_tokens` rather than separate ingestion/query "
        "fields, so the split above is estimated against `B_vector_rag`'s read-time query "
        "baseline."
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
        metric_descriptions = {
            "Accuracy Agreement": (
                "Share of identical predictions where both judges agreed on `is_correct`."
            ),
            "Stale-Memory Agreement": (
                "Share of identical predictions where both judges agreed on `used_stale_memory`."
            ),
            "Conflict Agreement": (
                "Share of identical predictions where both judges agreed on `conflict_correct`."
            ),
        }
        n_preds = int(agreement_df["n_predictions"].iloc[0])
        st.caption(
            f"{metric_descriptions[metric_choice]} (n = {n_preds} paired predictions per pair)"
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
                x=alt.X(
                    "Judge A:N",
                    title="Judge A",
                    axis=alt.Axis(labelAngle=0, labelLimit=160, labelPadding=8, titlePadding=10),
                ),
                y=alt.Y(
                    "Judge B:N",
                    title="Judge B",
                    axis=alt.Axis(labelAngle=0, labelLimit=160, labelPadding=8, titlePadding=10),
                ),
                color=alt.Color(
                    "Agreement (%):Q",
                    scale=alt.Scale(scheme="blues", domain=[80, 100]),
                    legend=alt.Legend(orient="top", title="Agreement (%)", gradientLength=200),
                ),
                tooltip=[
                    alt.Tooltip("Judge A:N"),
                    alt.Tooltip("Judge B:N"),
                    alt.Tooltip("Agreement (%):Q", format=".1f"),
                ],
            )
        )
        j_txt = (
            alt.Chart(j_heat_df)
            .mark_text(fontWeight="bold", fontSize=14)
            .encode(
                x="Judge A:N",
                y="Judge B:N",
                text=alt.Text("Agreement (%):Q", format=".1f"),
                color=alt.condition(
                    alt.datum["Agreement (%)"] >= 94,
                    alt.value("white"),
                    alt.value("#111827"),
                ),
            )
        )
        st.altair_chart(
            (j_rect + j_txt).properties(
                height=300,
                padding={"top": 12, "right": 16, "bottom": 12, "left": 8},
            ),
            use_container_width=True,
        )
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
        format_func=lambda a: ARCH_LABELS.get(a, a),
    )
    cat_filter = f_col2.multiselect(
        "Category",
        options=sorted(df["category"].unique()),
        default=sorted(df["category"].unique()),
        format_func=lambda c: CATEGORY_LABELS.get(c, c),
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
            f"[{row['arch_label']}] {row['case_id']} ({row['category_label']}) — "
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
