"""Streamlit dashboard scaffold for inspecting ChronoMem benchmark results.

Run (after installing dashboard extras):
    uv pip install -e ".[dashboard]"
    uv run streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="ChronoMem Benchmark Dashboard", layout="wide")
st.title("ChronoMem — Time-Aware Memory Benchmark")
st.caption("Comparing Full History (A), Vector RAG (B), Recency RAG (C), and Temporal Memory (D)")

results_dir = Path("results")
result_files = sorted(results_dir.glob("benchmark_*.json"), reverse=True)

if not result_files:
    st.info(
        "No benchmark reports found in `results/` yet. "
        "Run `chronomem-bench --provider mock --dataset data/sample_eval.jsonl` to generate one."
    )
    st.stop()

selected = st.selectbox("Select benchmark report", result_files, format_func=lambda p: p.name)
payload = json.loads(selected.read_text(encoding="utf-8"))

st.subheader(f"Run: `{payload['provider']}` / `{payload['model']}` ({payload['n_cases']} cases)")
summary_df = pd.DataFrame(payload.get("summary", []))
if not summary_df.empty:
    st.dataframe(summary_df, use_container_width=True)

records_df = pd.DataFrame(payload.get("records", []))
if not records_df.empty:
    with st.expander("Per-case results"):
        st.dataframe(records_df, use_container_width=True)
