"""Streamlit dashboard — cost-per-task and success-rate trends.

Run with: streamlit run eval/dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

RESULTS_DIR = Path(".relay/eval-results")

st.set_page_config(page_title="relay eval", layout="wide")
st.title("relay — eval dashboard")

results = []
for p in sorted(RESULTS_DIR.glob("*.json")):
    results.append(json.loads(p.read_text()))

if not results:
    st.info("No eval results yet. Run `eval/harness.py` to generate some.")
else:
    import pandas as pd

    df = pd.DataFrame(results)
    col1, col2, col3 = st.columns(3)
    col1.metric("Tasks run", len(df))
    col2.metric("Success rate", f"{df['success'].mean():.0%}")
    col3.metric("Avg cost (USD)", f"${df['cost_usd'].mean():.4f}")

    st.subheader("Per-task breakdown")
    st.dataframe(df, use_container_width=True)
