"""Compare every saved run: accuracy, simplicity, settings and compute cost."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sr_studio.history import config_diff, load_runs  # noqa: E402

RUNS_DIR = PROJECT_ROOT / "runs"

st.set_page_config(page_title="Run history · SR Studio", page_icon="∑", layout="wide")
st.title("Run history")
st.caption(f"Every run saved in `{RUNS_DIR}`.")

runs = load_runs(RUNS_DIR)
if runs.empty:
    st.info("No saved runs yet. Train a model or run consensus on the main page first.")
    st.stop()

targets = sorted(runs["target"].dropna().unique())
chosen_targets = st.multiselect("Target", targets, default=targets)
kinds = st.multiselect("Kind", ["single", "consensus"], default=["single", "consensus"])
view = runs[runs["target"].isin(chosen_targets) & runs["kind"].isin(kinds)]

k = st.columns(4)
k[0].metric("Runs", len(view))
k[1].metric("Best test R²", f"{view['test_r2'].max():.6f}" if view["test_r2"].notna().any() else "–")
k[2].metric("Total compute", f"{view['wall_seconds'].fillna(0).sum() / 60:.1f} min")
k[3].metric("Consensus runs", int((view["kind"] == "consensus").sum()))

st.dataframe(view.drop(columns=["folder"]), width="stretch", hide_index=True)

left, right = st.columns(2)
with left:
    plot = view.dropna(subset=["complexity", "test_r2"])
    if not plot.empty:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(plot["complexity"], plot["test_r2"])
        for _, r in plot.iterrows():
            ax.annotate(r["run"][-6:], (r["complexity"], r["test_r2"]), fontsize=7)
        ax.set_xlabel("Equation complexity")
        ax.set_ylabel("Test R²")
        ax.set_title("Accuracy vs. complexity across runs")
        st.pyplot(fig)
with right:
    plot = view.dropna(subset=["wall_seconds", "niterations"])
    if not plot.empty:
        fig, ax = plt.subplots(figsize=(5, 4))
        sizes = 20 + 10 * plot["predictors"].fillna(1)
        ax.scatter(plot["niterations"] * plot["searches"].fillna(1), plot["wall_seconds"], s=sizes)
        ax.set_xlabel("Total iterations (iterations × searches)")
        ax.set_ylabel("Wall time (s)")
        ax.set_title("Compute cost (marker size = predictors)")
        st.pyplot(fig)
plt.close("all")

st.subheader("Compare two runs")
names = view["run"].tolist()
if len(names) >= 2:
    c = st.columns(2)
    run_a = c[0].selectbox("Run A", names, index=len(names) - 2)
    run_b = c[1].selectbox("Run B", names, index=len(names) - 1)
    side = view.set_index("run").loc[[run_a, run_b]].drop(columns=["folder"]).T
    st.dataframe(side.astype(str), width="stretch")
    diff = config_diff(RUNS_DIR, run_a, run_b)
    st.markdown("**Settings that differ**")
    if diff.empty:
        st.write("Same settings.")
    else:
        st.dataframe(diff, width="stretch", hide_index=True)
else:
    st.caption("Save at least two runs to compare them.")
