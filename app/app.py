"""SR Studio: upload a clean dataset, choose symbolic regression settings,
review the generated code, train, and inspect the discovered equations.

Run from the project folder:  streamlit run app/app.py
Data never leaves this machine: training runs locally through PySR.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sr_studio import eda  # noqa: E402
from sr_studio.report import build_report  # noqa: E402
from sr_studio.consensus import run_consensus, save_consensus  # noqa: E402
from sr_studio import SRConfig, check_table, generate_script, load_table, run_experiment, save_run  # noqa: E402
from sr_studio.config import BINARY_OPERATOR_CHOICES, UNARY_OPERATOR_CHOICES  # noqa: E402

RUNS_DIR = PROJECT_ROOT / "runs"

st.set_page_config(page_title="SR Studio", page_icon="∑", layout="wide")
st.title("SR Studio")
st.caption(
    "Discover readable equations from your own data with symbolic regression. "
    "Everything runs locally; your dataset is never uploaded to a server. "
    "Saved runs can be compared on the **Run history** page in the sidebar."
)

# ---------------------------------------------------------------- 1. Data
st.header("1. Upload a clean dataset")
uploaded = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])

if uploaded is None:
    st.info("Upload a file to begin. Sample datasets are in the `Data/` folder.")
    st.stop()

try:
    df = load_table(uploaded.name, uploaded.getvalue())
except Exception as exc:  # show the reason instead of a stack trace
    st.error(f"Couldn't read the file: {exc}")
    st.stop()

check = check_table(df)
c1, c2, c3 = st.columns(3)
c1.metric("Rows", check.rows)
c2.metric("Columns", check.columns)
c3.metric("Numeric columns", len(check.numeric_columns))
for warning in check.warnings:
    st.warning(warning)
with st.expander("Preview and summary", expanded=False):
    st.dataframe(df.head(20), width="stretch")
    st.dataframe(df.describe().T, width="stretch")

if len(check.numeric_columns) < 2:
    st.stop()

# ---------------------------------------------------------------- 2. Variables
st.header("2. Choose the target and predictors")
numeric = check.numeric_columns
target = st.selectbox("Target (what to predict)", numeric, index=len(numeric) - 1)
features = st.multiselect(
    "Predictors", [c for c in numeric if c != target], default=[c for c in numeric if c != target]
)

# ---------------------------------------------------------------- 3. Explore
st.header("3. Explore the data")
if features:
    eda_cols = features + [target]
    for hint in eda.operator_hints(df, features, target):
        st.info(hint)
    tab_corr, tab_dist, tab_scatter, tab_out, tab_sum = st.tabs(
        ["Correlations", "Distributions", "Target vs. predictors", "Outliers", "Summary"]
    )
    with tab_corr:
        st.dataframe(eda.correlation_with_target(df, features, target), width="stretch", hide_index=True)
        st.caption(
            "Spearman much higher than Pearson suggests a monotonic but non-linear relationship, "
            "which symbolic regression is well suited to find."
        )
        st.pyplot(eda.correlation_heatmap(df, eda_cols))
    with tab_dist:
        st.pyplot(eda.distribution_grid(df, eda_cols))
    with tab_scatter:
        st.pyplot(eda.target_scatter_grid(df, features, target))
    with tab_out:
        st.dataframe(eda.outlier_table(df, eda_cols), width="stretch", hide_index=True)
        st.caption("Values beyond 1.5 × IQR from the quartiles. Extreme rows can dominate the squared-error loss.")
    with tab_sum:
        st.dataframe(eda.summary_table(df, eda_cols), width="stretch")
    plt.close("all")

# ---------------------------------------------------------------- 4. Settings
st.header("4. Symbolic regression settings")
defaults = SRConfig()
left, right = st.columns(2)
with left:
    st.subheader("Search space")
    binary_ops = st.multiselect(
        "Binary operators", BINARY_OPERATOR_CHOICES, default=defaults.binary_operators,
        help="Operators that combine two sub-expressions.",
    )
    unary_ops = st.multiselect(
        "Unary operators", UNARY_OPERATOR_CHOICES, default=defaults.unary_operators,
        help="Functions applied to one sub-expression. More operators mean a larger search.",
    )
    limit_power = st.checkbox(
        "Keep exponents simple (constrain ^)", value=defaults.limit_power_exponent,
        disabled="^" not in binary_ops,
    )
    maxsize = st.slider("Max equation size (complexity)", 5, 60, defaults.maxsize)
    parsimony = st.number_input(
        "Parsimony penalty", min_value=0.0, value=defaults.parsimony, step=0.0001, format="%.4f",
        help="Higher values favour shorter equations and reduce expression bloat.",
    )
with right:
    st.subheader("Search effort and evaluation")
    niterations = st.number_input("Iterations", 1, 5000, defaults.niterations, step=50)
    populations = st.number_input("Populations", 1, 200, defaults.populations)
    population_size = st.number_input("Population size", 5, 500, defaults.population_size)
    test_pct = st.slider("Held-out test set (%)", 5, 50, int(defaults.test_size * 100))
    random_state = st.number_input("Random seed", 0, 10_000_000, defaults.random_state)
    deterministic = st.checkbox(
        "Deterministic (same seed gives same equation)", value=defaults.deterministic
    )
    parallelism = st.selectbox(
        "Parallelism", ["serial", "multithreading", "multiprocessing"],
        disabled=deterministic,
        help="Deterministic runs must be serial.",
    )
    timeout = st.number_input("Time limit in seconds (0 = none)", 0, 86_400, 0, step=60)
    run_baselines_opt = st.checkbox(
        "Compare against baseline models", value=True,
        help="Linear, polynomial (degree 2), random forest and gplearn on the same split.",
    )
    include_gplearn = st.checkbox("Include gplearn", value=True, disabled=not run_baselines_opt)

config = SRConfig(
    binary_operators=binary_ops,
    unary_operators=unary_ops,
    limit_power_exponent=limit_power,
    maxsize=int(maxsize),
    niterations=int(niterations),
    populations=int(populations),
    population_size=int(population_size),
    parsimony=float(parsimony),
    timeout_in_seconds=int(timeout) or None,
    random_state=int(random_state),
    deterministic=deterministic,
    parallelism="serial" if deterministic else parallelism,
    test_size=test_pct / 100,
    run_baselines=run_baselines_opt,
    include_gplearn=include_gplearn,
)
problems = config.validate()
if not features:
    problems.append("Choose at least one predictor column.")
for problem in problems:
    st.error(problem)

# ---------------------------------------------------------------- 5. Code
st.header("5. Generated code")
script = generate_script(config, uploaded.name, features, target)
st.caption("This script reproduces the run outside the app. Download it to rerun or share.")
st.code(script, language="python")
st.download_button("Download script", script, file_name="sr_run.py", mime="text/x-python")

# ---------------------------------------------------------------- 6. Train
st.header("6. Train and review results")
st.caption(
    "The first run in a session sets up Julia and can take several minutes. "
    "Start with fewer iterations for a quick check."
)
if st.button("Start training", type="primary", disabled=bool(problems)):
    with st.spinner("Searching for equations..."):
        try:
            result = run_experiment(df, features, target, config)
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            st.stop()
    st.session_state["result"] = result
    st.session_state["run_folder"] = save_run(result, config, script, features, target, RUNS_DIR)
    pdf_bytes = build_report(result, config, features, target, uploaded.name)
    (st.session_state["run_folder"] / "report.pdf").write_bytes(pdf_bytes)
    st.session_state["report_pdf"] = pdf_bytes

def show_results(result):

    st.success(f"Done in {result.fit_seconds:.1f} s. Run saved to `{st.session_state['run_folder']}`.")
    st.subheader("Selected equation")
    if result.selected_latex:
        st.latex(f"{target} = {result.selected_latex}")
    else:
        st.code(result.selected_equation)

    m = result.metrics
    b = result.baseline_metrics
    cols = st.columns(3)
    cols[0].metric("R² (test)", f"{m['r2']:.6f}", f"{m['r2'] - b['r2']:+.4f} vs linear")
    cols[1].metric("RMSE (test)", f"{m['rmse']:.4g}", f"{m['rmse'] - b['rmse']:+.4g} vs linear", delta_color="inverse")
    cols[2].metric("MAE (test)", f"{m['mae']:.4g}", f"{m['mae'] - b['mae']:+.4g} vs linear", delta_color="inverse")
    st.caption(f"Trained on {result.train_rows} rows, tested on {result.test_rows} held-out rows.")

    with st.expander("Compute resources for this run"):
        r = result.resources
        rc = st.columns(4)
        rc[0].metric("Wall time", f"{r['wall_seconds']:.1f} s")
        rc[1].metric("CPU time", f"{r['cpu_seconds']:.1f} s")
        rc[2].metric("CPU use", f"{r['cpu_utilization_percent']:.0f}%", help="Share of all logical cores used on average.")
        rc[3].metric("Peak RAM", f"{r['ram_peak_mib']:.0f} MiB", f"+{r['ram_added_mib']:.0f} MiB during fit")
        st.caption(
            f"{r['cpu_physical_cores']} physical / {r['cpu_logical_cores']} logical cores, "
            f"{r['system_ram_total_mib'] / 1024:.1f} GiB RAM, {r['os']}. "
            "Peaks are sampled twice a second, so very short spikes can be missed."
        )

    plot_left, plot_right = st.columns(2)
    with plot_left:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(result.y_test, result.y_pred, s=18)
        lo = min(result.y_test.min(), result.y_pred.min())
        hi = max(result.y_test.max(), result.y_pred.max())
        ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title("Held-out predictions")
        st.pyplot(fig)
    with plot_right:
        fig, ax = plt.subplots(figsize=(5, 4))
        eq = result.equations
        ax.plot(eq["complexity"], eq["loss"], marker="o")
        ax.set_yscale("log")
        ax.set_xlabel("Complexity")
        ax.set_ylabel("Loss (log scale)")
        ax.set_title("Accuracy vs. simplicity (Pareto front)")
        st.pyplot(fig)

    if result.baselines is not None:
        st.subheader("Comparison with baseline models")
        pysr_row = {"model": "PySR (this run)", **result.metrics, "fit_seconds": round(result.fit_seconds, 3),
                    "equation": result.selected_equation}
        table = pd.concat([pd.DataFrame([pysr_row]), result.baselines], ignore_index=True)
        st.dataframe(table, width="stretch", hide_index=True)
        st.caption("All models use the same training rows and are scored on the same held-out rows.")

    st.subheader("All candidate equations")
    st.dataframe(result.equations, width="stretch")
    st.download_button(
        "Download equations (CSV)", result.equations.to_csv(index=False), file_name="equations.csv"
    )

    pdf_bytes = st.session_state.get("report_pdf")
    if pdf_bytes:
        st.download_button(
            "Download PDF report", pdf_bytes, file_name="sr_report.pdf", mime="application/pdf", type="primary"
        )


if st.session_state.get("result") is not None:
    show_results(st.session_state["result"])

# ---------------------------------------------------------------- 7. Consensus
st.header("7. Multi-run consensus")
st.markdown(
    "One run of a random search can include terms that are artifacts of that run. "
    "Consensus repeats the search with different seeds (and optionally on the odd-row and "
    "even-row halves of the training data), groups equations by structure with constants "
    "replaced by **C**, and reports how often each term appears. Terms found in most runs "
    "are the ones to trust."
)
cc = st.columns(3)
n_runs = cc[0].number_input("Runs per data subset", 2, 50, 5)
use_splits = cc[1].checkbox("Also run on odd and even row halves", value=False)
total_runs = n_runs * (3 if use_splits else 1)
cc[2].metric("Total searches", total_runs)
st.caption("Each search uses the settings above. Total time is roughly one training run multiplied by this number.")

if st.button("Run consensus", disabled=bool(problems)):
    bar = st.progress(0.0, text="Starting...")

    def _progress(done, total, label):
        bar.progress(done / total, text=f"Search {min(done + 1, total)} of {total}: {label}")

    try:
        consensus = run_consensus(df, features, target, config, int(n_runs), use_splits, progress=_progress)
    except Exception as exc:
        st.error(f"Consensus failed: {exc}")
        st.stop()
    st.session_state["consensus"] = consensus
    st.session_state["consensus_folder"] = save_consensus(consensus, config, features, target, RUNS_DIR)

consensus = st.session_state.get("consensus")
if consensus is not None:
    st.success(f"Saved to `{st.session_state['consensus_folder']}`.")
    k = st.columns(3)
    k[0].metric("Agreement", f"{consensus.agreement:.0%}", help="Share of runs in the largest structural group.")
    k[1].metric("Consensus R² (test)", f"{consensus.consensus_test_r2:.6f}")
    k[2].metric("Distinct structures", len(consensus.skeleton_counts))
    st.markdown("**Consensus equation** (best held-out member of the largest group)")
    st.code(f"{target} = {consensus.consensus_equation}")
    st.markdown("**Structure**")
    st.code(f"{target} = {consensus.consensus_skeleton}")
    t1, t2, t3 = st.tabs(["Term support", "Structures", "All runs"])
    with t1:
        st.dataframe(consensus.term_support, width="stretch", hide_index=True)
        st.caption("Support is the share of runs whose equation contains the term (coefficients ignored).")
    with t2:
        st.dataframe(consensus.skeleton_counts, width="stretch", hide_index=True)
    with t3:
        st.dataframe(consensus.runs, width="stretch", hide_index=True)
