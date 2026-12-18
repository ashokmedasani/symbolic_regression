"""Tests for SR Studio that run without Julia, using a stand-in regressor."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sr_studio import SRConfig, check_table, generate_script, load_table, run_experiment, save_run  # noqa: E402


class FakeRegressor:
    """Mimics the parts of PySRRegressor the app uses: fits y = 2*a + b exactly."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, X, y):
        self.columns = list(X.columns)
        self.equations_ = pd.DataFrame(
            {"complexity": [1, 5], "loss": [10.0, 0.0], "score": [0.0, 2.0],
             "equation": ["3.0", "2*a + b"]}
        )
        return self

    def predict(self, X):
        return 2 * X["a"].to_numpy() + X["b"].to_numpy()

    def sympy(self):
        a, b = sp.symbols("a b")
        return 2 * a + b


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    a, b = rng.uniform(0, 10, 50), rng.uniform(0, 10, 50)
    return pd.DataFrame({"a": a, "b": b, "label": ["x"] * 50, "y": 2 * a + b})


def test_default_config_is_valid():
    assert SRConfig().validate() == []


def test_power_constraint_only_when_power_used():
    assert "constraints" in SRConfig().pysr_kwargs()
    assert "constraints" not in SRConfig(binary_operators=["+", "*"]).pysr_kwargs()


def test_deterministic_requires_serial():
    problems = SRConfig(deterministic=True, parallelism="multithreading").validate()
    assert any("serial" in p for p in problems)


def test_check_table_flags_non_numeric_and_missing(df):
    df.loc[0, "a"] = np.nan
    check = check_table(df)
    assert "label" in check.non_numeric_columns
    assert check.columns_with_missing == {"a": 1}
    assert not check.ok


def test_load_csv_roundtrip(df):
    loaded = load_table("data.csv", df.to_csv(index=False).encode())
    assert list(loaded.columns) == list(df.columns)


def test_generated_script_compiles_and_has_settings():
    cfg = SRConfig(niterations=7, unary_operators=["exp"])
    script = generate_script(cfg, "my data.xlsx", ["a", "b"], "y")
    compile(script, "sr_run.py", "exec")
    assert "'niterations': 7" in script
    assert "read_excel" in script
    assert "['a', 'b']" in script


def test_run_experiment_and_save(df, tmp_path):
    cfg = SRConfig(niterations=1)
    result = run_experiment(df, ["a", "b"], "y", cfg, regressor_factory=FakeRegressor)
    assert result.metrics["r2"] == pytest.approx(1.0)
    assert result.test_rows == 10 and result.train_rows == 40
    assert "2*a" in result.selected_equation
    folder = save_run(result, cfg, "print(1)", ["a", "b"], "y", tmp_path)
    assert (folder / "summary.json").exists()
    assert (folder / "equations.csv").exists()


def test_run_rejects_target_as_feature(df):
    with pytest.raises(ValueError):
        run_experiment(df, ["a", "y"], "y", SRConfig(), regressor_factory=FakeRegressor)


def test_resource_monitor_records_time_and_memory():
    from sr_studio.monitor import ResourceMonitor

    with ResourceMonitor(interval=0.05) as mon:
        sum(i * i for i in range(300_000))
    r = mon.result
    assert r["wall_seconds"] > 0
    assert r["ram_peak_mib"] > 0
    assert r["samples"] >= 2


def test_run_records_resources(df, tmp_path):
    import json

    cfg = SRConfig(niterations=1)
    result = run_experiment(df, ["a", "b"], "y", cfg, regressor_factory=FakeRegressor)
    assert "ram_peak_mib" in result.resources
    folder = save_run(result, cfg, "", ["a", "b"], "y", tmp_path)
    assert "resources" in json.loads((folder / "summary.json").read_text())


def test_baselines_score_every_model(df):
    from sklearn.model_selection import train_test_split

    from sr_studio.baselines import run_baselines

    X_train, X_test, y_train, y_test = train_test_split(df[["a", "b"]], df["y"], test_size=0.2, random_state=0)
    table = run_baselines(X_train, X_test, y_train, y_test, ["+", "*"], include_gplearn=True)
    assert {"Linear regression", "Random forest", "Polynomial regression (deg 2)"} <= set(table["model"])
    linear = table.set_index("model").loc["Linear regression"]
    assert linear["r2"] > 0.999  # y is exactly linear in a and b
    if "gplearn symbolic regression" in set(table["model"]):
        eq = table.set_index("model").loc["gplearn symbolic regression", "equation"]
        assert "X0" not in eq  # placeholders replaced by column names


def test_eda_tables_and_hints(df):
    from sr_studio import eda

    corr = eda.correlation_with_target(df, ["a", "b"], "y")
    assert corr.iloc[0]["predictor"] == "a"  # y = 2a + b, so a correlates most
    out = eda.outlier_table(df, ["a", "b", "y"])
    assert set(out["column"]) == {"a", "b", "y"}
    assert isinstance(eda.operator_hints(df, ["a", "b"], "y"), list)
    for fig in (eda.correlation_heatmap(df, ["a", "b", "y"]), eda.distribution_grid(df, ["a", "b"]),
                eda.target_scatter_grid(df, ["a", "b"], "y")):
        assert fig.axes


class SeededFake:
    """Most seeds find 2.0*a + 1.0*b; seed 44 adds a spurious log(b) term."""

    def __init__(self, random_state=0, **kwargs):
        self.seed = random_state

    def fit(self, X, y):
        return self

    def _expr(self):
        a, b = sp.symbols("a b")
        jitter = sp.Float(1e-3 * (self.seed % 3))
        expr = (sp.Float(2.0) + jitter) * a + sp.Float(1.0) * b
        if self.seed == 44:
            expr += sp.Float(0.01) * sp.log(b)
        return expr

    def predict(self, X):
        f = sp.lambdify(sp.symbols("a b"), self._expr(), "numpy")
        return f(X["a"].to_numpy(), X["b"].to_numpy())

    def sympy(self):
        return self._expr()


def test_skeleton_replaces_constants():
    from sr_studio.consensus import skeleton, term_skeletons

    a, b = sp.symbols("a b")
    assert sp.sstr(skeleton(2.5 * a + 0.3 * b)) == sp.sstr(skeleton(1.1 * a + 7.0 * b))
    assert term_skeletons(3.0 * a**2 + 4.0 * a * b + 1.5) == {"a**2", "a*b", "constant"}


def test_consensus_finds_stable_terms(df, tmp_path):
    from sr_studio.consensus import run_consensus, save_consensus

    cfg = SRConfig(random_state=42)
    calls = []
    res = run_consensus(df, ["a", "b"], "y", cfg, n_runs=5, use_splits=True,
                        regressor_factory=SeededFake, progress=lambda d, t, l: calls.append((d, t)))
    assert len(res.runs) == 15
    assert calls[-1] == (15, 15)
    support = res.term_support.set_index("term")["support"]
    assert support["a"] == 1.0 and support["b"] == 1.0
    assert support["log(b)"] < 0.5  # the one-off term is flagged as weak
    assert "log" not in res.consensus_skeleton
    assert res.agreement == pytest.approx(12 / 15)
    folder = save_consensus(res, cfg, ["a", "b"], "y", tmp_path)
    assert (folder / "term_support.csv").exists()


def test_history_loads_single_and_consensus_runs(df, tmp_path):
    import time

    from sr_studio.consensus import run_consensus, save_consensus
    from sr_studio.history import config_diff, load_runs

    cfg = SRConfig(niterations=1)
    save_run(run_experiment(df, ["a", "b"], "y", cfg, regressor_factory=FakeRegressor), cfg, "", ["a", "b"], "y", tmp_path)
    time.sleep(1.1)  # folders are named by second
    cfg2 = SRConfig(niterations=3)
    res = run_consensus(df, ["a", "b"], "y", cfg2, n_runs=2, regressor_factory=SeededFake)
    save_consensus(res, cfg2, ["a", "b"], "y", tmp_path)
    runs = load_runs(tmp_path)
    assert set(runs["kind"]) == {"single", "consensus"}
    assert runs["complexity"].notna().all()
    diff = config_diff(tmp_path, runs["run"].iloc[0], runs["run"].iloc[1])
    assert "niterations" in set(diff["setting"])


def test_pdf_report_has_three_pages(df):
    from sr_studio.report import build_report

    cfg = SRConfig(niterations=1)
    result = run_experiment(df, ["a", "b"], "y", cfg, regressor_factory=FakeRegressor)
    pdf = build_report(result, cfg, ["a", "b"], "y", "data.csv")
    assert pdf.startswith(b"%PDF")
    assert pdf.count(b"/Type /Page") - pdf.count(b"/Type /Pages") == 3


def test_case_study_generator_matches_laws(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "gen", Path(__file__).resolve().parents[1] / "case_studies" / "generate_datasets.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    monkeypatch.setattr(gen, "OUT", tmp_path)
    gen.main()
    gas = pd.read_csv(tmp_path / "ideal_gas.csv")
    ratio = gas["P_kpa"] / (8.314 * gas["n_mol"] * gas["T_kelvin"] / gas["V_litres"])
    assert abs(ratio.mean() - 1) < 0.01
    assert len(list(tmp_path.glob("*.csv"))) == 3


def test_pysr_writes_equation_files_to_temp_folder():
    assert SRConfig().pysr_kwargs()["temp_equation_file"] is True
