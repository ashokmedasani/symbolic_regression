"""Train a symbolic regression model from an SRConfig and collect results."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from .baselines import run_baselines
from .config import SRConfig
from .monitor import ResourceMonitor


@dataclass
class RunResult:
    equations: pd.DataFrame
    selected_equation: str
    selected_latex: str | None
    metrics: dict[str, float]
    baseline_metrics: dict[str, float]
    baselines: pd.DataFrame | None
    y_test: np.ndarray
    y_pred: np.ndarray
    fit_seconds: float
    resources: dict[str, Any]
    train_rows: int
    test_rows: int
    extra: dict[str, Any] = field(default_factory=dict)


def _default_factory(**kwargs):
    from pysr import PySRRegressor  # imported lazily: first import sets up Julia

    return PySRRegressor(**kwargs)


def score(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def run_experiment(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    config: SRConfig,
    regressor_factory: Callable[..., Any] | None = None,
) -> RunResult:
    """Split, fit PySR, evaluate on held-out rows, and compare to a linear baseline."""
    problems = config.validate()
    if not features:
        problems.append("Choose at least one predictor column.")
    if target in features:
        problems.append("The target can't also be a predictor.")
    if problems:
        raise ValueError(" ".join(problems))

    X = df[features]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state
    )

    factory = regressor_factory or _default_factory
    model = factory(**config.pysr_kwargs())
    started = time.perf_counter()
    with ResourceMonitor() as monitor:
        model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started

    y_pred = np.asarray(model.predict(X_test))
    metrics = score(y_test, y_pred)

    # A plain linear regression gives a floor the found equation should beat.
    from sklearn.linear_model import LinearRegression

    baseline = LinearRegression().fit(X_train, y_train)
    baseline_metrics = score(y_test, baseline.predict(X_test))
    baselines = None
    if config.run_baselines:
        baselines = run_baselines(
            X_train, X_test, y_train, y_test,
            operators=config.binary_operators + config.unary_operators,
            random_state=config.random_state,
            include_gplearn=config.include_gplearn,
        )

    expression = model.sympy()
    try:
        import sympy as sp

        latex = sp.latex(expression)
    except Exception:  # display only; never block results on formatting
        latex = None

    equations = model.equations_
    columns = [c for c in ("complexity", "loss", "score", "equation") if c in equations.columns]
    return RunResult(
        equations=equations[columns].copy(),
        selected_equation=str(expression),
        selected_latex=latex,
        metrics=metrics,
        baseline_metrics=baseline_metrics,
        baselines=baselines,
        y_test=np.asarray(y_test),
        y_pred=y_pred,
        fit_seconds=fit_seconds,
        resources=monitor.result,
        train_rows=len(X_train),
        test_rows=len(X_test),
    )


def save_run(
    result: RunResult,
    config: SRConfig,
    script: str,
    features: list[str],
    target: str,
    runs_dir: Path,
) -> Path:
    """Write a run record so every experiment from the app is reproducible."""
    folder = runs_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run_script.py").write_text(script, encoding="utf-8")
    result.equations.to_csv(folder / "equations.csv", index=False)
    summary = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "features": features,
        "target": target,
        "config": config.to_dict(),
        "selected_equation": result.selected_equation,
        "selected_complexity": _complexity(result.selected_equation),
        "metrics": result.metrics,
        "linear_baseline_metrics": result.baseline_metrics,
        "baselines": [] if result.baselines is None else result.baselines.drop(columns="equation", errors="ignore").to_dict("records"),
        "fit_seconds": result.fit_seconds,
        "resources": result.resources,
        "predictor_count": len(features),
        "train_rows": result.train_rows,
        "test_rows": result.test_rows,
    }
    if result.baselines is not None:
        result.baselines.to_csv(folder / "baselines.csv", index=False)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return folder


def _complexity(equation: str) -> int | None:
    """Operator plus symbol count, a rough size measure comparable across runs."""
    try:
        import sympy as sp

        expr = sp.sympify(equation)
        return int(sp.count_ops(expr)) + len(expr.atoms(sp.Symbol, sp.Number))
    except Exception:
        return None
