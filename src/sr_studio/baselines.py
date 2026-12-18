"""Reference models to judge a symbolic regression result against.

A discovered equation is only convincing if it beats (or matches, while being
far simpler than) standard models trained on the same split:

* linear regression: the simplest interpretable floor
* polynomial regression (degree 2): interpretable, captures squares and products
* random forest: a strong black-box reference for accuracy
* gplearn: classic genetic-programming symbolic regression, for method comparison
"""

from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# PySR operator name -> gplearn function name, where gplearn has one.
_GPLEARN_FUNCTIONS = {
    "+": "add", "-": "sub", "*": "mul", "/": "div",
    "sqrt": "sqrt", "log": "log", "abs": "abs", "neg": "neg",
    "sin": "sin", "cos": "cos",
}


def gplearn_available() -> bool:
    try:
        import gplearn  # noqa: F401
    except ImportError:
        return False
    return True


def _metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def _polynomial_equation(pipeline, feature_names) -> str:
    poly = pipeline.named_steps["polynomialfeatures"]
    reg = pipeline.named_steps["linearregression"]
    names = poly.get_feature_names_out(feature_names)
    terms = [f"{reg.intercept_:.4g}"]
    for coef, name in zip(reg.coef_, names):
        if abs(coef) > 1e-8:
            terms.append(f"{coef:+.4g}*{name.replace(' ', '*')}")
    return " ".join(terms)


def build_models(operators: list[str], random_state: int, include_gplearn: bool = True) -> dict:
    models = {
        "Linear regression": LinearRegression(),
        "Polynomial regression (deg 2)": make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression()),
        "Random forest": RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1),
    }
    if include_gplearn and gplearn_available():
        from gplearn.genetic import SymbolicRegressor

        functions = [_GPLEARN_FUNCTIONS[o] for o in operators if o in _GPLEARN_FUNCTIONS] or ["add", "sub", "mul", "div"]
        models["gplearn symbolic regression"] = SymbolicRegressor(
            population_size=1000,
            generations=20,
            function_set=tuple(dict.fromkeys(functions)),
            parsimony_coefficient=0.001,
            random_state=random_state,
            n_jobs=1,
        )
    return models


def run_baselines(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train,
    y_test,
    operators: list[str],
    random_state: int = 42,
    include_gplearn: bool = True,
) -> pd.DataFrame:
    """Fit each reference model on the same split and score it on held-out rows."""
    rows = []
    feature_names = [str(c) for c in X_train.columns]
    for name, model in build_models(operators, random_state, include_gplearn).items():
        started = time.perf_counter()
        try:
            model.fit(X_train, y_train)
            pred = np.asarray(model.predict(X_test))
        except Exception as exc:  # one failing baseline shouldn't hide the others
            rows.append({"model": name, "error": str(exc)})
            continue
        seconds = time.perf_counter() - started
        equation = ""
        if name == "Linear regression":
            equation = f"{model.intercept_:.4g} " + " ".join(
                f"{c:+.4g}*{f}" for c, f in zip(model.coef_, feature_names)
            )
        elif name.startswith("Polynomial"):
            equation = _polynomial_equation(model, feature_names)
        elif name.startswith("gplearn"):
            equation = re.sub(r"\bX(\d+)\b", lambda m: feature_names[int(m.group(1))], str(model._program))
        else:
            equation = "(black box: 200 trees)"
        rows.append({"model": name, **_metrics(y_test, pred), "fit_seconds": round(seconds, 3), "equation": equation})
    return pd.DataFrame(rows)
