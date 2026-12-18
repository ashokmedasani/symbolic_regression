"""Multi-run consensus: trust the structure that independent runs agree on.

Symbolic regression is a random search, so one run's equation can contain
terms that are artifacts of that run. Following the design in the research
tracker (27 Aug 2026), this module:

1. runs PySR several times with different seeds on the full training data,
   and optionally on the odd-row and even-row halves of it;
2. reduces each selected equation to a *skeleton* (every fitted constant
   replaced by ``C``) so runs that found the same form group together;
3. measures *term support*: the share of runs whose equation contains each
   additive term, so stable terms stand out from one-off ones;
4. picks a consensus equation: from the largest skeleton group, the member
   with the best score on the held-out test rows (never used in training).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
import sympy as sp
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from .config import SRConfig
from .monitor import ResourceMonitor

C = sp.Symbol("C")


def skeleton(expr: sp.Expr) -> sp.Expr:
    """Replace every floating-point constant with the placeholder C."""
    expr = sp.sympify(expr)
    floats = expr.atoms(sp.Float)
    return expr.xreplace({f: C for f in floats}) if floats else expr


def term_skeletons(expr: sp.Expr) -> set[str]:
    """Additive terms of the expanded expression, without their numeric coefficients."""
    expanded = sp.expand(sp.sympify(expr))
    terms = set()
    for term in sp.Add.make_args(expanded):
        coeff, rest = term.as_coeff_Mul()
        if rest == 1:
            terms.add("constant")
            continue
        floats = rest.atoms(sp.Float)
        rest = rest.xreplace({f: C for f in floats}) if floats else rest
        terms.add(sp.sstr(rest))
    return terms


@dataclass
class ConsensusResult:
    runs: pd.DataFrame
    skeleton_counts: pd.DataFrame
    term_support: pd.DataFrame
    consensus_equation: str
    consensus_skeleton: str
    consensus_test_r2: float
    agreement: float  # share of runs in the largest skeleton group
    resources: dict[str, Any] = field(default_factory=dict)


def _subsets(X_train, y_train, use_splits: bool):
    yield "full", X_train, y_train
    if use_splits:
        order = np.argsort(X_train.index.to_numpy())
        even, odd = order[0::2], order[1::2]
        yield "even rows", X_train.iloc[even], y_train.iloc[even]
        yield "odd rows", X_train.iloc[odd], y_train.iloc[odd]


def run_consensus(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    config: SRConfig,
    n_runs: int = 5,
    use_splits: bool = False,
    regressor_factory: Callable[..., Any] | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> ConsensusResult:
    from .runner import _default_factory

    factory = regressor_factory or _default_factory
    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df[target], test_size=config.test_size, random_state=config.random_state
    )
    subsets = list(_subsets(X_train, y_train, use_splits))
    total = n_runs * len(subsets)
    rows = []
    done = 0
    with ResourceMonitor() as monitor:
        for subset_name, Xs, ys in subsets:
            for i in range(n_runs):
                seed = config.random_state + i
                kwargs = config.pysr_kwargs() | {"random_state": seed}
                if progress:
                    progress(done, total, f"{subset_name}, seed {seed}")
                model = factory(**kwargs)
                model.fit(Xs, ys)
                expr = model.sympy()
                pred = np.asarray(model.predict(X_test))
                rows.append({
                    "subset": subset_name,
                    "seed": seed,
                    "equation": sp.sstr(expr),
                    "skeleton": sp.sstr(skeleton(expr)),
                    "terms": sorted(term_skeletons(expr)),
                    "test_r2": float(r2_score(y_test, pred)),
                    "complexity": int(sp.count_ops(expr)) + len(expr.free_symbols),
                })
                done += 1
    if progress:
        progress(total, total, "done")

    runs = pd.DataFrame(rows)
    counts = runs["skeleton"].value_counts().rename_axis("skeleton").reset_index(name="runs")
    counts["share"] = (counts["runs"] / len(runs)).round(3)
    counts["best_test_r2"] = counts["skeleton"].map(runs.groupby("skeleton")["test_r2"].max())

    term_counter = Counter(t for terms in runs["terms"] for t in terms)
    support = pd.DataFrame(
        [{"term": t, "runs": n, "support": round(n / len(runs), 3)} for t, n in term_counter.items()]
    ).sort_values(["support", "term"], ascending=[False, True], ignore_index=True)

    top = counts.iloc[0]["skeleton"]
    members = runs[runs["skeleton"] == top]
    best = members.loc[members["test_r2"].idxmax()]
    runs = runs.assign(terms=runs["terms"].map(", ".join))
    return ConsensusResult(
        runs=runs,
        skeleton_counts=counts,
        term_support=support,
        consensus_equation=best["equation"],
        consensus_skeleton=top,
        consensus_test_r2=float(best["test_r2"]),
        agreement=float(counts.iloc[0]["share"]),
        resources=monitor.result,
    )


def save_consensus(result: ConsensusResult, config: SRConfig, features, target, runs_dir) -> "Path":
    import json
    from datetime import datetime
    from pathlib import Path

    folder = Path(runs_dir) / ("consensus_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder.mkdir(parents=True, exist_ok=True)
    result.runs.to_csv(folder / "consensus_runs.csv", index=False)
    result.skeleton_counts.to_csv(folder / "skeletons.csv", index=False)
    result.term_support.to_csv(folder / "term_support.csv", index=False)
    summary = {
        "kind": "consensus",
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "features": list(features),
        "target": target,
        "config": config.to_dict(),
        "runs": len(result.runs),
        "consensus_equation": result.consensus_equation,
        "consensus_skeleton": result.consensus_skeleton,
        "selected_complexity": int(result.runs.loc[result.runs["equation"] == result.consensus_equation, "complexity"].iloc[0]),
        "consensus_test_r2": result.consensus_test_r2,
        "agreement": result.agreement,
        "resources": result.resources,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return folder
