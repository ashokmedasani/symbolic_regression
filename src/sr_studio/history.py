"""Read saved runs back so experiments can be compared over time."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_runs(runs_dir: Path) -> pd.DataFrame:
    """One row per saved run (single training runs and consensus runs)."""
    rows = []
    for summary_path in sorted(Path(runs_dir).glob("*/summary.json")):
        try:
            s = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        cfg = s.get("config", {})
        res = s.get("resources", {}) or {}
        is_consensus = s.get("kind") == "consensus"
        metrics = s.get("metrics", {})
        rows.append({
            "run": summary_path.parent.name,
            "kind": "consensus" if is_consensus else "single",
            "saved_at": s.get("saved_at"),
            "target": s.get("target"),
            "predictors": len(s.get("features", [])),
            "train_rows": s.get("train_rows"),
            "equation": s.get("consensus_equation") if is_consensus else s.get("selected_equation"),
            "complexity": s.get("selected_complexity"),
            "test_r2": s.get("consensus_test_r2") if is_consensus else metrics.get("r2"),
            "test_rmse": None if is_consensus else metrics.get("rmse"),
            "linear_r2": (s.get("linear_baseline_metrics") or {}).get("r2"),
            "agreement": s.get("agreement"),
            "searches": s.get("runs") if is_consensus else 1,
            "niterations": cfg.get("niterations"),
            "maxsize": cfg.get("maxsize"),
            "parsimony": cfg.get("parsimony"),
            "binary_operators": " ".join(cfg.get("binary_operators", [])),
            "unary_operators": " ".join(cfg.get("unary_operators", [])),
            "seed": cfg.get("random_state"),
            "wall_seconds": res.get("wall_seconds", s.get("fit_seconds")),
            "ram_peak_mib": res.get("ram_peak_mib"),
            "cpu_utilization_percent": res.get("cpu_utilization_percent"),
            "folder": str(summary_path.parent),
        })
    return pd.DataFrame(rows)


def config_diff(runs_dir: Path, run_a: str, run_b: str) -> pd.DataFrame:
    """Settings that differ between two saved runs."""
    def cfg(name):
        return json.loads((Path(runs_dir) / name / "summary.json").read_text(encoding="utf-8")).get("config", {})

    a, b = cfg(run_a), cfg(run_b)
    keys = sorted(set(a) | set(b))
    rows = [{"setting": k, run_a: str(a.get(k)), run_b: str(b.get(k))} for k in keys if a.get(k) != b.get(k)]
    return pd.DataFrame(rows)
