"""One-click PDF report of a training run, built with matplotlib only."""

from __future__ import annotations

import io
import textwrap
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from .config import SRConfig  # noqa: E402

PAGE = (8.27, 11.69)  # A4 portrait, inches


def _wrap(text: str, width: int = 95) -> str:
    return "\n".join(textwrap.wrap(str(text), width)) or "-"


def _table(ax, rows, col_labels, font=8, col_widths=None):
    ax.axis("off")
    if not rows:
        return
    table = ax.table(cellText=rows, colLabels=col_labels, loc="upper center", cellLoc="left",
                     colWidths=col_widths)
    table.auto_set_font_size(False)
    table.set_fontsize(font)
    table.scale(1, 1.3)


def build_report(result, config: SRConfig, features: list[str], target: str, dataset_name: str) -> bytes:
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        # Page 1: summary
        fig = plt.figure(figsize=PAGE)
        fig.text(0.08, 0.95, "Symbolic Regression Run Report", fontsize=18, weight="bold")
        fig.text(0.08, 0.925, f"Generated {datetime.now():%Y-%m-%d %H:%M} by SR Studio", fontsize=9, color="gray")
        y = 0.88
        for label, value in [
            ("Dataset", dataset_name),
            ("Target", target),
            ("Predictors", ", ".join(features)),
            ("Rows", f"{result.train_rows} training, {result.test_rows} held-out test"),
        ]:
            fig.text(0.08, y, f"{label}:", fontsize=10, weight="bold", va="top")
            fig.text(0.25, y, _wrap(value, 70), fontsize=10, va="top")
            y -= 0.03
        fig.text(0.08, y - 0.01, "Selected equation", fontsize=12, weight="bold")
        fig.text(0.08, y - 0.04, _wrap(f"{target} = {result.selected_equation}"), fontsize=9,
                 family="monospace", va="top")
        m, b = result.metrics, result.baseline_metrics
        ax = fig.add_axes([0.08, 0.42, 0.84, 0.18])
        _table(ax, [
            ["R²", f"{m['r2']:.6f}", f"{b['r2']:.6f}"],
            ["RMSE", f"{m['rmse']:.4g}", f"{b['rmse']:.4g}"],
            ["MAE", f"{m['mae']:.4g}", f"{b['mae']:.4g}"],
        ], ["Test metric", "PySR", "Linear regression"], font=10)
        fig.text(0.08, 0.62, "Held-out performance", fontsize=12, weight="bold")
        fig.text(0.08, 0.38, "Settings", fontsize=12, weight="bold")
        settings = config.to_dict()
        lines = [f"{k}: {v}" for k, v in settings.items()]
        fig.text(0.08, 0.36, "\n".join(lines), fontsize=8, family="monospace", va="top")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: plots
        fig, axes = plt.subplots(2, 1, figsize=PAGE)
        axes[0].scatter(result.y_test, result.y_pred, s=18)
        lo = min(result.y_test.min(), result.y_pred.min())
        hi = max(result.y_test.max(), result.y_pred.max())
        axes[0].plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
        axes[0].set_xlabel("Actual")
        axes[0].set_ylabel("Predicted")
        axes[0].set_title("Held-out predictions")
        eq = result.equations
        axes[1].plot(eq["complexity"], eq["loss"], marker="o")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("Complexity")
        axes[1].set_ylabel("Loss (log scale)")
        axes[1].set_title("Accuracy vs. simplicity (Pareto front)")
        fig.tight_layout(pad=3)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 3: baselines, resources, candidate equations
        fig = plt.figure(figsize=PAGE)
        fig.text(0.08, 0.95, "Baseline comparison", fontsize=12, weight="bold")
        if result.baselines is not None and "r2" in result.baselines:
            rows = [["PySR (this run)", f"{m['r2']:.6f}", f"{m['rmse']:.4g}", f"{result.fit_seconds:.1f}"]]
            for _, r in result.baselines.dropna(subset=["r2"]).iterrows():
                rows.append([r["model"], f"{r['r2']:.6f}", f"{r['rmse']:.4g}", f"{r['fit_seconds']:.1f}"])
            _table(fig.add_axes([0.08, 0.74, 0.84, 0.2]), rows, ["Model", "Test R²", "Test RMSE", "Fit s"],
                   col_widths=[0.4, 0.2, 0.2, 0.2])
        else:
            fig.text(0.08, 0.92, "Baselines were not run.", fontsize=9)
        fig.text(0.08, 0.70, "Compute resources", fontsize=12, weight="bold")
        res = result.resources or {}
        res_lines = [f"{k}: {v}" for k, v in res.items()]
        fig.text(0.08, 0.68, "\n".join(res_lines) or "-", fontsize=8, family="monospace", va="top")
        fig.text(0.08, 0.43, "Candidate equations (Pareto front)", fontsize=12, weight="bold")
        rows = [[int(r["complexity"]), f"{r['loss']:.4g}", textwrap.shorten(str(r["equation"]), 80)]
                for _, r in eq.head(18).iterrows()]
        _table(fig.add_axes([0.08, 0.03, 0.84, 0.39]), rows, ["Size", "Loss", "Equation"], font=7,
               col_widths=[0.08, 0.12, 0.8])
        pdf.savefig(fig)
        plt.close(fig)
    return buffer.getvalue()
