"""Exploratory data analysis before a symbolic regression search.

Looking at distributions, correlations and outliers first tells you which
operators are likely useful (for example, log for skewed positive data), which
predictors carry signal, and whether a few extreme rows could dominate the fit.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def summary_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    data = df[columns]
    table = data.describe().T
    table["skew"] = data.skew()
    table["all_positive"] = (data > 0).all()
    table["unique"] = data.nunique()
    return table


def outlier_table(df: pd.DataFrame, columns: list[str], k: float = 1.5) -> pd.DataFrame:
    """Count values outside [Q1 - k*IQR, Q3 + k*IQR] for each column."""
    rows = []
    for c in columns:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        count = int(((df[c] < lo) | (df[c] > hi)).sum())
        rows.append({"column": c, "lower_fence": lo, "upper_fence": hi, "outliers": count,
                     "outlier_percent": round(100 * count / len(df), 1)})
    return pd.DataFrame(rows)


def correlation_with_target(df: pd.DataFrame, features: list[str], target: str) -> pd.DataFrame:
    """Pearson (linear) and Spearman (monotonic) correlation of each predictor with the target.

    A predictor with high Spearman but low Pearson correlation has a monotonic,
    non-linear relationship: exactly what symbolic regression can capture.
    """
    rows = []
    for f in features:
        rows.append({
            "predictor": f,
            "pearson": df[f].corr(df[target]),
            "spearman": df[f].corr(df[target], method="spearman"),
        })
    table = pd.DataFrame(rows)
    table["nonlinearity_hint"] = (table["spearman"].abs() - table["pearson"].abs()).round(3)
    return table.sort_values("spearman", key=np.abs, ascending=False, ignore_index=True)


def operator_hints(df: pd.DataFrame, features: list[str], target: str) -> list[str]:
    hints = []
    cols = features + [target]
    positive = [c for c in cols if (df[c] > 0).all()]
    skewed = [c for c in cols if abs(df[c].skew()) > 1]
    if skewed and set(skewed) <= set(positive):
        hints.append(f"Skewed, strictly positive columns ({', '.join(skewed)}): try the log or sqrt operators.")
    non_positive = [c for c in features if not (df[c] > 0).all()]
    if non_positive:
        hints.append(
            f"Columns with zero or negative values ({', '.join(non_positive)}): log, sqrt and ^ can be undefined there."
        )
    corr = correlation_with_target(df, features, target)
    weak = corr[corr["spearman"].abs() < 0.05]["predictor"].tolist()
    if weak:
        hints.append(f"Little monotonic link to the target: {', '.join(weak)}. They may matter only in interactions.")
    return hints


def correlation_heatmap(df: pd.DataFrame, columns: list[str]):
    corr = df[columns].corr()
    fig, ax = plt.subplots(figsize=(1.0 + 0.7 * len(columns), 0.8 + 0.6 * len(columns)))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(columns)), columns, rotation=45, ha="right")
    ax.set_yticks(range(len(columns)), columns)
    for i in range(len(columns)):
        for j in range(len(columns)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation matrix")
    fig.tight_layout()
    return fig


def distribution_grid(df: pd.DataFrame, columns: list[str]):
    n = len(columns)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2.8 * nrows), squeeze=False)
    for ax, c in zip(axes.flat, columns):
        ax.hist(df[c].dropna(), bins=20)
        ax.set_title(c)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def target_scatter_grid(df: pd.DataFrame, features: list[str], target: str):
    n = len(features)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    for ax, f in zip(axes.flat, features):
        ax.scatter(df[f], df[target], s=10, alpha=0.7)
        ax.set_xlabel(f)
        ax.set_ylabel(target)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig
