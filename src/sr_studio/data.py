"""Loading and checking an uploaded dataset."""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class DataCheck:
    rows: int
    columns: int
    numeric_columns: list[str]
    non_numeric_columns: list[str]
    columns_with_missing: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.numeric_columns) >= 2 and not self.columns_with_missing


def load_table(name: str, content: bytes) -> pd.DataFrame:
    """Read a CSV or Excel file from raw bytes."""
    lower = name.lower()
    buffer = io.BytesIO(content)
    if lower.endswith(".csv"):
        return pd.read_csv(buffer)
    if lower.endswith((".xlsx", ".xlsm")):
        return pd.read_excel(buffer, engine="openpyxl")
    if lower.endswith(".xls"):
        return pd.read_excel(buffer, engine="xlrd")
    raise ValueError("Please upload a .csv, .xlsx or .xls file.")


def check_table(df: pd.DataFrame) -> DataCheck:
    """Summarize whether a table is clean enough for symbolic regression."""
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    non_numeric = [c for c in df.columns if c not in numeric]
    missing = {str(c): int(n) for c, n in df.isna().sum().items() if n > 0}
    warnings = []
    if len(df) < 20:
        warnings.append("Fewer than 20 rows: the held-out test set will be very small.")
    if len(numeric) < 2:
        warnings.append("Need at least two numeric columns (one target, one predictor).")
    if non_numeric:
        warnings.append(
            "Non-numeric columns can't be used as predictors and will be hidden: "
            + ", ".join(map(str, non_numeric))
        )
    if missing:
        warnings.append("Some columns have missing values. Clean or drop them before training.")
    for c in numeric:
        if df[c].nunique(dropna=True) <= 1:
            warnings.append(f"Column '{c}' is constant and adds nothing to the search.")
    return DataCheck(
        rows=len(df),
        columns=df.shape[1],
        numeric_columns=[str(c) for c in numeric],
        non_numeric_columns=[str(c) for c in non_numeric],
        columns_with_missing=missing,
        warnings=warnings,
    )
