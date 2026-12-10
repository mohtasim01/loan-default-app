"""Shared data-handling functions for the research scripts (paper protocol + leakage audit)."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
DATA = ROOT / "data" / "Loan_Default.csv"
TARGET = "Status"
SEED = 42

# Columns the BASE PAPER drops (identifier, single year, heavily-missing, constant)
PAPER_DROP = ["ID", "year", "rate_of_interest", "Interest_rate_spread", "Upfront_charges",
              "construction_type", "Secured_by", "Security_Type"]
IQR_COLUMNS = ["property_value", "income", "LTV", "dtir1"]


def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA)


def leakage_audit(df: pd.DataFrame, min_rows: int = 100, purity: float = 0.99) -> pd.DataFrame:
    """
    NOVELTY C1 - automated leakage audit.
    For every column we look at (a) its 'missing' group and (b) each category value.
    Any group with >= min_rows rows whose default rate is >= purity (or <= 1-purity)
    'determines the label by itself' -> a label-leakage / data-artefact candidate.
    """
    y = df[TARGET]
    rows = []
    for col in df.columns.drop([TARGET, "ID"]):
        missing = df[col].isna()
        if missing.sum() >= min_rows:
            rows.append((col, "<missing>", int(missing.sum()), float(y[missing].mean())))
        if df[col].dtype == object or df[col].nunique() < 15:
            for value, group in df.groupby(col)[TARGET]:
                if len(group) >= min_rows:
                    rows.append((col, str(value), len(group), float(group.mean())))
    table = pd.DataFrame(rows, columns=["feature", "group", "rows", "default_rate"])
    table["flagged"] = (table.default_rate >= purity) | (table.default_rate <= 1 - purity)
    return table.sort_values("default_rate", ascending=False).reset_index(drop=True)


def artefact_mask(df: pd.DataFrame) -> pd.Series:
    """Rows inside the label-determining artefact block that the base paper kept."""
    return (df["credit_type"] == "EQUI") | df["LTV"].isna() | df["property_value"].isna()


def paper_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Exactly the base paper's cleaning: drop columns, impute, IQR outlier removal."""
    df = df.drop(columns=PAPER_DROP).copy()
    features = df.drop(columns=[TARGET])
    num = features.select_dtypes(include="number").columns.tolist()
    cat = [c for c in features.columns if c not in num]
    for c in cat:
        df[c] = df[c].fillna(df[c].mode()[0])
    for c in num:
        df[c] = df[c].fillna(df[c].median())
    for c in IQR_COLUMNS:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        df = df[(df[c] >= q1 - 1.5 * iqr) & (df[c] <= q3 + 1.5 * iqr)]
    return df.reset_index(drop=True), num, cat


def label_encode(df: pd.DataFrame, cat: list[str]) -> pd.DataFrame:
    from sklearn.preprocessing import LabelEncoder
    out = df.copy()
    for c in cat:
        out[c] = LabelEncoder().fit_transform(out[c].astype(str))
    return out


def records(df: pd.DataFrame, columns: list[str]) -> list[dict]:
    """DataFrame -> list of plain dicts (NaN -> None), the format the API receives."""
    sub = df[columns].astype(object).where(df[columns].notna(), None)
    return sub.to_dict("records")
