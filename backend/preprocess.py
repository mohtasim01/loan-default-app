"""
Shared preprocessing + explanation helpers (used by BOTH training and the Flask API).

Why a hand-written encoder instead of a pickled scikit-learn Pipeline?
  * Portability : the model is saved as XGBoost JSON + this encoder as JSON, so the API
                  does not depend on the exact scikit-learn / pandas version that trained it
                  (pickles break across library versions).
  * Lightweight : the API only needs numpy + xgboost + flask (no pandas at serving time).
  * No train/serve skew : the SAME transform() code turns rows into numbers during
                  training and during prediction.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and value.strip() == ""


class TabularEncoder:
    """Median-imputes numeric columns and one-hot encodes categorical columns."""

    def __init__(self, numeric: list[str], categorical: list[str]):
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.medians: dict[str, float] = {}
        self.modes: dict[str, str] = {}
        self.categories: dict[str, list[str]] = {}

    # ---------------------------------------------------------------- fit
    def fit(self, rows: list[dict]) -> "TabularEncoder":
        for col in self.numeric:
            values = [float(r[col]) for r in rows if not _is_missing(r.get(col))]
            self.medians[col] = float(np.median(values))
        for col in self.categorical:
            values = [str(r[col]) for r in rows if not _is_missing(r.get(col))]
            uniques, counts = np.unique(values, return_counts=True)
            self.categories[col] = [str(u) for u in uniques]
            self.modes[col] = str(uniques[int(np.argmax(counts))])
        return self

    # ----------------------------------------------------------- columns
    @property
    def feature_names(self) -> list[str]:
        names = list(self.numeric)
        for col in self.categorical:
            names += [f"{col}={cat}" for cat in self.categories[col]]
        return names

    @property
    def groups(self) -> list[str]:
        """Original feature that each encoded column belongs to."""
        groups = list(self.numeric)
        for col in self.categorical:
            groups += [col] * len(self.categories[col])
        return groups

    @property
    def inputs(self) -> list[str]:
        return self.numeric + self.categorical

    # ------------------------------------------------------- transform
    def transform(self, rows: Iterable[dict]) -> np.ndarray:
        rows = list(rows)
        out = np.zeros((len(rows), len(self.feature_names)), dtype=np.float32)
        for i, row in enumerate(rows):
            j = 0
            for col in self.numeric:
                value = row.get(col)
                out[i, j] = self.medians[col] if _is_missing(value) else float(value)
                j += 1
            for col in self.categorical:
                cats = self.categories[col]
                value = row.get(col)
                value = self.modes[col] if _is_missing(value) else str(value)
                if value in cats:                       # unknown category -> all zeros
                    out[i, j + cats.index(value)] = 1.0
                j += len(cats)
        return out

    # ------------------------------------------------------ save / load
    def to_dict(self) -> dict:
        return {"numeric": self.numeric, "categorical": self.categorical,
                "medians": self.medians, "modes": self.modes,
                "categories": self.categories}

    @classmethod
    def from_dict(cls, data: dict) -> "TabularEncoder":
        enc = cls(data["numeric"], data["categorical"])
        enc.medians = {k: float(v) for k, v in data["medians"].items()}
        enc.modes = dict(data["modes"])
        enc.categories = {k: list(v) for k, v in data["categories"].items()}
        return enc


def aggregate_contributions(contribs: np.ndarray, groups: list[str]) -> dict[str, float]:
    """
    XGBoost TreeSHAP returns one contribution per ENCODED column (+ a bias term at the end).
    One-hot columns of the same original feature are summed back together so that each
    original feature (e.g. 'occupancy_type') gets ONE explanation value (in log-odds).
    """
    totals: dict[str, float] = {}
    for value, group in zip(contribs[:-1], groups):
        totals[group] = totals.get(group, 0.0) + float(value)
    return totals
