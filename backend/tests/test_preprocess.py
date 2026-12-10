"""Unit tests for the shared encoder (train/serve consistency)."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess import TabularEncoder, aggregate_contributions  # noqa: E402

ROWS = [{"income": 100, "region": "N"}, {"income": None, "region": "S"},
        {"income": 300, "region": "N"}]


def test_fit_transform_and_roundtrip():
    enc = TabularEncoder(["income"], ["region"]).fit(ROWS)
    X = enc.transform(ROWS)
    assert enc.feature_names == ["income", "region=N", "region=S"]
    assert X[1, 0] == 200.0                      # missing -> median
    assert X[0].tolist() == [100.0, 1.0, 0.0]
    again = TabularEncoder.from_dict(enc.to_dict())
    assert np.array_equal(again.transform(ROWS), X)


def test_unknown_category_is_all_zero():
    enc = TabularEncoder(["income"], ["region"]).fit(ROWS)
    assert enc.transform([{"income": 1, "region": "X"}])[0, 1:].sum() == 0


def test_contributions_are_grouped_per_feature():
    enc = TabularEncoder(["income"], ["region"]).fit(ROWS)
    totals = aggregate_contributions(np.array([0.5, 0.2, 0.3, 9.9]), enc.groups)
    assert totals == {"income": 0.5, "region": 0.5}
