"""
Research guard-rails (novelty): these tests FAIL if the leakage ever comes back.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app import app, MODELS  # noqa: E402

SAMPLES = json.loads((ROOT / "backend/sample_payloads.json").read_text(encoding="utf-8"))
LEAKY_COLUMNS = {"rate_of_interest", "Interest_rate_spread", "Upfront_charges"}


def test_leaky_columns_are_never_used():
    for model in MODELS.values():
        assert not LEAKY_COLUMNS & set(model.encoder.inputs)


def test_our_model_does_not_use_credit_bureau():
    assert "credit_type" not in MODELS["leakage_aware"].encoder.inputs


def test_bureau_artefact_changes_baseline_but_not_our_model():
    client = app.test_client()
    normal = client.post("/predict", json=SAMPLES["low_risk"]).get_json()
    equi = client.post("/predict", json=SAMPLES["bureau_demo"]).get_json()
    # our model: identical answer whatever the bureau name is
    assert normal["default_probability"] == equi["default_probability"]
    # paper-style model: the bureau name alone flips it to 'default' (the leakage)
    assert equi["baseline"]["default_probability"] > 0.9 > normal["baseline"]["default_probability"]


def test_threshold_is_cost_tuned():
    assert MODELS["leakage_aware"].threshold < 0.5
    assert MODELS["paper_baseline"].threshold == 0.5
