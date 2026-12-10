"""Automated API tests (pytest) - run locally and in CI."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app import app, INPUTS  # noqa: E402

PAYLOAD = json.loads((ROOT / "backend/test_payload.json").read_text(encoding="utf-8"))
SAMPLES = json.loads((ROOT / "backend/sample_payloads.json").read_text(encoding="utf-8"))


@pytest.fixture()
def client():
    return app.test_client()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.get_json()
    assert body["features"] == len(INPUTS) == 25
    assert set(body["models"]) == {"leakage_aware", "paper_baseline"}


def test_predict_valid(client):
    response = client.post("/predict", json=PAYLOAD)
    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["risk_band"] in ("Low", "Elevated", "High")
    assert 0.0 < body["threshold"] < 1.0
    assert 0.0 <= body["baseline"]["default_probability"] <= 1.0


def test_predict_returns_explanation(client):
    body = client.post("/predict", json=PAYLOAD).get_json()
    assert 1 <= len(body["explanation"]) <= 6
    for item in body["explanation"]:
        assert item["feature"] in INPUTS
        assert item["direction"] in ("increases risk", "decreases risk")


def test_predict_missing_feature(client):
    incomplete = dict(PAYLOAD)
    incomplete.pop(INPUTS[0])
    assert client.post("/predict", json=incomplete).status_code == 400


def test_predict_invalid_json(client):
    response = client.post("/predict", data="not-json", content_type="application/json")
    assert response.status_code == 400


def test_predict_rejects_unknown_option_and_text_number(client):
    assert client.post("/predict", json=dict(PAYLOAD, Region="Mars")).status_code == 400
    assert client.post("/predict", json=dict(PAYLOAD, income="abc")).status_code == 400


def test_schema_and_model_info(client):
    assert len(client.get("/schema").get_json()) == 25
    info = client.get("/model-info").get_json()
    assert "leakage_aware" in info and "paper_baseline" in info
