"""
Flask REST API - Loan Default Risk Checker v2 (leakage-aware, cost-sensitive, explainable).

Endpoints
  GET  /health      server + model status
  GET  /schema      the 25 input fields (from the model card)
  GET  /model-info  metrics, thresholds and notes of both models (for the UI)
  POST /predict     prediction of OUR model + per-feature explanation (TreeSHAP)
                    + the paper-style baseline's prediction for comparison
Runtime needs only: flask, numpy, xgboost  (no pandas / scikit-learn at serving time).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import xgboost as xgb
from flask import Flask, jsonify, request

from preprocess import TabularEncoder, aggregate_contributions

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"
CARD = json.loads((MODEL_DIR / "model_card.json").read_text(encoding="utf-8"))
INPUTS: list[str] = CARD["inputs"]
SCHEMA = json.loads((BASE.parent / "docs" / "feature_schema.json").read_text(encoding="utf-8")) \
    if (BASE.parent / "docs" / "feature_schema.json").exists() else []
LABELS = {f["name"]: f["label"] for f in SCHEMA}
NUMERIC_INPUTS = {f["name"] for f in SCHEMA if f["kind"] == "number"}
ALLOWED = {f["name"]: {o["value"] for o in f["options"]} for f in SCHEMA if f["kind"] == "category"}


class ServedModel:
    """One XGBoost model + its encoder + decision threshold, loaded from JSON."""

    def __init__(self, key: str, info: dict):
        self.key = key
        self.info = info
        self.encoder = TabularEncoder.from_dict(info["encoder"])
        self.threshold = float(info["threshold"])
        self.booster = xgb.Booster()
        self.booster.load_model(str(MODEL_DIR / info["file"]))

    def predict(self, payload: dict, explain: bool = False) -> dict:
        X = self.encoder.transform([payload])
        dm = xgb.DMatrix(X, feature_names=None)
        prob = float(self.booster.predict(dm)[0])
        result = {"default_probability": round(prob, 4), "threshold": self.threshold,
                  "prediction": int(prob >= self.threshold),
                  "version": self.info["version"], "title": self.info["title"]}
        if explain:
            contribs = self.booster.predict(dm, pred_contribs=True)[0]
            per_feature = aggregate_contributions(contribs, self.encoder.groups)
            top = sorted(per_feature.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
            result["explanation"] = [
                {"feature": name, "label": LABELS.get(name, name), "value": payload.get(name),
                 "impact": round(value, 4),
                 "direction": "increases risk" if value > 0 else "decreases risk"}
                for name, value in top]
            result["ignored_inputs"] = [c for c in INPUTS if c not in self.encoder.inputs]
        return result


MODELS = {key: ServedModel(key, info) for key, info in CARD["models"].items()}
OURS, BASELINE = MODELS["leakage_aware"], MODELS["paper_baseline"]

app = Flask(__name__)


@app.after_request
def allow_local_frontends(response):
    # lets the GitHub Pages / localhost frontend call a locally running API (development use)
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


def risk_band(prob: float, threshold: float) -> str:
    if prob >= max(0.5, threshold * 2):
        return "High"
    if prob >= threshold:
        return "Elevated"
    return "Low"


def validate(data) -> tuple[dict | None, tuple | None]:
    if not isinstance(data, dict):
        return None, (jsonify(error="Expected a JSON object"), 400)
    missing = [f for f in INPUTS if f not in data]
    extra = [f for f in data if f not in INPUTS]
    if missing or extra:
        return None, (jsonify(error="Input schema mismatch", missing=missing, extra=extra), 400)
    clean, problems = {}, []
    for name in INPUTS:
        value = data[name]
        if name in NUMERIC_INPUTS:
            try:
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError
            except (TypeError, ValueError):
                problems.append(f"{name}: must be a number")
                continue
        else:
            value = str(value)
            if name in ALLOWED and value not in ALLOWED[name]:
                problems.append(f"{name}: '{value}' is not an allowed option")
                continue
        clean[name] = value
    if problems:
        return None, (jsonify(error="Invalid input", detail=problems), 400)
    return clean, None


@app.get("/health")
def health():
    return jsonify(status="ok", features=len(INPUTS),
                   models={k: m.info["version"] for k, m in MODELS.items()},
                   threshold=OURS.threshold)


@app.get("/schema")
def schema():
    return jsonify(SCHEMA)


@app.get("/model-info")
def model_info():
    return jsonify({k: {"title": m.info["title"], "version": m.info["version"],
                        "threshold": m.threshold, "test_metrics": m.info["test_metrics"],
                        "training_rows": m.info["training_rows"], "notes": m.info["notes"]}
                    for k, m in MODELS.items()} | {"cost_assumption": CARD["cost_assumption"]})


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return ("", 204)
    payload, error = validate(request.get_json(silent=True))
    if error:
        return error
    try:
        ours = OURS.predict(payload, explain=True)
        base = BASELINE.predict(payload)
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify(error="Prediction processing failed"), 500
    label = "Likely to default" if ours["prediction"] else "Will repay"
    return jsonify(
        prediction=ours["prediction"], label=label,
        default_probability=ours["default_probability"], threshold=ours["threshold"],
        risk_band=risk_band(ours["default_probability"], ours["threshold"]),
        explanation=ours["explanation"], ignored_inputs=ours["ignored_inputs"],
        model_version=ours["version"],
        baseline={"default_probability": base["default_probability"],
                  "prediction": base["prediction"], "threshold": base["threshold"],
                  "label": "Likely to default" if base["prediction"] else "Will repay",
                  "title": base["title"]},
        task="classification",
        disclaimer="Research/teaching prototype only - not a real credit decision.")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
