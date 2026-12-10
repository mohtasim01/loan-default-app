"""Stage 5: turn data/sample_inputs.csv (one row) into backend/test_payload.json (no pandas)."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parent.parent
card = json.loads((ROOT / "backend/models/model_card.json").read_text(encoding="utf-8"))
schema = json.loads((ROOT / "docs/feature_schema.json").read_text(encoding="utf-8"))
numeric = {f["name"] for f in schema if f["kind"] == "number"}

with (ROOT / "data/sample_inputs.csv").open(encoding="utf-8") as f:
    row = next(csv.DictReader(f))
missing = [c for c in card["inputs"] if c not in row]
if missing:
    raise ValueError(f"Sample CSV missing columns: {missing}")

payload = {c: (float(row[c]) if c in numeric else row[c]) for c in card["inputs"]}
out = ROOT / "backend/test_payload.json"
out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"Created {out} with {len(payload)} features")
