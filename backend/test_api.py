"""Stage 7: call the RUNNING Flask server (Terminal 1) with the sample payload."""
from pathlib import Path
import json

import requests

BASE = Path(__file__).resolve().parent
payload = json.loads((BASE / "test_payload.json").read_text(encoding="utf-8"))

with requests.Session() as session:
    session.trust_env = False          # ignore system proxy for localhost
    response = session.post("http://127.0.0.1:5000/predict", json=payload, timeout=60)

print("HTTP Status:", response.status_code)
print(json.dumps(response.json(), indent=2))
response.raise_for_status()
print("PASS: API request")
