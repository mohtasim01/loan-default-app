"""Stage 5: run both saved models directly (no Flask) on the sample payload."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from app import MODELS  # loads model_card.json + both XGBoost JSON models  # noqa: E402

payload = json.loads((ROOT / "backend/test_payload.json").read_text(encoding="utf-8"))
for key, model in MODELS.items():
    result = model.predict(payload, explain=(key == "leakage_aware"))
    print(f"{key:15s} probability={result['default_probability']:.4f} "
          f"threshold={result['threshold']} prediction={result['prediction']}")
    for item in result.get("explanation", []):
        print(f"   {item['label']:28s} {item['direction']:15s} ({item['impact']:+.3f})")
print("PASS: local inference")
