"""Portable smoke test for CI - checks that the key project files exist."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_source_files_exist():
    for path in ["backend/app.py", "backend/preprocess.py", "backend/models/model_card.json",
                 "backend/models/leakage_aware_xgb.json", "backend/models/paper_baseline_xgb.json",
                 "frontend/package.json", "notebooks/novelty_experiments.py", "README.md"]:
        assert (ROOT / path).exists(), path
