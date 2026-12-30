# Pytest setup: make the modules in src/ importable from the tests, and score with the settings the
# tests were written for (tests/score_config.yaml), not config/score.yaml, which is there to be tuned.
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
os.environ["SCORE_CONFIG"] = str(HERE / "score_config.yaml")
