# Global settings: class list, data paths, config file loading, and feature version.
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
LANDMARKS_DIR = DATA_DIR / "landmarks"
LABELS_DIR = DATA_DIR / "labels"
MODELS_DIR = ROOT / "models"
HAND_LANDMARKER_PATH = MODELS_DIR / "hand_landmarker.task"

# Hand landmark sources: the live tracker (app.py --tracker) and the data a model is trained on
# must be the same one, since their coordinates differ (e.g. WiLoR's z is ~1.4x MediaPipe's).
LANDMARK_SOURCES = {
    "mediapipe": DATA_DIR / "landmarks",          # recorded by collect.py
    "wilor": DATA_DIR / "landmarks_wilor",        # made by extract_wilor.py
}


def landmark_source(landmarks_dir: str | Path) -> str | None:
    """Name of the landmark source a data folder holds ("mediapipe", "wilor"), None if unknown.
    Goes by the folder name, so "data/landmarks_wilor" and "landmarks_wilor" both work."""
    name = Path(landmarks_dir).name
    for source, d in LANDMARK_SOURCES.items():
        if d.name == name:
            return source
    return None

# The 12 seals, in zodiac order (子 丑 寅 卯 辰 巳 午 未 申 酉 戌 亥).
SEALS = [
    "rat", "ox", "tiger", "hare", "dragon", "snake",
    "horse", "ram", "monkey", "bird", "dog", "boar",
]
# Chinese names (earthly branches) for on-screen text.
SEAL_ZH = dict(zip(SEALS, "子丑寅卯辰巳午未申酉戌亥"))
NO_SEAL = "no_seal"
TRANSITION = "transition"
# Frames outside the gesture: hands not in view yet / any more, or reaching for the keyboard.
NOTHING = f"{NO_SEAL}:nothing"
# Non-seal gestures that still get a class of their own. Label files store them as "no_seal:<name>".
GESTURES = ["ya", "good"]
# The classifier's output classes; dataset.py's y is an index into this list.
CLASSES = SEALS + GESTURES + [NO_SEAL, TRANSITION]

# Bump whenever features.normalize() changes; saved with every trained model.
FEATURE_VERSION = 1


def load_yaml(name: str) -> dict:
    """Load config/<name> as a dict (empty dict if the file has no content)."""
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
