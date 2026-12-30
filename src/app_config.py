# Live-demo setup shared by app.py and cnn_live.py: default model / rules per tracker, and checks
# that the model and the rules were made from the same landmarks as the tracker.
"""
config/app.yaml lists, for each tracker ("mediapipe", "wilor"), the default model file of each
classifier kind and the verifier rules file. A model or rules file made from other landmarks
than the tracker's gives quietly worse results instead of an error, hence the checks here.
"""
from pathlib import Path

import yaml

from config import LANDMARK_SOURCES, ROOT, landmark_source, load_yaml

TRACKERS = list(LANDMARK_SOURCES)


def shown(path: Path | str | None) -> str:
    """Path for messages: relative to the repo root when inside it."""
    if path is None:
        return "off"
    p = Path(path).resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(path)


def load_app_config() -> dict:
    return load_yaml("app.yaml")


def default_model(cfg: dict, tracker: str, kind: str) -> Path:
    """Model file for (tracker, kind) from config/app.yaml."""
    models = cfg.get("models", {}).get(tracker, {})
    if kind not in models:
        known = [f"{t}/{k}" for t, ks in cfg.get("models", {}).items() for k in ks]
        raise SystemExit(f"config/app.yaml has no default model for --tracker {tracker} --kind {kind} "
                         f"(it has: {', '.join(known) or 'none'}). Pass --model or add it there.")
    return ROOT / models[kind]


def default_rules(cfg: dict, tracker: str) -> Path | None:
    path = cfg.get("rules", {}).get(tracker)
    return ROOT / path if path else None


def check_model_landmarks(model_landmarks: str | None, tracker: str, force: bool = False) -> str | None:
    """Raise SystemExit when the model was trained on other landmarks than the tracker gives
    (unless force). Returns a warning to print, or None when everything matches."""
    if model_landmarks == tracker:
        return None
    if model_landmarks is None:
        return f"warning: the model does not say which landmarks it was trained on; make sure they are {tracker}'s"
    msg = (f"the model was trained on {model_landmarks} landmarks, but --tracker is {tracker}: "
           f"its predictions would be off without any error")
    if force:
        return f"warning (--force): {msg}"
    raise SystemExit(f"{msg}.\nUse --tracker {model_landmarks}, a model trained on "
                     f"{LANDMARK_SOURCES[tracker].relative_to(ROOT).as_posix()}, or --force.")


def rules_landmarks(path: Path) -> str | None:
    """Landmark source of a rules file (verify.py --save). Files written before WiLoR store
    nothing about it and were chosen from data/landmarks (MediaPipe)."""
    meta = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("meta", {})
    if "landmarks" in meta:
        return meta["landmarks"]
    if "landmarks_dir" in meta:
        return landmark_source(meta["landmarks_dir"])
    return "mediapipe"


def pick_rules(path: Path | None, tracker: str) -> tuple[Path | None, str | None]:
    """(rules file to use or None, message to print). Never stops the demo: the verifier only
    shows hints, so a missing or mismatched rules file just turns it off."""
    if path is None:
        return None, None
    path = Path(path)
    if not path.exists():
        return None, f"verifier off: no rules file {shown(path)} (make it with verify.py --save)"
    source = rules_landmarks(path)
    if source != tracker:
        return None, f"verifier off: {path.name} was made from {source} landmarks, --tracker is {tracker}"
    return path, None
