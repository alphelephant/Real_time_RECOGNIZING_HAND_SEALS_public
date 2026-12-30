# Tests the demo setup: landmark sources, default models / rules (config/app.yaml), and the checks
# that a model and a rules file match the tracker.
import numpy as np
import pytest
import yaml

import app_config
from classifier import landmarks_from_info
from config import LANDMARK_SOURCES, ROOT, landmark_source
from schema import HandPose


def test_landmark_source_goes_by_folder_name():
    assert landmark_source("data/landmarks") == "mediapipe"
    assert landmark_source(ROOT / "data" / "landmarks_wilor") == "wilor"
    assert landmark_source("landmarks_wilor") == "wilor"
    assert landmark_source("data/something_else") is None


def test_model_landmarks_from_saved_info():
    assert landmarks_from_info({"landmarks": "wilor"}) == "wilor"
    assert landmarks_from_info({"landmarks_dir": "landmarks_wilor"}) == "wilor"
    assert landmarks_from_info({"landmarks_dir": "landmarks"}) == "mediapipe"
    assert landmarks_from_info({"landmarks_dir": "elsewhere"}) is None
    assert landmarks_from_info({}) == "mediapipe"          # saved before WiLoR: MediaPipe only


def test_matching_model_passes_and_mismatch_stops():
    assert app_config.check_model_landmarks("wilor", "wilor") is None
    with pytest.raises(SystemExit):
        app_config.check_model_landmarks("mediapipe", "wilor")
    assert "--force" in app_config.check_model_landmarks("mediapipe", "wilor", force=True)
    assert app_config.check_model_landmarks(None, "wilor").startswith("warning")


def test_app_yaml_defaults_exist_and_match_their_tracker():
    cfg = app_config.load_app_config()
    assert set(cfg["models"]) <= set(LANDMARK_SOURCES)
    for tracker, kinds in cfg["models"].items():
        for kind in kinds:
            path = app_config.default_model(cfg, tracker, kind)
            assert path.exists(), path
            if kind == "cnn":
                import torch
                info = torch.load(path, map_location="cpu", weights_only=True).get("extra", {})
                assert landmarks_from_info(info) == tracker, path
    with pytest.raises(SystemExit):
        app_config.default_model(cfg, "wilor", "no_such_kind")


def _rules(tmp_path, meta):
    p = tmp_path / "rules.yaml"
    p.write_text(yaml.safe_dump({"meta": meta, "rules": {}}), encoding="utf-8")
    return p


def test_rules_file_source(tmp_path):
    assert app_config.rules_landmarks(_rules(tmp_path, {"persons": ["p01"]})) == "mediapipe"
    assert app_config.rules_landmarks(_rules(tmp_path, {"landmarks": "wilor"})) == "wilor"
    assert app_config.rules_landmarks(_rules(tmp_path, {"landmarks_dir": "data/landmarks_wilor"})) == "wilor"


def test_pick_rules_turns_the_verifier_off_instead_of_failing(tmp_path):
    p = _rules(tmp_path, {})                               # MediaPipe rules
    assert app_config.pick_rules(p, "mediapipe") == (p, None)
    path, note = app_config.pick_rules(p, "wilor")
    assert path is None and "mediapipe" in note
    path, note = app_config.pick_rules(tmp_path / "missing.yaml", "wilor")
    assert path is None and "no rules file" in note
    assert app_config.pick_rules(None, "wilor") == (None, None)


def test_hands_px_scales_and_marks_missing_hands():
    from app import hands_px
    hand = np.full((21, 3), 0.5)
    out = hands_px(HandPose(t_ms=0, right=hand), (640, 480))
    assert out.shape == (2, 21, 3)
    assert np.isnan(out[0]).all()
    assert np.allclose(out[1, 0], [320, 240, 320])


def test_app_yaml_rules_exist_and_match_their_tracker():
    cfg = app_config.load_app_config()
    for tracker in cfg["rules"]:
        path = app_config.default_rules(cfg, tracker)
        assert path.exists(), path
        assert app_config.pick_rules(path, tracker) == (path, None)
