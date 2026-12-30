# Tests the SealClassifier interface with the 1D-CNN implementation.
import numpy as np
import pytest

from classifier import CLASSIFIERS, load_classifier
from config import MODELS_DIR
from schema import HandPose

MODEL = MODELS_DIR / "cnn_w500_sidelone.pt"


def _hand():
    h = np.zeros((21, 3))
    h[:, 0] = np.linspace(0.40, 0.48, 21)
    h[:, 1] = np.linspace(0.60, 0.45, 21)
    return h


@pytest.mark.skipif(not MODEL.exists(), reason="no trained model")
def test_cnn_classifier_follows_the_interface():
    clf = load_classifier("cnn", MODEL)
    assert clf.predict_proba(HandPose(t_ms=0), (640, 480)) is None          # no hands
    p = clf.predict_proba(HandPose(t_ms=33, left=_hand(), right=_hand() + [0.08, 0, 0]), (640, 480))
    assert p.shape == (len(clf.classes),) and abs(p.sum() - 1) < 1e-4
    assert clf.landmarks == "mediapipe"
    clf.reset()


WILOR_MODEL = MODELS_DIR / "cnn_w500_wilor.pt"


@pytest.mark.skipif(not WILOR_MODEL.exists(), reason="no trained model")
def test_wilor_model_says_so():
    assert load_classifier("cnn", WILOR_MODEL).landmarks == "wilor"


def test_unknown_kind_is_refused():
    assert "cnn" in CLASSIFIERS
    with pytest.raises(SystemExit):
        load_classifier("nope", MODEL)
