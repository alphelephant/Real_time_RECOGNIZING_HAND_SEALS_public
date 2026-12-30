# SealClassifier interface (classes, landmarks, reset, predict_proba) and its implementations.
"""
Everything after the classifier (tracker.py, jutsu.py, app.py) only sees this interface, so any
model can drive the demo. A classifier takes one frame at a time, in time order:

    classes                          its output classes (names as in config.CLASSES; may be
                                     fewer or ordered differently, the tracker goes by name)
    landmarks                        the landmark source it was trained on ("mediapipe" or
                                     "wilor", see config.LANDMARK_SOURCES; None = unknown).
                                     app.py refuses a model whose source differs from --tracker
    reset()                          forget the past (new person / restart)
    predict_proba(pose, image_size)  (len(classes),) probabilities for this frame, or None
                                     when there is nothing to classify (e.g. no hands). Called
                                     for EVERY frame, with or without hands, so models with a
                                     time window can keep their buffer complete.

Adding a model (e.g. an MLP):
1. Input: features.normalize(pose, image_size), the same (FEATURE_DIM,) vector the CNN gets.
   Return None when pose.num_hands == 0 (the demo treats that as no seal).
2. Train on dataset.load_sequences(landmarks_dir=...) / flatten_sequences(): the same frames and
   ignore mask the CNN is scored on, so leave-one-person-out scores can be compared directly.
3. Save, next to the weights: the class names, config.FEATURE_VERSION, and the landmark source
   (config.landmark_source(landmarks_dir)), like cnn.save_model() does.
4. Write a class with the members above, add it to CLASSIFIERS, and add its default model file
   to config/app.yaml (models: <tracker>: <kind>: ...). Then: python src/app.py --kind mlp
"""
from pathlib import Path
from typing import Protocol

import numpy as np

from config import landmark_source
from schema import HandPose


class SealClassifier(Protocol):
    classes: list[str]
    landmarks: str | None

    def reset(self) -> None: ...

    def predict_proba(self, pose: HandPose, image_size: tuple[int, int]) -> np.ndarray | None: ...


def landmarks_from_info(info: dict) -> str | None:
    """Landmark source of a saved model, from what it stored next to its weights.

    Models saved before WiLoR (2026-12-11) store nothing about it: they were all trained on
    data/landmarks (MediaPipe), the only data there was."""
    if "landmarks" in info:
        return info["landmarks"]
    if "landmarks_dir" in info:
        return landmark_source(info["landmarks_dir"])
    return "mediapipe"


class CNNClassifier:
    """1D-CNN over a time window (cnn.py). Frames without hands still go into the window
    (the model was trained that way) but return None."""

    def __init__(self, path: Path):
        from cnn import load_stream                 # torch only when this model is used
        from config import CLASSES
        self.stream = load_stream(path)
        self.classes = list(CLASSES)                # load_stream checks the file has these
        self.landmarks = landmarks_from_info(self.stream.info)

    def reset(self) -> None:
        self.stream.reset()

    def predict_proba(self, pose: HandPose, image_size: tuple[int, int]) -> np.ndarray | None:
        import features
        x = features.normalize(pose, image_size)
        if pose.num_hands == 0:
            self.stream.push(x, pose.t_ms)
            return None
        return self.stream.predict_proba(x, pose.t_ms)


CLASSIFIERS = {
    "cnn": CNNClassifier,
}


def load_classifier(kind: str, path: Path) -> SealClassifier:
    if kind not in CLASSIFIERS:
        raise SystemExit(f"Unknown classifier kind {kind!r}; known: {', '.join(CLASSIFIERS)}")
    return CLASSIFIERS[kind](Path(path))
