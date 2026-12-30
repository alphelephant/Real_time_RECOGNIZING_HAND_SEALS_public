# Landmark preprocessing: normalize() for the classifier, motion() for the tracker, augment() for training.
"""
All functions take raw image landmarks as saved by collect.py / returned by HandTracker:
(..., 21, 3), x and y in [0, 1] of image width / height, not mirrored, NaN or None = no hand.

Feature vector of one frame (FEATURE_DIM values):
    [0:60]     hand slot 0: points 1..20 relative to the wrist, in palm lengths
    [60:120]   hand slot 1: same
    [120:123]  slot 1 wrist minus slot 0 wrist (dx, dy) and its length, in mean palm lengths
    [123:125]  slot 0 present, slot 1 present
Slots: with two hands, slot 0 = MediaPipe "Left", slot 1 = "Right". With one hand it always
goes to slot 0, because the left / right label of a single overlapping hand is not stable
(the same seal comes out "Left" for one person and "Right" for another).
Missing values are 0.

Bump config.FEATURE_VERSION whenever this layout or any computation in normalize() changes.
"""
import numpy as np

import labels as lb
from schema import HandPose

WRIST, MIDDLE_BASE = 0, 9
HAND_DIM = 20 * 3
FEATURE_DIM = 2 * HAND_DIM + 3 + 2


def normalize_batch(left: np.ndarray, right: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """(N, 21, 3) left and right landmarks -> (N, FEATURE_DIM) float32.

    The result does not depend on where the hands are in the image or how large they appear.
    Orientation and the two hands' relative position are kept.
    """
    w, h = image_size
    # Pixels, so both axes share one unit. MediaPipe's z has roughly the same scale as x.
    hands = np.stack([left, right], axis=1).astype(np.float64) * np.array([w, h, w], dtype=np.float64)
    n = len(hands)
    present = ~np.isnan(hands).any(axis=(2, 3))                  # (N, 2)

    only_right = ~present[:, 0] & present[:, 1]
    hands[only_right] = hands[only_right][:, ::-1]
    present[only_right] = (True, False)

    wrist = hands[:, :, WRIST]                                   # (N, 2, 3)
    palm = np.linalg.norm(hands[:, :, MIDDLE_BASE] - wrist, axis=2)
    palm = np.where(palm > 1e-6, palm, np.nan)

    shape = (hands[:, :, 1:] - wrist[:, :, None]) / palm[:, :, None, None]

    mean_palm = palm.mean(axis=1)                                # NaN unless both hands are there
    offset = (wrist[:, 1, :2] - wrist[:, 0, :2]) / mean_palm[:, None]   # z is per-hand: xy only
    relation = np.column_stack([offset, np.linalg.norm(offset, axis=1)])

    out = np.concatenate([shape.reshape(n, 2 * HAND_DIM), relation, present], axis=1)
    return np.nan_to_num(out, nan=0.0).astype(np.float32)


def normalize(pose: HandPose, image_size: tuple[int, int]) -> np.ndarray:
    """One frame (real-time use) -> (FEATURE_DIM,) float32. Same computation as normalize_batch."""
    missing = np.full((21, 3), np.nan)
    left = missing if pose.left is None else pose.left
    right = missing if pose.right is None else pose.right
    return normalize_batch(left[None], right[None], image_size)[0]


def motion(
    t_ms: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    image_size: tuple[int, int],
    lag_ms: int = 150,
) -> np.ndarray:
    """Per-frame hand speed in palm lengths per second, (N,), NaN where unknown.

    Same measure as the one used to cut recordings (labels.hand_motion). Not smoothed, and
    each value only uses the current and earlier frames, so it also works in real time.
    """
    return lb.hand_motion(t_ms, left, right, image_size, lag_ms)


def augment(
    left: np.ndarray,
    right: np.ndarray,
    image_size: tuple[int, int],
    rng: np.random.Generator,
    max_rotate_deg: float = 15.0,
    max_stretch: float = 0.1,
    jitter: float = 0.02,
    drop_hand_prob: float = 0.1,
    per_take: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly changed copies of (N, 21, 3) landmarks, for training data only.

    Per frame: rotate both hands together in the image plane, stretch horizontally (a rough
    stand-in for viewing angle), add noise to every point (std = jitter * palm length), and
    sometimes remove one of two visible hands. No mirroring: many seals are not symmetric.
    Shifting and uniform scaling are left out because normalize() cancels them.

    per_take=True draws one rotation angle and one stretch for all N frames, for models that
    read frame sequences: a different angle in every frame would add shaking that never
    happens. Noise and dropping a hand stay per frame either way.
    """
    w, h = image_size
    unit = np.array([w, h, w], dtype=np.float64)
    hands = np.stack([left, right], axis=1).astype(np.float64) * unit       # (N, 2, 21, 3)
    n = len(hands)

    palm = np.linalg.norm(hands[:, :, MIDDLE_BASE] - hands[:, :, WRIST], axis=2)   # (N, 2), NaN = no hand
    hands += rng.standard_normal(hands.shape) * (jitter * palm)[:, :, None, None]

    # Rotate and stretch about the mean wrist position, so the hands keep their relation.
    wrists = hands[:, :, WRIST]
    seen = ~np.isnan(wrists)
    center = np.where(seen, wrists, 0).sum(axis=1) / np.maximum(seen.sum(axis=1), 1)   # (N, 3)
    draws = 1 if per_take else n
    angle = np.broadcast_to(np.deg2rad(rng.uniform(-max_rotate_deg, max_rotate_deg, draws)), n)
    stretch = np.broadcast_to(rng.uniform(1 - max_stretch, 1 + max_stretch, draws), n)
    d = hands - center[:, None, None]
    cos, sin = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
    x = d[..., 0] * cos - d[..., 1] * sin
    y = d[..., 0] * sin + d[..., 1] * cos
    d[..., 0], d[..., 1] = x * stretch[:, None, None], y
    hands = d + center[:, None, None]

    both = ~np.isnan(hands[:, :, WRIST, 0]).any(axis=1)
    drop = np.flatnonzero(both & (rng.random(n) < drop_hand_prob))
    hands[drop, rng.integers(0, 2, len(drop))] = np.nan

    hands = (hands / unit).astype(np.float32)
    return hands[:, 0], hands[:, 1]
