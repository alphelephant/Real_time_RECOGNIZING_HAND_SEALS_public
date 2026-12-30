# Fill in a hand that disappears into the other one (interlocked seals), from where it was last seen.
"""
For tiger, ram, snake, ... the two hands are seen apart while they come together, then
MediaPipe reports a single "merged" hand. HandImputer keeps the vanished hand at its last
seen shape, moved along with the hand that is still seen, so the model gets two hands again.

Only causal information is used (works in real time). A hand is filled in only if, when it
was last seen, its wrist was within `near` mean palm lengths of the other hand's wrist (it
merged into it, rather than leaving the picture), and only for `max_age_ms`.

MediaPipe's left / right label of a single merged hand flips from frame to frame, so a lone
hand is given to the side (track) whose last seen wrist is nearer, not to its label;
otherwise a hand would be "filled in" with its own copy from one frame earlier.

    imp = HandImputer()
    for each frame:  left, right, filled = imp.step(t_ms, left, right)   # (21, 3) or None

impute_take() does the same for a whole recording (arrays with NaN), see also
load_sequences_imputed(), which builds dataset.Sequence lists like dataset.load_sequences().
"""
import json
from pathlib import Path

import numpy as np

import features
import labels as lb
from config import CLASSES, LABELS_DIR, LANDMARKS_DIR, NO_SEAL, SEALS
from dataset import IGNORE_MARGIN_MS, Sequence, class_index, ignore_mask

WRIST, MIDDLE_BASE = 0, 9
_NS = CLASSES.index(NO_SEAL)
_PRESENT = (features.FEATURE_DIM - 2, features.FEATURE_DIM - 1)


def _palm(h: np.ndarray, unit: np.ndarray) -> float:
    return float(np.linalg.norm((h[MIDDLE_BASE, :2] - h[WRIST, :2]) * unit[:2]))


class HandImputer:
    """Frame-by-frame filling in of a merged hand. Coordinates as from MediaPipe ([0, 1])."""

    def __init__(self, image_size: tuple[int, int], max_age_ms: int = 3000, near: float = 2.5,
                 by_position: bool = True):
        self.unit = np.array([image_size[0], image_size[1], image_size[0]], dtype=np.float64)
        self.max_age_ms, self.near, self.by_position = max_age_ms, near, by_position
        self.reset()

    def reset(self) -> None:
        # per side: (t_ms, hand (21, 3), other hand's wrist at that time or None)
        self._last: list[tuple[int, np.ndarray, np.ndarray | None] | None] = [None, None]

    def _side_of(self, hand: np.ndarray, label_side: int) -> int:
        if not self.by_position:
            return label_side
        seen = [s for s in (0, 1) if self._last[s] is not None]
        if not seen:
            return label_side
        d = [np.linalg.norm((self._last[s][1][WRIST, :2] - hand[WRIST, :2]) * self.unit[:2]) if s in seen
             else np.inf for s in (0, 1)]
        return int(np.argmin(d))

    def step(self, t_ms: int, left: np.ndarray | None, right: np.ndarray | None):
        """One frame -> (left, right, filled (2,) bool). A hand is None when missing."""
        hands = [left, right]
        filled = np.zeros(2, bool)
        if left is not None and right is not None:
            self._last = [(t_ms, left, right[WRIST].copy()), (t_ms, right, left[WRIST].copy())]
            return left, right, filled
        if left is None and right is None:
            return None, None, filled
        label_side = 0 if left is not None else 1
        hand = hands[label_side]
        s = self._side_of(hand, label_side)
        o = 1 - s
        out = [None, None]
        out[s] = hand
        last = self._last[o]
        if last is not None and last[2] is not None and t_ms - last[0] <= self.max_age_ms:
            t0, h_o, anchor = last
            unit_len = (_palm(h_o, self.unit) + _palm(hand, self.unit)) / 2
            gap = np.linalg.norm((h_o[WRIST, :2] - anchor[:2]) * self.unit[:2])
            if unit_len > 0 and gap <= self.near * unit_len:
                out[o] = h_o + (hand[WRIST] - anchor)          # moves along with the seen hand
                filled[o] = True
        # The seen hand's history: its partner is where we just put the other hand (None if
        # it was not filled in). The other side keeps its last real sighting.
        self._last[s] = (t_ms, hand, None if out[o] is None else out[o][WRIST].copy())
        return out[0], out[1], filled


def impute_take(t_ms: np.ndarray, left: np.ndarray, right: np.ndarray, image_size: tuple[int, int],
                **kw) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Whole take: (N, 21, 3) arrays with NaN for missing -> filled arrays and filled (N, 2) bool."""
    imp = HandImputer(image_size, **kw)
    L, R = np.full_like(left, np.nan), np.full_like(right, np.nan)
    filled = np.zeros((len(t_ms), 2), bool)
    for i, t in enumerate(t_ms):
        a = None if np.isnan(left[i, 0, 0]) else left[i]
        b = None if np.isnan(right[i, 0, 0]) else right[i]
        a, b, f = imp.step(int(t), a, b)
        if a is not None:
            L[i] = a
        if b is not None:
            R[i] = b
        filled[i] = f
    return L, R, filled


def _normalize(t, left, right, size, impute: dict | None, flag: bool) -> np.ndarray:
    filled = np.zeros((len(t), 2), bool)
    if impute is not None:
        left, right, filled = impute_take(t, left, right, size, **impute)
    X = features.normalize_batch(left, right, size)
    if flag:
        both = (X[:, _PRESENT[0]] > 0) & (X[:, _PRESENT[1]] > 0)
        for side in (0, 1):                       # with both hands, slot 0 = left, 1 = right
            X[both & filled[:, side], _PRESENT[side]] = 0.5
    return X


def one_hand_only(left: np.ndarray, right: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """The take as if only one hand had been raised: where both are seen, `side` is removed;
    where one is seen (e.g. the merged hand), it stays."""
    left, right = left.copy(), right.copy()
    both = ~np.isnan(left[:, 0, 0]) & ~np.isnan(right[:, 0, 0])
    (left if side == 0 else right)[both] = np.nan
    return left, right


def load_sequences_imputed(landmarks_dir: Path = LANDMARKS_DIR, labels_dir: Path = LABELS_DIR,
                           persons: list[str] | None = None, augment_copies: int = 0, seed: int = 0,
                           margin_ms: int = IGNORE_MARGIN_MS, drop_hand_prob: float = 0.1,
                           impute: dict | None = None, flag: bool = True, lone_whole: int = 0) -> list[Sequence]:
    """Like dataset.load_sequences() (same takes, same augmented copies for the same seed),
    with the hands filled in (impute: HandImputer arguments, None = off), plus
    - lone_whole one-hand-only copies of every seal take (one_hand_only, then augmented and
      filled in like the rest): held frames -> no_seal, other frames not window ends;
      copy = -1, like cnn's lone-hand negatives (training only);
    - one one-hand-only version of every recorded seal take, not augmented, copy = -2:
      only for scoring (cnn.lopo: one_hand_whole_fp), never trained on.
    """
    rng = np.random.default_rng(seed)
    neg_rng = np.random.default_rng(seed + 7919)
    out = []
    for path in sorted(Path(landmarks_dir).glob("*.npz")):
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            if persons is not None and meta["person"] not in persons:
                continue
            t, left, right = z["t_ms"].astype(np.int64), z["left"], z["right"]
        segments = lb.load_labels(Path(labels_dir) / f"{path.stem}.csv")
        names = [lb.label_at(segments, ms) for ms in t]
        y = np.array([-1 if s is None else class_index(s) for s in names], dtype=np.int64)
        ignore = ignore_mask(t, segments, margin_ms)
        size = (meta["image_w"], meta["image_h"])

        versions = [(left, right)]
        versions += [features.augment(left, right, size, rng, per_take=True, drop_hand_prob=drop_hand_prob)
                     for _ in range(augment_copies)]
        for k, (l, r) in enumerate(versions):
            has_hand = ~(np.isnan(l[:, 0, 0]) & np.isnan(r[:, 0, 0]))
            out.append(Sequence(path.stem, meta["person"], t, _normalize(t, l, r, size, impute, flag),
                                y, has_hand, ignore, k))

        item = path.stem.split("_")[1]
        if item not in SEALS:
            continue
        held = (y == CLASSES.index(item)) & ~ignore
        y_neg = np.where(held, _NS, -1)
        no_ignore = np.zeros_like(ignore)
        for k in range(lone_whole + 1):
            l, r = one_hand_only(left, right, int(neg_rng.integers(2)))
            copy = -2 if k == lone_whole else -1
            if copy == -1:
                l, r = features.augment(l, r, size, neg_rng, per_take=True, drop_hand_prob=0.0)
            has_hand = ~(np.isnan(l[:, 0, 0]) & np.isnan(r[:, 0, 0]))
            out.append(Sequence(path.stem, meta["person"], t, _normalize(t, l, r, size, impute, flag),
                                np.where(has_hand, y_neg, -1), has_hand, no_ignore, copy))
    if not out:
        raise ValueError(f"No recordings found in {landmarks_dir} for persons={persons}")
    return out
