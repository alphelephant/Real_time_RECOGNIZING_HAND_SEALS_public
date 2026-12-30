# Builds (X, y, person_id) from landmark files and label files, matched by timestamp.
"""
    from dataset import load_dataset
    X, y, person_id = load_dataset()

X          (M, features.FEATURE_DIM) float32
y          (M,) int, index into config.CLASSES (12 seals, ya, good, no_seal, transition)
person_id  (M,) str, e.g. "p01"

Split train / test by person, never by frame: neighbouring frames of one take are nearly
identical, so a random frame split gives far too high scores.

Augmented copies are for training only. Load the two sides separately:
    train = load_dataset(persons=["p01", "p02"], augment_copies=2)
    test = load_dataset(persons=["p03"])

Sequence models (1D-CNN) need whole takes in time order instead:
    seqs = load_sequences(persons=["p01", "p02"], augment_copies=2)
Each Sequence also carries an ignore mask (transition frames within IGNORE_MARGIN_MS of the
seal), to leave out of the loss and the scores. flatten_sequences(seqs) gives the frames
load_dataset() would give, plus that mask, so frame models can be scored the same way.

Check the number of usable takes per person from the command line:
    python src/dataset.py
"""
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

import features
import labels as lb
from config import CLASSES, GESTURES, LABELS_DIR, LANDMARKS_DIR, NO_SEAL, NOTHING, TRANSITION


class Dataset(NamedTuple):
    X: np.ndarray
    y: np.ndarray
    person_id: np.ndarray


def class_index(label: str) -> int:
    """Label from a label file -> index into CLASSES.

    "no_seal:ya" and "no_seal:good" have their own classes (config.GESTURES);
    every other "no_seal:xxx" counts as no_seal.
    """
    prefix, _, sub = label.partition(":")
    name = (sub if sub in GESTURES else NO_SEAL) if prefix == NO_SEAL and sub else label
    if name not in CLASSES:
        raise ValueError(f"Unknown label: {label!r}")
    return CLASSES.index(name)


def load_dataset(
    landmarks_dir: Path = LANDMARKS_DIR,
    labels_dir: Path = LABELS_DIR,
    persons: list[str] | None = None,
    augment_copies: int = 0,
    seed: int = 0,
) -> Dataset:
    """Every labelled frame with at least one hand, from all takes (or only `persons`).

    Frames without any hand are left out: there is nothing to classify, so the real-time side
    should treat them as no_seal without calling the classifier.
    augment_copies: extra randomly changed copies of every take (see features.augment).
    """
    rng = np.random.default_rng(seed)
    X, y, who = [], [], []
    for path in sorted(Path(landmarks_dir).glob("*.npz")):
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            if persons is not None and meta["person"] not in persons:
                continue
            t, left, right = z["t_ms"], z["left"], z["right"]
        label_path = Path(labels_dir) / f"{path.stem}.csv"
        if not label_path.exists():
            raise FileNotFoundError(f"No label file for {path.name}: {label_path}")
        segments = lb.load_labels(label_path)
        names = [lb.label_at(segments, ms) for ms in t]
        target = np.array([-1 if s is None else class_index(s) for s in names], dtype=np.int64)
        size = (meta["image_w"], meta["image_h"])

        versions = [(left, right)]
        versions += [features.augment(left, right, size, rng) for _ in range(augment_copies)]
        for l, r in versions:
            has_hand = ~(np.isnan(l[:, 0, 0]) & np.isnan(r[:, 0, 0]))
            keep = has_hand & (target >= 0)
            X.append(features.normalize_batch(l[keep], r[keep], size))
            y.append(target[keep])
            who.extend([meta["person"]] * int(keep.sum()))

    if not X:
        raise ValueError(f"No recordings found in {landmarks_dir} for persons={persons}")
    return Dataset(np.concatenate(X), np.concatenate(y), np.array(who))


# ---------------------------------------------------------------- whole takes, in time order

# Transition frames this close to the main segment (seal, ya, good, random) already look like
# it in most frames (74 % in the 300 ms before a seal, 2026-11-27 data check), so they are
# left out of the loss and the scores instead of being taught as "transition".
IGNORE_MARGIN_MS = 300


class Sequence(NamedTuple):
    """One take, every frame in time order (frames without hands included)."""
    stem: str
    person: str
    t_ms: np.ndarray      # (N,) int64
    X: np.ndarray         # (N, FEATURE_DIM) float32; all 0 where no hand
    y: np.ndarray         # (N,) int64 index into CLASSES, -1 = no label
    has_hand: np.ndarray  # (N,) bool, at least one hand detected
    ignore: np.ndarray    # (N,) bool, transition frames next to the main segment
    copy: int             # 0 = recorded data, 1.. = augmented copy


def ignore_mask(t_ms: np.ndarray, segments: list, margin_ms: int = IGNORE_MARGIN_MS) -> np.ndarray:
    """(N,) bool: transition frames less than margin_ms before or after a main segment.

    Main segment = any label except transition and no_seal:nothing. Frames inside the main
    segment itself are never ignored. Works when a take has no transition on one side.
    """
    t = np.asarray(t_ms, dtype=np.int64)
    is_transition = np.array([lb.label_at(segments, ms) == TRANSITION for ms in t], dtype=bool)
    near = np.zeros(len(t), dtype=bool)
    for s in segments:
        if s.label in (TRANSITION, NOTHING):
            continue
        near |= (t >= s.start_ms - margin_ms) & (t < s.end_ms + margin_ms)
    return is_transition & near


def load_sequences(
    landmarks_dir: Path = LANDMARKS_DIR,
    labels_dir: Path = LABELS_DIR,
    persons: list[str] | None = None,
    augment_copies: int = 0,
    seed: int = 0,
    margin_ms: int = IGNORE_MARGIN_MS,
    drop_hand_prob: float = 0.1,
) -> list[Sequence]:
    """Every take (or only `persons`) as a Sequence, for models that read frame sequences.

    Unlike load_dataset(), frames without hands and frames without a label are kept, so the
    time order is intact; use has_hand and y >= 0 to pick the frames to train / score on.
    augment_copies: extra copies of every take, each with one rotation and stretch for the
    whole take (features.augment(per_take=True)). drop_hand_prob is passed to augment: the
    share of two-hand frames in those copies that lose one hand but keep their label.
    """
    rng = np.random.default_rng(seed)
    out = []
    for path in sorted(Path(landmarks_dir).glob("*.npz")):
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            if persons is not None and meta["person"] not in persons:
                continue
            t, left, right = z["t_ms"].astype(np.int64), z["left"], z["right"]
        label_path = Path(labels_dir) / f"{path.stem}.csv"
        if not label_path.exists():
            raise FileNotFoundError(f"No label file for {path.name}: {label_path}")
        segments = lb.load_labels(label_path)
        names = [lb.label_at(segments, ms) for ms in t]
        target = np.array([-1 if s is None else class_index(s) for s in names], dtype=np.int64)
        ignore = ignore_mask(t, segments, margin_ms)
        size = (meta["image_w"], meta["image_h"])

        versions = [(left, right)]
        versions += [features.augment(left, right, size, rng, per_take=True, drop_hand_prob=drop_hand_prob)
                     for _ in range(augment_copies)]
        for k, (l, r) in enumerate(versions):
            has_hand = ~(np.isnan(l[:, 0, 0]) & np.isnan(r[:, 0, 0]))
            out.append(Sequence(path.stem, meta["person"], t, features.normalize_batch(l, r, size),
                                target, has_hand, ignore, k))

    if not out:
        raise ValueError(f"No recordings found in {landmarks_dir} for persons={persons}")
    return out


def flatten_sequences(seqs: list[Sequence]) -> tuple[Dataset, np.ndarray]:
    """Frames with a hand and a label, as load_dataset() picks them, plus their ignore mask.

    For frame-by-frame models that should be scored on exactly the same frames, with the same
    ignore rule, as the sequence models. Returns (Dataset, ignore (M,) bool).
    """
    keep = [s.has_hand & (s.y >= 0) for s in seqs]
    data = Dataset(
        np.concatenate([s.X[k] for s, k in zip(seqs, keep)]),
        np.concatenate([s.y[k] for s, k in zip(seqs, keep)]),
        np.concatenate([np.full(int(k.sum()), s.person) for s, k in zip(seqs, keep)]),
    )
    return data, np.concatenate([s.ignore[k] for s, k in zip(seqs, keep)])


def main():
    data = load_dataset()
    print(f"X {data.X.shape}")
    people = sorted(set(data.person_id))
    print(f"{'class':<12}" + "".join(f"{p:>8}" for p in people))
    for i, name in enumerate(CLASSES):
        print(f"{name:<12}" + "".join(f"{int(((data.y == i) & (data.person_id == p)).sum()):>8}" for p in people))


if __name__ == "__main__":
    main()
