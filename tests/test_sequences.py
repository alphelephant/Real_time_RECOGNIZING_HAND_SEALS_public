# Tests for the time-ordered loading (dataset.load_sequences) and per-take augmentation.
import json

import numpy as np

import features as ft
import labels as lb
from config import CLASSES
from dataset import flatten_sequences, ignore_mask, load_dataset, load_sequences
from schema import Segment


def write_take(folder, stem, person, t_ms, segments, no_hand=()):
    rng = np.random.default_rng(len(stem))
    n = len(t_ms)
    left = rng.uniform(0.3, 0.5, (n, 21, 3)).astype(np.float32)
    right = rng.uniform(0.5, 0.7, (n, 21, 3)).astype(np.float32)
    left[list(no_hand)] = np.nan
    right[list(no_hand)] = np.nan
    meta = {"person": person, "image_w": 640, "image_h": 480}
    np.savez(folder / f"{stem}.npz", t_ms=np.asarray(t_ms), meta=json.dumps(meta), left=left, right=right)
    lb.save_labels(folder / f"{stem}.csv", segments)


SEGMENTS = [Segment(0, 200, "no_seal:nothing"), Segment(200, 1000, "transition"),
            Segment(1000, 2000, "tiger"), Segment(2000, 2600, "transition"),
            Segment(2600, 3000, "no_seal:nothing")]


def test_ignore_only_transition_next_to_main_segment():
    t = np.arange(0, 3000, 100)
    ign = ignore_mask(t, SEGMENTS, margin_ms=300)
    assert list(t[ign]) == [700, 800, 900, 2000, 2100, 2200]


def test_ignore_take_without_trailing_transition():
    segs = [Segment(0, 500, "no_seal:nothing"), Segment(500, 1000, "transition"), Segment(1000, 1500, "ya")]
    t = np.arange(0, 1500, 100)
    assert list(t[ignore_mask(t, segs, 300)]) == [700, 800, 900]


def test_ignore_next_to_random_too():
    segs = [Segment(0, 500, "transition"), Segment(500, 900, "no_seal:random")]
    t = np.arange(0, 900, 100)
    assert list(t[ignore_mask(t, segs, 300)]) == [200, 300, 400]


def test_sequence_keeps_every_frame_in_order(tmp_path):
    t = np.arange(0, 3100, 100)          # last frame (3000 ms) has no label
    write_take(tmp_path, "p01_tiger_front_01", "p01", t, SEGMENTS, no_hand=[0, 1, 15])
    (s,) = load_sequences(tmp_path, tmp_path)
    assert s.stem == "p01_tiger_front_01" and s.person == "p01" and s.copy == 0
    assert list(s.t_ms) == list(t) and s.X.shape == (len(t), ft.FEATURE_DIM)
    assert list(np.flatnonzero(~s.has_hand)) == [0, 1, 15]
    assert not s.X[~s.has_hand].any()
    assert s.y[-1] == -1 and s.y[15] == CLASSES.index("tiger")
    assert s.ignore.sum() == 6


def test_flatten_matches_load_dataset(tmp_path):
    t = np.arange(0, 3100, 100)
    write_take(tmp_path, "p01_tiger_front_01", "p01", t, SEGMENTS, no_hand=[0, 1, 15])
    write_take(tmp_path, "p02_tiger_front_01", "p02", t[::2], SEGMENTS, no_hand=[3])
    data, ign = flatten_sequences(load_sequences(tmp_path, tmp_path))
    ref = load_dataset(tmp_path, tmp_path)
    np.testing.assert_array_equal(data.X, ref.X)
    np.testing.assert_array_equal(data.y, ref.y)
    np.testing.assert_array_equal(data.person_id, ref.person_id)
    assert ign.shape == data.y.shape and ign.any()


def test_augment_copies_and_person_filter(tmp_path):
    t = np.arange(0, 3000, 100)
    write_take(tmp_path, "p01_tiger_front_01", "p01", t, SEGMENTS)
    write_take(tmp_path, "p02_tiger_front_01", "p02", t, SEGMENTS)
    seqs = load_sequences(tmp_path, tmp_path, persons=["p02"], augment_copies=2)
    assert [(s.person, s.copy) for s in seqs] == [("p02", 0), ("p02", 1), ("p02", 2)]
    assert not np.array_equal(seqs[0].X, seqs[1].X)
    np.testing.assert_array_equal(seqs[0].y, seqs[1].y)


def test_augment_per_take_uses_one_rotation():
    """With no noise and no dropping, a per-take rotation keeps every frame's hand shape
    identical across frames when the input frames are identical."""
    hand = np.random.default_rng(1).uniform(0.3, 0.7, (21, 3)).astype(np.float32)
    left = np.repeat(hand[None], 10, axis=0)
    right = np.full_like(left, np.nan)
    rng = np.random.default_rng(0)
    l1, _ = ft.augment(left, right, (640, 480), rng, jitter=0, drop_hand_prob=0, per_take=True)
    assert np.allclose(l1, l1[0], atol=1e-6)
    l2, _ = ft.augment(left, right, (640, 480), rng, jitter=0, drop_hand_prob=0)
    assert not np.allclose(l2, l2[0], atol=1e-6)


def test_augment_empty_input():
    empty = np.zeros((0, 21, 3), dtype=np.float32)
    for per_take in (False, True):
        l, r = ft.augment(empty, empty, (640, 480), np.random.default_rng(0), per_take=per_take)
        assert l.shape == (0, 21, 3)
