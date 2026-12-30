import numpy as np

import impute as im
from config import CLASSES
from dataset import load_sequences
from test_sequences import SEGMENTS, write_take

SIZE = (640, 480)


def _hand(x, y, palm=0.08):
    """(21, 3) hand with its wrist at (x, y) and palm length `palm` (image units)."""
    h = np.zeros((21, 3))
    h[:, 0] = x + np.linspace(0, 0.03, 21)
    h[:, 1] = y - np.linspace(0, palm * 1.5, 21)
    h[9, :2] = (x, y - palm)
    h[0, :2] = (x, y)
    return h


def test_merged_hand_is_filled_in_and_moves_along():
    imp = im.HandImputer(SIZE)
    L, R = _hand(0.40, 0.6), _hand(0.47, 0.6)          # about one palm apart
    imp.step(0, L, R)
    shift = np.array([0.01, -0.005, 0])                 # one frame of movement
    l, r, filled = imp.step(33, L + shift, None)       # right hand merged into the left
    assert filled.tolist() == [False, True]
    assert np.allclose(r, R + shift)                     # kept its place relative to the left hand


def test_label_flip_of_the_merged_hand_does_not_copy_it():
    imp = im.HandImputer(SIZE)
    L, R = _hand(0.40, 0.6), _hand(0.47, 0.6)
    imp.step(0, L, R)
    merged = _hand(0.405, 0.6)
    a = imp.step(33, merged, None)
    b = imp.step(66, None, merged)                       # MediaPipe now calls it "Right"
    for left, right, filled in (a, b):
        assert np.allclose(left, merged) and filled.tolist() == [False, True]
        # the real right hand (moved along with the merged one), not a copy of the merged hand
        assert np.allclose(right, R + (merged[0] - L[0]))


def test_no_fill_when_the_hand_left_or_was_never_there_or_too_old():
    far = im.HandImputer(SIZE)
    far.step(0, _hand(0.2, 0.6), _hand(0.8, 0.6))       # hands far apart, then one is gone
    assert far.step(33, _hand(0.2, 0.6), None)[2].tolist() == [False, False]
    alone = im.HandImputer(SIZE)
    for t in range(0, 300, 33):                         # one hand only, label flipping
        out = alone.step(t, _hand(0.4, 0.6), None) if t % 66 else alone.step(t, None, _hand(0.4, 0.6))
        assert not out[2].any() and (out[0] is None) != (out[1] is None)
    old = im.HandImputer(SIZE, max_age_ms=100)
    old.step(0, _hand(0.40, 0.6), _hand(0.47, 0.6))
    assert old.step(50, _hand(0.40, 0.6), None)[2].any()
    assert not old.step(200, _hand(0.40, 0.6), None)[2].any()


def test_one_hand_only_keeps_single_frames():
    L = np.stack([_hand(0.4, 0.6)] * 3)
    R = np.stack([_hand(0.47, 0.6)] * 3)
    R[2] = np.nan                                        # frame 2: one (merged) hand
    l, r = im.one_hand_only(L, R, side=0)
    assert np.isnan(l[:2]).all() and not np.isnan(l[2]).any() and not np.isnan(r[:2]).any()


def test_loader_matches_dataset_when_off(tmp_path):
    t = np.arange(0, 3000, 50)
    write_take(tmp_path, "p01_tiger_front_01", "p01", t, SEGMENTS, no_hand=[0, 1, 15])
    write_take(tmp_path, "p02_tiger_front_01", "p02", t, SEGMENTS)
    ref = load_sequences(tmp_path, tmp_path, augment_copies=2, seed=3)
    got = im.load_sequences_imputed(tmp_path, tmp_path, augment_copies=2, seed=3, lone_whole=1)
    same = [s for s in got if s.copy >= 0]
    assert len(same) == len(ref)
    for a, b in zip(ref, same):
        assert a.stem == b.stem and a.copy == b.copy and np.array_equal(a.X, b.X) and np.array_equal(a.y, b.y)
    negs = [s for s in got if s.copy < 0]
    assert sorted(s.copy for s in negs) == [-2, -2, -1, -1]
    tiger = CLASSES.index("tiger")
    for s in negs:
        assert not (s.y == tiger).any() and (s.y == CLASSES.index("no_seal")).any()
