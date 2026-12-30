# Tests that normalize() gives the same result for the same gesture after translation and scaling.
import numpy as np
import pytest

import features as ft
from schema import HandPose

SIZE = (640, 480)


@pytest.fixture
def hands():
    rng = np.random.default_rng(1)
    left = (rng.uniform(0.5, 0.7, (4, 21, 3))).astype(np.float32)
    right = (rng.uniform(0.3, 0.5, (4, 21, 3))).astype(np.float32)
    return left, right


def missing(like):
    return np.full_like(like, np.nan)


def test_shape_and_no_nan(hands):
    x = ft.normalize_batch(*hands, SIZE)
    assert x.shape == (4, ft.FEATURE_DIM) and x.dtype == np.float32
    assert np.isfinite(x).all()


def test_translation_and_scale_invariant(hands):
    shift = np.array([0.1, -0.2, 0.05], dtype=np.float32)
    moved = [h * 0.5 + shift for h in hands]
    np.testing.assert_allclose(ft.normalize_batch(*moved, SIZE), ft.normalize_batch(*hands, SIZE), atol=1e-4)


def test_same_pixels_in_another_image_size(hands):
    bigger = [h * np.array([0.5, 1.0, 0.5], dtype=np.float32) for h in hands]
    np.testing.assert_allclose(ft.normalize_batch(*bigger, (1280, 480)),
                               ft.normalize_batch(*hands, SIZE), atol=1e-4)


def test_relative_position_of_hands_is_kept(hands):
    left, right = hands
    apart = left + np.array([0.2, 0, 0], dtype=np.float32)
    a, b = ft.normalize_batch(left, right, SIZE), ft.normalize_batch(apart, right, SIZE)
    np.testing.assert_allclose(a[:, :120], b[:, :120], atol=1e-4)
    assert not np.allclose(a[:, 120:123], b[:, 120:123])


def test_single_hand_same_result_for_either_label(hands):
    one = hands[0]
    as_left = ft.normalize_batch(one, missing(one), SIZE)
    as_right = ft.normalize_batch(missing(one), one, SIZE)
    np.testing.assert_array_equal(as_left, as_right)
    assert (as_left[:, 60:123] == 0).all()
    np.testing.assert_array_equal(as_left[:, 123:], [[1, 0]] * 4)


def test_no_hands_is_all_zero(hands):
    empty = missing(hands[0])
    assert (ft.normalize_batch(empty, empty, SIZE) == 0).all()


def test_single_frame_matches_batch(hands):
    left, right = hands
    pose = HandPose(t_ms=0, left=left[2], right=right[2])
    np.testing.assert_array_equal(ft.normalize(pose, SIZE), ft.normalize_batch(left, right, SIZE)[2])
    assert ft.normalize(HandPose(t_ms=0, right=right[2]), SIZE)[123:].tolist() == [1, 0]


def test_motion_of_still_and_moving_hands(hands):
    t = np.arange(10) * 50
    still = np.repeat(hands[0][:1], 10, axis=0)
    assert np.nanmax(ft.motion(t, still, missing(still), SIZE)) == 0
    moving = still + (np.arange(10, dtype=np.float32) * 0.01)[:, None, None]
    assert np.nanmin(ft.motion(t, moving, missing(moving), SIZE)) > 0


def test_augment_off_returns_the_input(hands):
    out = ft.augment(*hands, SIZE, np.random.default_rng(0), 0, 0, 0, 0)
    for a, b in zip(out, hands):
        np.testing.assert_allclose(a, b, atol=1e-6)


def test_augment_changes_copy_only(hands):
    before = [h.copy() for h in hands]
    out = ft.augment(*hands, SIZE, np.random.default_rng(0), drop_hand_prob=0)
    for a, b, h in zip(out, before, hands):
        assert np.isfinite(a).all() and not np.allclose(a, b)
        np.testing.assert_array_equal(h, b)


def test_augment_drops_at_most_one_hand(hands):
    left, right = ft.augment(*hands, SIZE, np.random.default_rng(0), drop_hand_prob=1)
    gone = np.isnan(left).all(axis=(1, 2)).astype(int) + np.isnan(right).all(axis=(1, 2)).astype(int)
    assert (gone == 1).all()


def test_augment_keeps_a_lone_hand(hands):
    left = hands[0]
    out_l, out_r = ft.augment(left, missing(left), SIZE, np.random.default_rng(0), drop_hand_prob=1)
    assert np.isfinite(out_l).all() and np.isnan(out_r).all()
