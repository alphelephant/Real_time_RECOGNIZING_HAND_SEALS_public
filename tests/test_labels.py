# Tests label I/O and motion-based hold detection on synthetic landmark sequences.
import numpy as np

import labels as lb

FPS = 30
W, H = 640, 480
rng = np.random.default_rng(0)


def hand_at(cx, cy, palm_px=80):
    """A fake 21-point hand: wrist at (cx, cy), middle-finger base (9) palm_px above it."""
    pts = np.zeros((21, 3))
    offsets = rng.uniform(-1, 1, size=(21, 2)) * palm_px
    offsets[0] = 0
    offsets[9] = [0, -palm_px]
    pts[:, 0] = (cx + offsets[:, 0]) / W
    pts[:, 1] = (cy + offsets[:, 1]) / H
    return pts


def make_clip(phases, jitter_px=1.5):
    """phases: list of (duration_s, kind) with kind in rest_out / move / hold / rest_in.

    Returns t_ms, left, right (NaN where no hand), and the true hold frame range.
    """
    base = hand_at(0, 0)
    t, left, right = [], [], []
    pos = np.array([320.0, 470.0])
    hold_range, i = None, 0
    for dur, kind in phases:
        n = int(dur * FPS)
        start_pos = pos.copy()
        target = {"move": np.array([320.0, 240.0]) if pos[1] > 300 else np.array([320.0, 470.0])}.get(kind, pos)
        if kind == "hold":
            hold_range = (i, i + n - 1)
        for k in range(n):
            if kind == "move":
                pos = start_pos + (target - start_pos) * (k + 1) / n
            t.append(int(i * 1000 / FPS))
            if kind == "rest_out":
                left.append(np.full((21, 3), np.nan))
                right.append(np.full((21, 3), np.nan))
            else:
                j = rng.normal(0, jitter_px, size=(21, 2))
                l, r = base.copy(), base.copy()
                l[:, :2] += (pos + [-60, 0] + j) / [W, H]
                r[:, :2] += (pos + [60, 0] + j) / [W, H]
                left.append(l)
                right.append(r)
            i += 1
    return np.array(t), np.array(left), np.array(right), hold_range


def detect(t, left, right):
    speed = lb.smooth(lb.hand_motion(t, left, right, (W, H)), 5)
    present = ~np.isnan(left[:, 0, 0]) | ~np.isnan(right[:, 0, 0])
    return lb.find_hold(t, speed, present)


def test_hold_found_between_raise_and_separate():
    t, left, right, (h0, h1) = make_clip(
        [(0.5, "rest_out"), (0.6, "move"), (1.0, "hold"), (0.6, "move"), (0.8, "rest_in")])
    found = detect(t, left, right)
    assert found is not None
    i0, i1 = found
    # Boundaries within ~150 ms of the truth; the hold, not the resting hands at the end.
    assert abs(i0 - h0) <= 5 and abs(i1 - h1) <= 5, (found, (h0, h1))


def test_hand_flicker_inside_hold_is_bridged():
    t, left, right, (h0, h1) = make_clip(
        [(0.5, "rest_out"), (0.6, "move"), (1.2, "hold"), (0.6, "move"), (0.5, "rest_out")])
    mid = (h0 + h1) // 2
    right[mid:mid + 3] = np.nan          # one hand lost for 3 frames (overlapping seal)
    left[mid + 1] = np.nan                # and both hands for one frame
    right[mid + 1] = np.nan
    found = detect(t, left, right)
    assert found is not None
    assert found[0] <= h0 + 5 and found[1] >= h1 - 5, (found, (h0, h1))


def test_no_hold_when_always_moving():
    t, left, right, _ = make_clip([(0.5, "rest_out"), (0.8, "move"), (0.8, "move"), (0.5, "rest_out")])
    assert detect(t, left, right) is None


def test_segments_and_label_at(tmp_path):
    t = np.arange(0, 3000, 33)
    segs = lb.segments_from_range(t, 30, 60, "tiger")
    assert [s.label for s in segs] == ["transition", "tiger", "transition"]
    assert segs[0].start_ms == 0 and segs[-1].end_ms == t[-1] + 1
    assert lb.label_at(segs, t[30]) == "tiger"
    assert lb.label_at(segs, t[60]) == "tiger"
    assert lb.label_at(segs, t[61]) == "transition"
    assert lb.label_at(segs, t[29]) == "transition"

    path = tmp_path / "x.csv"
    lb.save_labels(path, segs)
    assert lb.load_labels(path) == segs


def test_active_range_gives_nothing_outside():
    t = np.arange(0, 3000, 33)
    segs = lb.segments_from_range(t, 30, 60, "tiger", active=(10, 80))
    assert [s.label for s in segs] == [lb.NOTHING, "transition", "tiger", "transition", lb.NOTHING]
    assert lb.label_at(segs, t[9]) == lb.NOTHING and lb.label_at(segs, t[10]) == "transition"
    assert lb.label_at(segs, t[80]) == "transition" and lb.label_at(segs, t[81]) == lb.NOTHING
    # Segments tile the clip with no gaps.
    assert all(a.end_ms == b.start_ms for a, b in zip(segs, segs[1:]))
    # An active range that does not contain the hold is widened to it.
    segs = lb.segments_from_range(t, 5, 60, "tiger", active=(10, 80))
    assert [s.label for s in segs][:2] == [lb.NOTHING, "tiger"] and segs[1].start_ms == t[5]


def test_find_active_around_hold():
    t, left, right, hold = make_clip(
        [(0.5, "rest_out"), (0.6, "move"), (1.0, "hold"), (0.6, "move"), (0.5, "rest_out")])
    present = ~np.isnan(left[:, 0, 0]) | ~np.isnan(right[:, 0, 0])
    present[5] = True                      # a one-frame false detection before the gesture
    present[hold[0] + 10] = False          # a one-frame dropout inside it
    a0, a1 = lb.find_active(t, present, hold)
    assert (a0, a1) == (15, len(t) - 16)
    assert lb.find_active(t, present) == (15, len(t) - 16)            # no hold: longest stretch
    assert lb.find_active(t, np.zeros(len(t), bool)) is None


def test_range_covering_whole_clip_has_no_transition():
    t = np.arange(0, 1000, 33)
    segs = lb.segments_from_range(t, 0, len(t) - 1, "no_seal:ya")
    assert [s.label for s in segs] == ["no_seal:ya"]
