# Label file I/O, motion-based segmentation into [nothing][transition][seal][transition][nothing], and label lookup.
"""
Labels depend only on the raw landmarks saved at recording time, never on features.normalize(),
so changing the preprocessing never moves label boundaries.

Label file (data/labels/<stem>.csv): start_ms,end_ms,label — half-open ranges [start_ms, end_ms),
times relative to the first recorded frame (same clock as t_ms in the landmark file).

A take is cut by two nested frame ranges, active (a0, a1) containing hold (i0, i1):
    [nothing]    before a0 / after a1: hands not in view, or not doing the gesture
                 (e.g. a hand coming back from the SPACE key)
    [transition] a0 .. i0-1 and i1+1 .. a1: raising the hands / separating them
    [label]      i0 .. i1: the seal held still (or the whole non-seal action)
"""
import csv
from pathlib import Path

import numpy as np

from config import NOTHING, TRANSITION
from schema import Segment


# ---------------------------------------------------------------- file I/O

def save_labels(path: Path, segments: list[Segment]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["start_ms", "end_ms", "label"])
        for s in segments:
            w.writerow([int(s.start_ms), int(s.end_ms), s.label])


def load_labels(path: Path) -> list[Segment]:
    with open(path, newline="", encoding="utf-8") as f:
        return [Segment(int(r["start_ms"]), int(r["end_ms"]), r["label"]) for r in csv.DictReader(f)]


def label_at(segments: list[Segment], t_ms: int) -> str | None:
    """Label of the segment containing t_ms, or None if no segment covers it."""
    for s in segments:
        if s.start_ms <= t_ms < s.end_ms:
            return s.label
    return None


def segments_from_range(
    t_ms: np.ndarray,
    i0: int,
    i1: int,
    label: str,
    active: tuple[int, int] | None = None,
) -> list[Segment]:
    """Frames i0..i1 (inclusive) get `label`, the rest of `active` (a0, a1) gets `transition`,
    frames outside `active` get `nothing`. active=None means the whole clip is active.

    A segment ends where the next frame starts; the last one ends at t_ms[-1] + 1.
    """
    t = np.asarray(t_ms, dtype=np.int64)
    n = len(t)
    a0, a1 = active if active is not None else (0, n - 1)
    a0, a1 = min(a0, i0), max(a1, i1)          # the hold is always inside the active range
    per_frame = [NOTHING if i < a0 or i > a1 else (label if i0 <= i <= i1 else TRANSITION)
                 for i in range(n)]
    segs = []
    for j0, j1, lab in _label_runs(per_frame):
        end = int(t[j1 + 1]) if j1 + 1 < n else int(t[-1]) + 1
        segs.append(Segment(int(t[j0]), end, lab))
    return segs


def _label_runs(labels: list[str]) -> list[tuple[int, int, str]]:
    """Inclusive (start, end, label) runs of equal consecutive labels."""
    runs = []
    for i, lab in enumerate(labels):
        if runs and runs[-1][2] == lab:
            runs[-1] = (runs[-1][0], i, lab)
        else:
            runs.append((i, i, lab))
    return runs


# ---------------------------------------------------------------- motion

def hand_motion(
    t_ms: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    image_size: tuple[int, int],
    lag_ms: int = 150,
) -> np.ndarray:
    """Per-frame hand speed in palm lengths per second. NaN where it cannot be computed.

    left / right: (N, 21, 3) image landmarks, NaN where the hand was not detected.
    Speed compares each frame with the frame ~lag_ms earlier (not the previous frame), so
    landmark jitter of a few pixels does not look like movement. Only x, y are used (z is
    too noisy), in pixels so both axes have the same unit, divided by the palm length
    (wrist -> middle-finger base) so distance to the camera does not matter.
    The frame's speed is the faster of the two hands.
    """
    t = np.asarray(t_ms, dtype=np.float64)
    n = len(t)
    speeds = np.full((n, 2), np.nan)
    if n < 2:
        return speeds[:, 0]
    w, h = image_size
    scale = np.array([w, h], dtype=np.float64)
    past = np.searchsorted(t, t - lag_ms, side="right") - 1  # last frame at least lag_ms earlier
    valid = past >= 0
    past = np.clip(past, 0, n - 1)
    dt = (t - t[past]) / 1000.0
    dt[~valid | (dt <= 0)] = np.nan

    for k, arr in enumerate((left, right)):
        xy = np.asarray(arr, dtype=np.float64)[:, :, :2] * scale        # (N, 21, 2)
        palm = np.linalg.norm(xy[:, 9] - xy[:, 0], axis=1)              # (N,)
        disp = np.linalg.norm(xy - xy[past], axis=2).mean(axis=1)       # (N,)
        ref = (palm + palm[past]) / 2
        with np.errstate(invalid="ignore", divide="ignore"):
            speeds[:, k] = disp / ref / dt

    out = np.full(n, np.nan)
    any_valid = ~np.all(np.isnan(speeds), axis=1)
    out[any_valid] = np.nanmax(speeds[any_valid], axis=1)
    return out


def smooth(values: np.ndarray, frames: int = 5) -> np.ndarray:
    """Centred running median that ignores NaN (NaN only where the whole window is NaN)."""
    v = np.asarray(values, dtype=np.float64)
    if frames <= 1 or len(v) == 0:
        return v.copy()
    half = frames // 2
    padded = np.pad(v, half, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
    out = np.full(len(v), np.nan)
    ok = ~np.all(np.isnan(windows), axis=1)
    out[ok] = np.nanmedian(windows[ok], axis=1)
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs of consecutive True values."""
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def find_hold(
    t_ms: np.ndarray,
    speed: np.ndarray,
    hands_present: np.ndarray,
    still_threshold: float = 0.6,
    min_hold_ms: int = 300,
    max_gap_ms: int = 150,
) -> tuple[int, int] | None:
    """Find the frames where the seal is held still: (i0, i1) inclusive, or None.

    1. still = smoothed speed below threshold (unknown speed counts as not still)
    2. short non-still gaps (< max_gap_ms, e.g. a hand flickering in and out) are filled
    3. keep runs lasting >= min_hold_ms with a hand visible in most frames
    4. prefer runs that do not touch the start or end of the clip (resting hands before
       raising / after separating), then take the longest
    """
    t = np.asarray(t_ms, dtype=np.int64)
    still = np.nan_to_num(np.asarray(speed, dtype=np.float64), nan=np.inf) < still_threshold
    n = len(t)
    if n == 0:
        return None

    # Fill short gaps between two still runs.
    runs = _runs(still)
    for (a0, a1), (b0, b1) in zip(runs, runs[1:]):
        if t[b0] - t[a1] <= max_gap_ms:
            still[a1:b0 + 1] = True

    present = np.asarray(hands_present, dtype=bool)
    candidates = [
        (i0, i1) for i0, i1 in _runs(still)
        if t[i1] - t[i0] >= min_hold_ms and present[i0:i1 + 1].mean() >= 0.5
    ]
    if not candidates:
        return None
    interior = [r for r in candidates if r[0] > 0 and r[1] < n - 1]
    pool = interior or candidates
    return max(pool, key=lambda r: t[r[1]] - t[r[0]])


def find_active(
    t_ms: np.ndarray,
    hands_present: np.ndarray,
    hold: tuple[int, int] | None = None,
    max_gap_ms: int = 150,
) -> tuple[int, int] | None:
    """Default active range: the stretch where hands are visible around the hold. (a0, a1) or None.

    Short gaps (< max_gap_ms, a hand flickering out) are bridged. With a hold, the result spans
    every visible stretch that overlaps it; without one, it is the longest visible stretch.
    Hands that are visible but doing something else (reaching for the keyboard) cannot be told
    apart here; those are trimmed by hand in the review screen.
    """
    t = np.asarray(t_ms, dtype=np.int64)
    present = np.asarray(hands_present, dtype=bool).copy()
    runs = _runs(present)
    for (a0, a1), (b0, b1) in zip(runs, runs[1:]):
        if t[b0] - t[a1] <= max_gap_ms:
            present[a1:b0 + 1] = True
    runs = _runs(present)
    if not runs:
        return None
    if hold is not None:
        touching = [r for r in runs if r[0] <= hold[1] and r[1] >= hold[0]]
        if touching:
            return min(hold[0], touching[0][0]), max(hold[1], touching[-1][1])
        return hold
    return max(runs, key=lambda r: t[r[1]] - t[r[0]])
