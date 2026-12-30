# Tests SealTracker on synthetic probability sequences: fast, slow, pauses, transitions, repeated seals.
import numpy as np

from config import CLASSES
from tracker import SealTracker, TrackerConfig

DT = 33     # ~30 FPS
CFG = TrackerConfig(enter=0.6, exit=0.4, min_hold_ms=200, release_ms=150)


def _p(name: str, p: float = 0.9) -> np.ndarray:
    """Probabilities with `name` at p and the rest spread evenly over the other classes."""
    out = np.full(len(CLASSES), (1 - p) / (len(CLASSES) - 1))
    out[CLASSES.index(name)] = p
    return out


def _run(frames: list[tuple[str | None, float, int]]) -> list[tuple[str, int]]:
    """frames: (class or None for no hands, p, number of frames). Returns (seal, confirm_ms)."""
    tr, t, out = SealTracker(CFG), 0, []
    for name, p, n in frames:
        for _ in range(n):
            ev = tr.update(None if name is None else _p(name, p), t)
            if ev is not None:
                out.append((ev.seal, ev.confirm_ms))
            t += DT
    return out


def test_one_long_hold_gives_one_event():
    ev = _run([("snake", 0.9, 60)])
    assert [s for s, _ in ev] == ["snake"]
    assert ev[0][1] == 7 * DT                     # first frame at >= 200 ms after the hold start


def test_too_short_hold_gives_nothing():
    assert _run([("snake", 0.9, 5), ("transition", 0.9, 10)]) == []


def test_below_enter_never_starts_a_hold():
    assert _run([("snake", 0.55, 30)]) == []


def test_hysteresis_keeps_the_hold_between_exit_and_enter():
    assert [s for s, _ in _run([("snake", 0.7, 3), ("snake", 0.45, 10)])] == ["snake"]


def test_sequence_of_seals_with_transitions():
    ev = _run([("snake", 0.9, 10), ("transition", 0.9, 5), ("dragon", 0.9, 10),
               ("transition", 0.9, 5), ("hare", 0.9, 10), ("tiger", 0.9, 10)])
    assert [s for s, _ in ev] == ["snake", "dragon", "hare", "tiger"]


def test_direct_switch_between_seals_without_transition():
    assert [s for s, _ in _run([("snake", 0.9, 10), ("dragon", 0.9, 10), ("snake", 0.9, 10)])] \
        == ["snake", "dragon", "snake"]


def test_same_seal_again_needs_a_release():
    # A dip shorter than release_ms: still the same seal held.
    assert len(_run([("snake", 0.9, 10), ("transition", 0.9, 3), ("snake", 0.9, 10)])) == 1
    # Let go for longer than release_ms: a second event.
    assert len(_run([("snake", 0.9, 10), ("transition", 0.9, 8), ("snake", 0.9, 10)])) == 2


def test_no_hands_releases_and_breaks_the_hold():
    assert len(_run([("snake", 0.9, 10), (None, 0, 8), ("snake", 0.9, 10)])) == 2
    assert _run([("snake", 0.9, 4), (None, 0, 1), ("snake", 0.9, 4)]) == []


def test_gestures_and_no_seal_are_not_events():
    assert _run([("ya", 0.95, 30), ("good", 0.95, 30), ("no_seal", 0.95, 30)]) == []


def test_holding_reports_progress():
    tr = SealTracker(CFG)
    assert tr.holding(0) is None
    tr.update(_p("snake"), 0)
    tr.update(_p("snake"), 100)
    seal, prog = tr.holding(100)
    assert seal == "snake" and abs(prog - 0.5) < 1e-9


def test_last_held_ms_follows_the_emitted_seal():
    tr = SealTracker(CFG)
    for t in range(0, 1000, DT):
        tr.update(_p("snake"), t)
    assert tr.last_held_ms == 990
    tr.update(_p("transition"), 1023)
    assert tr.last_held_ms == 990


def test_works_with_another_models_class_list():
    classes = ["no_seal", "tiger", "snake", "rat"]          # e.g. an MLP without ya / good
    tr = SealTracker(CFG, classes=classes)
    out = []
    for i in range(20):
        p = np.array([0.05, 0.05, 0.85, 0.05]) if i < 10 else np.array([0.05, 0.85, 0.05, 0.05])
        ev = tr.update(p, i * DT)
        if ev:
            out.append(ev.seal)
    assert out == ["snake", "tiger"]
