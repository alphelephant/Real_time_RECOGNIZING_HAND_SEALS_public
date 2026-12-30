# Tests collect.py without a camera: review rendering, saving a take, counting and deleting takes.
import json
from collections import deque

import cv2
import numpy as np
import pytest

import collect
import labels as lb
from config import load_yaml
from schema import HandPose
from test_labels import make_clip


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    for name in ("RAW_DIR", "LANDMARKS_DIR", "LABELS_DIR"):
        d = tmp_path / name
        d.mkdir()
        monkeypatch.setattr(collect, name, d)
    script = load_yaml("recording_script.yaml")
    r = collect.Recorder.__new__(collect.Recorder)   # skip __init__: no camera, no MediaPipe
    r.person = "p99"
    r.items = [collect.Item(d["name"], d.get("kind", "seal"), d.get("label", d["name"]), d.get("hint", ""))
               for d in script["items"]]
    r.angles = script["angles"]
    r.reps = script["reps_per_angle"]
    r.hold_hint_s = script["hold_hint_s"]
    r.motion = script["motion"]
    r.state, r.sel_item, r.sel_angle = "menu", 2, 0          # tiger, front
    r.message, r.message_until, r.fps = "", 0.0, 30.0
    r.meter, r.recent = deque(), deque()
    r.image_size = (640, 480)
    r.take, r.pending_delete = None, None
    r.cap, r.tracker = None, None
    r.edit_base, r.confirm = None, None
    r.refresh_counts()
    return r


def fake_take(r):
    t, left, right, hold = make_clip(
        [(0.5, "rest_out"), (0.6, "move"), (1.0, "hold"), (0.6, "move"), (0.5, "rest_out")])
    take = collect.Take(r.item(), r.angle()["name"], 0.0)
    for i in range(len(t)):
        img = np.full((480, 640, 3), i % 255, np.uint8)
        take.jpgs.append(cv2.imencode(".jpg", img)[1].tobytes())
        l = None if np.isnan(left[i, 0, 0]) else left[i].astype(np.float32)
        rr = None if np.isnan(right[i, 0, 0]) else right[i].astype(np.float32)
        take.poses.append(HandPose(int(t[i]), l, rr, l, rr, 0.9 if l is not None else None,
                                   0.9 if rr is not None else None))
    return take, hold


def test_review_then_save_writes_three_files(recorder):
    r = recorder
    r.take, (h0, h1) = fake_take(r)
    r.stop_recording()
    assert r.state == "review" and r.range is not None
    assert abs(r.range[0] - h0) <= 5 and abs(r.range[1] - h1) <= 5

    # Rendering and key handling in review must not crash.
    for _ in range(3):
        canvas = r.render_review()
    assert canvas.shape == (480 + collect.TIMELINE_H, 640 + collect.PANEL_W, 3)
    r.handle_key(collect.KEY_SPACE)          # pause
    r.handle_key(ord("d"))
    r.handle_key(ord("["))                   # manual start at the current frame
    assert r.range_source == "manual" and r.range[0] == r.idx
    r.handle_key(ord("r"))                   # back to automatic
    assert r.range_source == "auto"
    # Automatic active range = where hands are visible (no hands in the first / last 0.5 s).
    a0, a1 = r.active
    assert abs(a0 - 15) <= 1 and abs(a1 - (len(r.take.poses) - 16)) <= 1
    assert r.frame_label(0) == lb.NOTHING and r.frame_label(a0) == lb.TRANSITION
    assert r.frame_label(r.range[0]) == "tiger"

    r.handle_key(13)                         # ENTER -> save
    assert r.state == "menu"
    stem = "p99_tiger_front_01"
    assert (collect.RAW_DIR / f"{stem}.mp4").stat().st_size > 0
    data = np.load(collect.LANDMARKS_DIR / f"{stem}.npz")
    assert data["left"].shape[1:] == (21, 3) and len(data["t_ms"]) == len(data["left"])
    assert np.isnan(data["left"][0]).all()   # no hand in the first frames
    meta = json.loads(str(data["meta"]))
    assert meta["item"] == "tiger" and meta["angle"] == "front" and not meta["mirrored"]
    segs = lb.load_labels(collect.LABELS_DIR / f"{stem}.csv")
    assert [s.label for s in segs] == [lb.NOTHING, "transition", "tiger", "transition", lb.NOTHING]
    assert r.counts[("tiger", "front")] == 1

    cap = cv2.VideoCapture(str(collect.RAW_DIR / f"{stem}.mp4"))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    assert n == len(data["t_ms"])

    # Second save gets take number 02.
    r.take, _ = fake_take(r)
    r.stop_recording()
    r.save_take()
    assert (collect.LABELS_DIR / "p99_tiger_front_02.csv").exists()
    assert r.counts[("tiger", "front")] == 2

    # U then Y deletes the last take only.
    r.handle_key(ord("u"))
    assert r.pending_delete == "p99_tiger_front_02"
    r.handle_key(ord("y"))
    assert not (collect.LABELS_DIR / "p99_tiger_front_02.csv").exists()
    assert not (collect.RAW_DIR / "p99_tiger_front_02.mp4").exists()
    assert (collect.LABELS_DIR / f"{stem}.csv").exists()
    assert r.counts[("tiger", "front")] == 1


def test_menu_and_live_drawing(recorder):
    r = recorder
    frame = np.zeros((480, 640, 3), np.uint8)
    t, left, right, _ = make_clip([(0.6, "move"), (0.6, "hold")])
    v = np.nan
    for i in range(len(t)):
        pose = HandPose(int(t[i]), left[i].astype(np.float32), right[i].astype(np.float32))
        v = r.live_speed(int(t[i]), pose)
        canvas = r.step_live(frame, pose, int(t[i]), v)
    assert canvas.shape == (480 + collect.TIMELINE_H, 640 + collect.PANEL_W, 3)
    assert v < r.motion["still_threshold"]   # hand is still at the end


def test_active_range_keys_keep_seal_inside(recorder):
    r = recorder
    r.take, _ = fake_take(r)
    r.stop_recording()
    i0, i1 = r.range
    # Hand coming back from the SPACE key: end the active range a few frames earlier.
    r.idx = r.active[1] - 5
    r.handle_key(ord("."))
    assert r.active[1] == r.idx and r.range == (i0, i1) and r.range_source == "manual"
    assert r.frame_label(r.idx + 1) == lb.NOTHING
    # Active end moved into the hold: the seal range shrinks with it.
    r.idx = i1 - 3
    r.handle_key(ord("."))
    assert r.range == (i0, i1 - 3)
    # Seal start before the active start: the active range grows.
    r.idx = r.active[0] - 2
    r.handle_key(ord("["))
    assert r.active[0] == r.range[0] == r.idx
    # Active start after the whole seal range: seal range cleared, must be set again.
    r.idx = r.active[1] + 2
    r.handle_key(ord(","))
    assert r.range is None
    r.handle_key(13)
    assert r.state == "review"               # nothing saved without a seal range


def test_whole_item_defaults_to_hands_visible(recorder):
    r = recorder
    r.sel_item = next(i for i, it in enumerate(r.items) if it.kind == "whole")
    r.take, _ = fake_take(r)
    r.stop_recording()
    assert r.range == r.active
    assert r.range[0] > 0 and r.range[1] < len(r.take.poses) - 1    # rest_out at both ends
    r.save_take()
    path = next(collect.LABELS_DIR.glob("*.csv"))
    assert [s.label for s in lb.load_labels(path)] == [lb.NOTHING, r.items[r.sel_item].label, lb.NOTHING]


def test_discard_and_cancel(recorder):
    r = recorder
    r.take, _ = fake_take(r)
    r.stop_recording()
    r.handle_key(27)                          # ESC in review -> discard
    assert r.state == "menu" and r.take is None
    assert not list(collect.LABELS_DIR.glob("*.csv"))


# ---------------------------------------------------------------- editing saved takes

def record_and_save(r, item_name=None, angle=0):
    if item_name is not None:
        r.sel_item = next(i for i, it in enumerate(r.items) if it.name == item_name)
    r.sel_angle = angle
    r.take, _ = fake_take(r)
    r.stop_recording()
    r.save_take()
    return f"p99_{r.item().name}_{r.angle()['name']}_{r.takes(r.item(), r.angle()['name'])[-1]:02d}"


def test_ranges_from_segments_inverts_segments_from_range():
    t = np.arange(0, 3000, 33)
    for rng, active in [((20, 50), (10, 70)), ((0, 40), (0, 60)), ((30, len(t) - 1), (5, len(t) - 1))]:
        segs = lb.segments_from_range(t, *rng, "tiger", active)
        assert collect.ranges_from_segments(t, segs, "tiger") == (rng, active)


def test_edit_saved_take_overwrites_labels_only(recorder):
    r = recorder
    stem = record_and_save(r, "tiger")
    before = np.load(collect.LANDMARKS_DIR / f"{stem}.npz")
    left, t = before["left"].copy(), before["t_ms"].copy()
    before.close()
    old_segs = lb.load_labels(collect.LABELS_DIR / f"{stem}.csv")
    rng, active = r.range, r.active

    r.handle_key(ord("e"))                   # opens the saved take of the selected gesture / angle
    assert r.state == "review" and r.editing() and r.take.stem == stem
    assert (r.range, r.active) == (rng, active) and r.range_source == "auto"
    assert len(r.take.jpgs) == len(r.take.poses)
    assert not r.unsaved()
    r.render_review()

    # Seal starts 3 frames earlier.
    r.handle_key(collect.KEY_SPACE)
    r.idx = rng[0] - 3
    r.handle_key(ord("["))
    assert r.unsaved()
    r.handle_key(13)                         # ENTER: save; no next take -> menu
    assert r.state == "menu" and r.take is None

    new_segs = lb.load_labels(collect.LABELS_DIR / f"{stem}.csv")
    assert new_segs != old_segs
    assert collect.ranges_from_segments(t, new_segs, "tiger") == ((rng[0] - 3, rng[1]), active)
    after = np.load(collect.LANDMARKS_DIR / f"{stem}.npz")
    assert np.array_equal(after["left"], left, equal_nan=True) and np.array_equal(after["t_ms"], t)
    assert json.loads(str(after["meta"]))["label_source"] == "manual"
    after.close()
    assert sorted(p.name for p in collect.LABELS_DIR.iterdir()) == [f"{stem}.csv"]   # no new take
    assert not list(collect.LANDMARKS_DIR.glob("*.tmp.npz"))


def test_edit_without_video_shows_skeleton(recorder):
    r = recorder
    stem = record_and_save(r, "tiger")
    (collect.RAW_DIR / f"{stem}.mp4").unlink()
    assert r.open_take(stem)
    assert r.take.jpgs == []
    canvas = r.render_review()
    assert canvas.shape == (480 + collect.TIMELINE_H, 640 + collect.PANEL_W, 3)
    assert r.replay_delay() > 0              # no camera to pace the replay


def test_edit_navigation_and_unsaved_guard(recorder):
    r = recorder
    a = record_and_save(r, "rat", 0)
    b = record_and_save(r, "rat", 0)
    c = record_and_save(r, "tiger", 1)
    assert r.saved_stems() == [a, b, c]

    csv_b = (collect.LABELS_DIR / f"{b}.csv").read_text()
    assert r.open_take(a)
    r.handle_key(ord("p"))                   # nothing before the first take
    assert r.take.stem == a
    r.handle_key(ord("n"))
    assert r.take.stem == b

    # Unsaved change: N must be pressed twice, any other key in between resets it.
    r.idx = r.range[1] + 2
    r.handle_key(ord("]"))
    r.handle_key(ord("n"))
    assert r.take.stem == b
    r.handle_key(ord("d"))
    r.handle_key(ord("n"))
    assert r.take.stem == b
    r.handle_key(ord("n"))
    assert r.take.stem == c and not r.unsaved()
    assert r.items[r.sel_item].name == "tiger" and r.sel_angle == 1    # menu follows the take
    assert (collect.LABELS_DIR / f"{b}.csv").read_text() == csv_b      # discarded, not saved

    # ENTER on b opens the next take; X does nothing; ESC (no changes) goes back to the menu.
    assert r.open_take(b)
    r.handle_key(13)
    assert r.take.stem == c
    r.handle_key(ord("x"))
    assert r.state == "review" and r.take.stem == c
    r.handle_key(collect.KEY_ESC)
    assert r.state == "menu" and r.take is None
    assert len(r.saved_stems()) == 3


def test_edit_mode_menu_space_opens_take(recorder):
    r = recorder
    stem = record_and_save(r, "tiger")
    canvas = r.render_offline_menu()
    assert canvas.shape == (480 + collect.TIMELINE_H, 640 + collect.PANEL_W, 3)
    r.handle_key(collect.KEY_SPACE)          # no camera: SPACE opens instead of recording
    assert r.state == "review" and r.take.stem == stem
    r.sel_item = 0
    r.handle_key(collect.KEY_ESC)
    r.handle_key(ord("e"))                   # rat has no saved take
    assert r.state == "menu"
