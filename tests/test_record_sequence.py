# Tests record_sequence.py without a camera: script loading, guide strip, file names and saved format.
import json

import numpy as np
import pytest

import record_sequence as rs
from config import SEALS
from schema import HandPose


def test_script_jutsu_exist_and_cover_all_seals():
    script = rs.load_script()
    seals = {s for it in script["jutsu"] for s in it["seals"]}
    assert seals == set(SEALS)
    assert all(it["id"].isalnum() and it["id"].islower() for it in script["jutsu"])


def test_every_seal_has_a_guide_picture():
    missing = [s for s in SEALS if not (rs.GUIDE_DIR / f"{s}.jpg").exists()]
    assert missing == []


def test_guide_strip_size():
    strip = rs.guide_strip(["snake", "ram", "monkey", "boar", "horse", "tiger"], 640)
    assert strip.shape[1:] == (640, 3) and 60 < strip.shape[0] <= rs.STRIP_MAX_H and strip.dtype == np.uint8
    assert strip.std() > 10                       # pictures were drawn, not just background


def test_guide_flip_mirrors_the_pictures():
    a = rs.guide_strip(["ox"], 200, flip=False)
    b = rs.guide_strip(["ox"], 200, flip=True)
    assert a.shape == b.shape and not np.array_equal(a, b)


def test_m_key_toggles_guide_flip(recorder):
    recorder.state = "menu"
    recorder.handle_key(ord("m"))
    assert recorder.guide_flip is False
    recorder.handle_key(ord("m"))
    assert recorder.guide_flip is True


def test_display_name_has_no_odd_dots():
    assert rs.display_name("火遁‧豪火球") == rs.display_name("火遁·豪火球") == "火遁・豪火球"


def test_stem_and_saved_takes(tmp_path):
    assert rs.stem_for("p04", "fireball", "front", 3) == "p04_seq_fireball_front_03"
    for n in (1, 2, 5):
        (tmp_path / f"{rs.stem_for('p04', 'fireball', 'front', n)}.npz").write_bytes(b"")
    (tmp_path / "p04_seq_fireball_left_01.npz").write_bytes(b"")
    assert rs.saved_takes("p04", "fireball", "front", tmp_path) == [1, 2, 5]


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    """A SequenceRecorder without camera / tracker, writing into tmp_path."""
    monkeypatch.setattr(rs, "SEQ_RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(rs, "SEQ_LANDMARKS_DIR", tmp_path / "landmarks")
    (tmp_path / "raw").mkdir()
    (tmp_path / "landmarks").mkdir()
    r = rs.SequenceRecorder.__new__(rs.SequenceRecorder)
    r.person, r.script = "p99", rs.load_script()
    r.items, r.angles = r.script["jutsu"], r.script["angles"]
    r.sel_item, r.sel_angle, r.state = 2, 0, "review"
    r.text = rs.TextDrawer()
    r.guide_flip = True
    r.message, r.message_until, r.pending_delete = "", 0.0, None
    r.t0_unix = 1.0
    rng = np.random.default_rng(0)
    hand = rng.uniform(0.3, 0.7, (21, 3)).astype(np.float32)
    r.frames = [np.full((120, 160, 3), i, np.uint8) for i in range(12)]
    r.t_ms = [1000 + 40 * i for i in range(12)]
    r.poses = [HandPose(t, left=hand if i % 3 else None, right=hand) for i, t in enumerate(r.t_ms)]
    return r


def test_save_writes_video_and_landmarks_like_collect(recorder, tmp_path):
    recorder.save()
    stem = "p99_seq_" + recorder.items[2]["id"] + "_front_01"
    assert (tmp_path / "raw" / f"{stem}.mp4").exists()
    with np.load(tmp_path / "landmarks" / f"{stem}.npz") as z:
        assert z["t_ms"][0] == 0 and len(z["t_ms"]) == 12                     # relative to the first frame
        assert z["left"].shape == (12, 21, 3) and np.isnan(z["left"][0]).all()
        meta = json.loads(str(z["meta"]))
    assert meta["seals"] == recorder.items[2]["seals"] and meta["kind"] == "sequence"
    assert meta["image_w"] == 160 and meta["mirrored"] is False and meta["person"] == "p99"
    import cv2
    cap = cv2.VideoCapture(str(tmp_path / "raw" / f"{stem}.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 12                      # extract_wilor needs equal counts
    recorder.save()
    assert rs.saved_takes("p99", recorder.items[2]["id"], "front", tmp_path / "landmarks") == [1, 2]


def test_delete_needs_confirmation(recorder, tmp_path):
    recorder.save()
    recorder.state = "menu"
    recorder.handle_key(ord("u"))
    assert recorder.pending_delete
    recorder.handle_key(ord("n"))                                             # anything but Y keeps it
    assert rs.saved_takes("p99", recorder.items[2]["id"], "front", tmp_path / "landmarks") == [1]
    recorder.handle_key(ord("u"))
    recorder.handle_key(ord("y"))
    assert rs.saved_takes("p99", recorder.items[2]["id"], "front", tmp_path / "landmarks") == []


def test_compose_draws_a_screen(recorder):
    canvas = recorder.compose(recorder.frames[5], recorder.poses[5], "status", (255, 255, 255))
    assert canvas.shape[1:] == (160, 3) and canvas.shape[0] > 120


def test_mistakes_come_after_the_jutsu_and_are_valid():
    items = rs.load_script()["jutsu"]
    bad = [it for it in items if it["mistake"]]
    good = [it for it in items if not it["mistake"]]
    assert bad and items[:len(good)] == good                                  # menu: jutsu first, then mistakes
    for it in bad:
        m = it["mistake"]
        assert it["key"] == f"{it['id']}-{m['id']}" and m["say"]
        assert m["seal"] is None or m["seal"] in it["seals"]
    assert len({it["key"] for it in items}) == len(items)


def test_mistake_take_has_its_own_file_and_meta(recorder, tmp_path):
    i = next(k for k, it in enumerate(recorder.items) if it["mistake"] and it["mistake"]["seal"])
    recorder.sel_item = i
    it = recorder.items[i]
    canvas = recorder.compose(recorder.frames[5], recorder.poses[5], "status", (255, 255, 255))
    assert canvas.shape[1:] == (160, 3)
    recorder.save()
    stem = f"p99_seq_{it['key']}_front_01"
    with np.load(tmp_path / "landmarks" / f"{stem}.npz") as z:
        meta = json.loads(str(z["meta"]))
    assert meta["mistake"] == it["mistake"] and meta["jutsu_id"] == it["id"]
    assert rs.saved_takes("p99", it["id"], "front", tmp_path / "landmarks") == []   # not counted as correct


def test_guide_strip_marks_the_seal_to_get_wrong():
    plain = rs.guide_strip(["dog", "horse", "bird"], 600)
    marked = rs.guide_strip(["dog", "horse", "bird"], 600, mark=2)
    assert plain.shape == marked.shape and not np.array_equal(plain, marked)
