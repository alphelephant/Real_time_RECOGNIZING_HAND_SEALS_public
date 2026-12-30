# Tests that dataset.py matches frames to labels by time and maps them to classes.
import json

import numpy as np
import pytest

import features as ft
import labels as lb
from config import CLASSES
from dataset import class_index, load_dataset
from schema import Segment


def write_take(folder, stem, person):
    """4 frames at 0, 100, 200, 300 ms; the frame at 100 ms has no hand."""
    left = np.random.default_rng(0).uniform(0.3, 0.7, (4, 21, 3)).astype(np.float32)
    left[1] = np.nan
    meta = {"person": person, "image_w": 640, "image_h": 480}
    np.savez(folder / f"{stem}.npz", t_ms=np.array([0, 100, 200, 300]), meta=json.dumps(meta),
             left=left, right=np.full_like(left, np.nan))
    lb.save_labels(folder / f"{stem}.csv", [Segment(0, 200, "no_seal:nothing"),
                                            Segment(200, 300, "transition"), Segment(300, 301, "tiger")])


def test_class_index():
    assert class_index("no_seal:ya") == CLASSES.index("ya")
    assert class_index("no_seal:good") == CLASSES.index("good")
    assert class_index("no_seal:random") == class_index("no_seal:nothing") == CLASSES.index("no_seal")
    assert class_index("tiger") == CLASSES.index("tiger")
    assert len(CLASSES) == 16
    with pytest.raises(ValueError):
        class_index("tigre")


def test_frames_are_labelled_by_time(tmp_path):
    write_take(tmp_path, "p01_tiger_front_01", "p01")
    data = load_dataset(tmp_path, tmp_path)
    assert [CLASSES[i] for i in data.y] == ["no_seal", "transition", "tiger"]
    assert data.X.shape == (3, ft.FEATURE_DIM)
    assert list(data.person_id) == ["p01"] * 3


def test_person_filter_and_augment_copies(tmp_path):
    write_take(tmp_path, "p01_tiger_front_01", "p01")
    write_take(tmp_path, "p02_tiger_front_01", "p02")
    data = load_dataset(tmp_path, tmp_path, persons=["p02"], augment_copies=2)
    assert set(data.person_id) == {"p02"} and len(data.y) == 9


def test_missing_label_file_is_an_error(tmp_path):
    write_take(tmp_path, "p01_tiger_front_01", "p01")
    (tmp_path / "p01_tiger_front_01.csv").unlink()
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path, tmp_path)
