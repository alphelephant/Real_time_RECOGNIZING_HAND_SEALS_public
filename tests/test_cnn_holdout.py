# Tests cnn_holdout's variant parsing (the training itself is cnn.fit_many, tested in test_cnn).
import pytest

pytest.importorskip("torch")
import cnn
import cnn_holdout as ho


def test_variant_parsing():
    base = ho.make_config(cnn.TrainConfig(), ho.parse_pairs("negatives=2 side_lone_ignore=1 drop_hand_prob=0"))
    assert (base.negatives, base.side_lone_ignore, base.drop_hand_prob) == (2, 1, 0.0)
    v = ho.parse_variant("B2: lone_sources=all lone_whole=1", base, ["p01", "p02"])
    assert v.name == "B2" and v.landmarks == "wilor" and v.train == ["p01", "p02"]
    assert v.cfg.lone_whole == 1 and v.cfg.negatives == 2 and v.fixed_epochs is None
    f = ho.parse_variant("MP: landmarks=mediapipe train=p01,p06 epochs=5 save=models/x.pt", base, ["p01"])
    assert f.landmarks == "mediapipe" and f.train == ["p01", "p06"] and f.fixed_epochs == 5
    assert str(f.save).replace("\\", "/") == "models/x.pt"


@pytest.mark.parametrize("text", ["no colon", "X: landmarks=other", "X: nope=1", "X: save=a.pt", "X: lone_whole"])
def test_bad_variants_are_refused(text):
    with pytest.raises(SystemExit):
        ho.parse_variant(text, cnn.TrainConfig(), ["p01"])


def test_shared_hyperparameters_must_match():
    base = cnn.TrainConfig()
    a = ho.parse_variant("A: negatives=2", base, ["p01"])
    ho.check_shared([a, ho.parse_variant("B: lone_whole=1", base, ["p01"])])          # data only: fine
    with pytest.raises(SystemExit):
        ho.check_shared([a, ho.parse_variant("C: lr=0.01", base, ["p01"])])


def _fake_takes(persons):
    """Small synthetic takes (rat and tiger, front and left) for every person, plus the
    one-hand-only scoring copies cnn._load adds, so the whole pipeline runs without data files."""
    import numpy as np
    import features as ft
    from config import CLASSES
    from dataset import Sequence
    rng = np.random.default_rng(0)
    out = []
    for p in persons:
        for item in ("rat", "tiger"):
            for angle in ("front", "left"):
                n = 40
                left = rng.uniform(0.3, 0.5, (n, 21, 3)).astype(np.float32)
                right = rng.uniform(0.5, 0.7, (n, 21, 3)).astype(np.float32)
                X = ft.normalize_batch(left, right, (640, 480))
                y = np.full(n, CLASSES.index("transition"))
                y[10:30] = CLASSES.index(item)
                t = np.arange(n, dtype=np.int64) * 50
                for copy in (0, 1, cnn.EVAL_ONLY):
                    out.append(Sequence(f"{p}_{item}_{angle}_01", p, t, X, y, np.ones(n, bool),
                                        np.zeros(n, bool), copy))
    return out


def test_run_end_to_end_on_fake_data(tmp_path, monkeypatch):
    monkeypatch.setattr(cnn, "_load", lambda cfg, persons, landmarks_dir: _fake_takes(persons))
    base = ho.make_config(cnn.TrainConfig(), ho.parse_pairs("epochs=2 batch=32 negatives=1 negative_modes=keep_first,swap"))
    variants = [ho.parse_variant("A: lone_sources=all", base, ["p01", "p02"]),
                ho.parse_variant("MP: landmarks=mediapipe", base, ["p01", "p02"]),
                ho.parse_variant(f"F: train=p01,p02,p03 epochs=1 save={tmp_path / 'f.pt'}", base, ["p01"])]
    results = ho.run(variants, ["p01", "p03"], "cpu", log=lambda m: None)
    for name in ("A", "MP"):
        r = results[name]
        assert 1 <= r["best_epoch"] <= 2 and len(r["val_curve"]) == 2
        assert {"macro_f1_front", "macro_f1_side", "tiger_as_ram", "one_hand_whole_fp_front"} <= set(r["scores"])
    assert results["F"]["final"] and (tmp_path / "f.pt").exists()
    stream = cnn.load_stream(tmp_path / "f.pt")
    assert stream.info["landmarks"] == "wilor" and stream.info["persons"] == ["p01", "p02", "p03"]
    assert set(results["A"]["scores"]["per_person"]) == {"p01", "p03"}
    assert "| A |" in ho.table(results) and "| F |" not in ho.table(results) and "F1 front p03" in ho.table(results)
