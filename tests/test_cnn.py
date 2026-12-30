# Tests for cnn.py: causal resampled windows.
import numpy as np
import pytest

from cnn import build_windows, sample_index, window_offsets
from dataset import Sequence, flatten_sequences

D = 5


def make_seq(t_ms, person="p01", has_hand=None, y=None, ignore=None):
    t = np.asarray(t_ms, dtype=np.int64)
    n = len(t)
    X = np.arange(1, n + 1, dtype=np.float32)[:, None].repeat(D, axis=1)   # row i is all i+1
    has_hand = np.ones(n, bool) if has_hand is None else np.asarray(has_hand)
    X[~has_hand] = 0
    y = np.zeros(n, np.int64) if y is None else np.asarray(y)
    ignore = np.zeros(n, bool) if ignore is None else np.asarray(ignore)
    return Sequence("s", person, t, X, y, has_hand, ignore, 0)


def test_window_offsets():
    assert list(window_offsets(500, 20)) == [-450, -400, -350, -300, -250, -200, -150, -100, -50, 0]
    assert list(window_offsets(300, 20)) == [-250, -200, -150, -100, -50, 0]
    assert list(window_offsets(100, 30)) == [-67, -33, 0]
    with pytest.raises(ValueError):
        window_offsets(10, 20)


def test_sample_index_is_causal():
    t = np.array([0, 70, 130])
    assert list(sample_index(t, [-1, 0, 69, 70, 129, 500])) == [-1, 0, 0, 1, 1, 2]


def test_windows_resample_and_pad_with_zero():
    # 15 fps: frames every ~67 ms; at 20 Hz some frames repeat, before t=0 is zero.
    s = make_seq([0, 67, 133, 200])
    w = build_windows([s], window_ms=200, hz=20)          # offsets -150 -100 -50 0
    x = w.inputs(np.arange(4))                             # (4, D, 4); values = frame number
    assert x.shape == (4, D, 4)
    assert list(x[3, 0]) == [1, 2, 3, 4]                   # t=200: samples 50,100,150,200 -> frames 0,1,2,3
    assert list(x[1, 0]) == [0, 0, 1, 2]                   # t=67: -83,-33 -> pad; 17 -> 0; 67 -> 1
    assert list(x[0, 0]) == [0, 0, 0, 1]


def test_only_frames_with_hand_and_label_but_history_keeps_no_hand():
    s = make_seq([0, 50, 100, 150], has_hand=[True, False, True, True], y=[0, 0, -1, 3])
    w = build_windows([s], window_ms=150, hz=20)           # offsets -100 -50 0
    assert list(w.t_ms) == [0, 150] and list(w.y) == [0, 3]
    assert list(w.inputs(np.array([1]))[0, 0]) == [0, 3, 4]   # the no-hand frame at 50 ms is 0


def test_windows_of_two_takes_do_not_mix():
    a, b = make_seq([0, 50, 100], "p01"), make_seq([0, 50, 100], "p02")
    b = b._replace(X=b.X + 10)
    w = build_windows([a, b], window_ms=150, hz=20)
    assert list(w.person) == ["p01"] * 3 + ["p02"] * 3 and list(w.take) == [0, 0, 0, 1, 1, 1]
    assert list(w.inputs(np.array([3]))[0, 0]) == [0, 0, 11]   # b's first frame: no history from a


@pytest.mark.parametrize("k_ms", [50, 300, 500])
def test_model_output_shape(k_ms):
    torch = pytest.importorskip("torch")
    from cnn import SealCNN
    from config import CLASSES
    from features import FEATURE_DIM
    k = len(window_offsets(k_ms))
    model = SealCNN().eval()
    assert model(torch.zeros(3, FEATURE_DIM, k)).shape == (3, len(CLASSES))


def test_class_weights_skip_ignored_and_missing():
    from cnn import IGNORE_INDEX, class_weights
    w = class_weights(np.array([0, 0, 0, 1, IGNORE_INDEX, IGNORE_INDEX]), n_classes=3)
    assert w[2] == 0 and w[1] == pytest.approx(3 * w[0])


def test_transition_modes_and_merged_scores():
    from cnn import IGNORE_INDEX, TrainConfig, macro_f1, seal_fp_on_transition, targets
    from config import CLASSES
    tr, ns, tiger = CLASSES.index("transition"), CLASSES.index("no_seal"), CLASSES.index("tiger")
    s = make_seq([0, 50, 100, 150], y=[ns, tr, tr, tiger], ignore=[False, False, True, False])
    w = build_windows([s], 100)
    assert list(targets(w, "class")) == [ns, tr, IGNORE_INDEX, tiger]
    assert list(targets(w, "merge")) == [ns, ns, IGNORE_INDEX, tiger]
    assert list(targets(w, "drop")) == [ns, IGNORE_INDEX, IGNORE_INDEX, tiger]
    with pytest.raises(ValueError):
        TrainConfig(transition="nope")

    y = np.array([ns, tr, tr, tiger])
    ign = np.array([False, False, True, False])
    # no_seal <-> transition swaps do not count in the merged score; the ignored frame never counts.
    pred = np.array([tr, ns, tiger, tiger])
    # (absent classes score 0 in the macro average: 2 perfect classes out of 15)
    assert macro_f1(y, pred, ign) == pytest.approx(2 / 15)
    assert macro_f1(y, pred, ign, merged=False) < 2 / 16
    assert seal_fp_on_transition(y, pred, ign) == 0.0
    assert seal_fp_on_transition(y, np.array([ns, tiger, ns, tiger]), ign) == 1.0


def test_fit_learns_a_trivial_task():
    """Two classes told apart by the sign of feature 0; ignored frames carry wrong labels."""
    pytest.importorskip("torch")
    from cnn import TrainConfig, fit, predict_windows
    from features import FEATURE_DIM
    rng = np.random.default_rng(0)
    seqs = []
    for i in range(6):
        n = 40
        y = np.full(n, i % 2, dtype=np.int64)
        X = rng.normal(0, 0.1, (n, FEATURE_DIM)).astype(np.float32)
        X[:, 0] += 1 if i % 2 else -1
        ignore = np.zeros(n, bool)
        ignore[:5] = True
        y_noisy = y.copy()
        y_noisy[:5] = 1 - y[:5]
        seqs.append(Sequence("s", "p01", np.arange(n) * 50, X, y_noisy, np.ones(n, bool), ignore, 0))
    w = build_windows(seqs, 200)
    cfg = TrainConfig(window_ms=200, channels=8, layers=2, batch=32)
    model, curve = fit(w, cfg, epochs=20, device="cpu", val=w)
    assert len(curve) == 20
    pred = predict_windows(model, w, "cpu").argmax(1)
    assert (pred[~w.ignore] == w.y[~w.ignore]).all()


def test_last_step_matches_flatten_sequences():
    a = make_seq([0, 40, 90, 130], has_hand=[True, False, True, True], y=[1, 1, 2, -1],
                 ignore=[False, False, True, False])
    b = make_seq([0, 100, 200], "p02", y=[4, 5, 6])
    seqs = [a, b]
    w = build_windows(seqs, window_ms=500, hz=20)
    data, ign = flatten_sequences(seqs)
    np.testing.assert_array_equal(w.inputs(np.arange(len(w.y)))[:, :, -1], data.X)
    np.testing.assert_array_equal(w.y, data.y)
    np.testing.assert_array_equal(w.person, data.person_id)
    np.testing.assert_array_equal(w.ignore, ign)


def _random_take(rng, n=80):
    """Irregular frame times (13-30 fps) and some frames without hands."""
    from features import FEATURE_DIM
    t = np.cumsum(rng.integers(33, 77, n)) - 33
    has_hand = rng.random(n) > 0.2
    X = rng.normal(0, 1, (n, FEATURE_DIM)).astype(np.float32)
    X[~has_hand] = 0
    return Sequence("s", "p01", t.astype(np.int64), X, np.zeros(n, np.int64), has_hand, np.zeros(n, bool), 0)


@pytest.mark.parametrize("window_ms", [50, 300, 500])
def test_stream_matches_batch_windows(window_ms):
    torch = pytest.importorskip("torch")
    from cnn import CNNStream, SealCNN, predict_windows
    torch.manual_seed(0)
    model = SealCNN().eval()
    s = _random_take(np.random.default_rng(window_ms))
    expected = predict_windows(model, build_windows([s], window_ms), "cpu")

    stream = CNNStream(model, window_ms)
    got = []
    for x, t, hand in zip(s.X, s.t_ms, s.has_hand):
        if hand:
            got.append(stream.predict_proba(x, t))
        else:
            stream.push(x, t)
    np.testing.assert_allclose(np.array(got), expected, atol=1e-5)
    assert len(stream._t) <= len(window_offsets(window_ms)) + 1     # buffer stays small


def test_stream_reset_and_time_order():
    pytest.importorskip("torch")
    from cnn import CNNStream, SealCNN, predict_windows
    from features import FEATURE_DIM
    model = SealCNN().eval()
    stream = CNNStream(model, 300)
    x = np.ones(FEATURE_DIM, np.float32)
    stream.push(x, 1000)
    with pytest.raises(ValueError):
        stream.push(x, 900)
    stream.reset()
    first = stream.predict_proba(x, 900)        # after reset: nothing before -> zero history
    s = Sequence("s", "p01", np.array([0]), x[None], np.zeros(1, np.int64), np.ones(1, bool), np.zeros(1, bool), 0)
    np.testing.assert_allclose(first, predict_windows(model, build_windows([s], 300), "cpu")[0], atol=1e-5)


def test_save_and_load_stream(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import cnn
    from features import FEATURE_DIM
    cfg = cnn.TrainConfig(window_ms=300, channels=16, layers=2)
    model = cnn.make_model(cfg).eval()
    cnn.save_model(tmp_path / "m.pt", model, cfg, extra={"note": "test"})
    stream = cnn.load_stream(tmp_path / "m.pt")
    x = np.random.default_rng(0).normal(size=FEATURE_DIM).astype(np.float32)
    np.testing.assert_allclose(stream.predict_proba(x, 0), cnn.CNNStream(model, 300).predict_proba(x, 0), atol=1e-6)

    monkeypatch.setattr(cnn, "FEATURE_VERSION", cnn.FEATURE_VERSION + 1)
    with pytest.raises(ValueError, match="FEATURE_VERSION"):
        cnn.load_stream(tmp_path / "m.pt")


def _two_hand_take(stem="p01_rat_front_01"):
    import features as ft
    from config import CLASSES
    rng = np.random.default_rng(3)
    n = 6
    left = rng.uniform(0.3, 0.5, (n, 21, 3)).astype(np.float32)
    right = rng.uniform(0.5, 0.7, (n, 21, 3)).astype(np.float32)
    right[0] = np.nan                                    # frame 0: only the left hand
    X = ft.normalize_batch(left, right, (640, 480))
    rat = CLASSES.index("rat")
    y = np.array([rat, rat, rat, rat, CLASSES.index("transition"), rat])
    ignore = np.array([False, False, False, False, False, True])
    return Sequence(stem, "p01", np.arange(n) * 50, X, y, np.ones(n, bool), ignore, 0), left, right


@pytest.mark.parametrize("mode,keep", [("keep_first", "left"), ("keep_second", "right")])
def test_lone_hand_version_matches_normalize(mode, keep):
    import features as ft
    from cnn import lone_hand_version
    from config import CLASSES
    s, left, right = _two_hand_take()
    neg = lone_hand_version(s, mode, np.random.default_rng(0))
    missing = np.full_like(left, np.nan)
    expected = ft.normalize_batch(left if keep == "left" else missing,
                                  right if keep == "right" else missing, (640, 480))
    np.testing.assert_allclose(neg.X[1:], expected[1:], atol=1e-6)
    np.testing.assert_array_equal(neg.X[0], s.X[0])                  # one-hand frame unchanged
    ns = CLASSES.index("no_seal")
    assert list(neg.y) == [-1, ns, ns, ns, -1, -1]                     # only held two-hand frames
    assert not neg.ignore.any() and neg.copy == -1


def test_lone_hand_far_moves_only_the_relation():
    from cnn import FAR_RANGE, lone_hand_version
    s, _, _ = _two_hand_take()
    neg = lone_hand_version(s, "far", np.random.default_rng(0))
    np.testing.assert_array_equal(neg.X[1:, :120], s.X[1:, :120])
    d = neg.X[1:, 122]
    assert np.all(d == d[0]) and FAR_RANGE[0] <= d[0] <= FAR_RANGE[1]
    np.testing.assert_allclose(np.hypot(neg.X[1:, 120], neg.X[1:, 121]), d, rtol=1e-5)


def test_negatives_only_from_source_seals():
    from cnn import lone_hand_negatives
    rat, _, _ = _two_hand_take("p01_rat_front_01")
    tiger = rat._replace(stem="p01_tiger_front_01")
    negs = lone_hand_negatives([rat, tiger], 2, np.random.default_rng(0))
    assert len(negs) == 2 and all(n.stem == "p01_rat_front_01" for n in negs)


def test_class_weight_power():
    from cnn import class_weights
    y = np.array([0, 0, 0, 1])
    full, half, none = (class_weights(y, 3, p) for p in (1.0, 0.5, 0.0))
    assert full[1] == pytest.approx(3 * full[0]) and half[1] == pytest.approx(3 ** 0.5 * half[0])
    assert list(none) == [1.0, 1.0, 0.0]


def test_swap_replaces_one_hand_with_another_seals_hand():
    from cnn import lone_hand_negatives, lone_hand_version, swap_donors
    from config import CLASSES
    rat, _, _ = _two_hand_take("p01_rat_front_01")
    dog, _, _ = _two_hand_take("p01_dog_front_01")
    shifted = dog.X.copy()
    shifted[:, :120] += 0.5                                         # hand shapes only, not the flags
    dog = dog._replace(X=shifted, y=np.where(dog.y == CLASSES.index("rat"), CLASSES.index("dog"), dog.y))
    donors = swap_donors([rat, dog])
    assert set(donors) == {"rat", "dog"} and donors["dog"][0].shape == (4, 2, 60)  # frames 1-4 held + both hands
    neg = lone_hand_version(rat, "swap", np.random.default_rng(0), donors)
    changed0 = not np.allclose(neg.X[1:, :60], rat.X[1:, :60])
    changed1 = not np.allclose(neg.X[1:, 60:120], rat.X[1:, 60:120])
    assert changed0 != changed1                                    # exactly one hand replaced
    side = slice(0, 60) if changed0 else slice(60, 120)
    donor_rows = donors["dog"][0][:, 0 if changed0 else 1]
    assert all(any(np.allclose(r, d) for d in donor_rows) for r in neg.X[1:, side])
    np.testing.assert_array_equal(neg.X[:, 120:], rat.X[:, 120:])   # relation and flags kept
    with pytest.raises(ValueError):
        lone_hand_version(rat, "swap", np.random.default_rng(0), {"rat": donors["rat"]})
    assert len(lone_hand_negatives([rat, dog], 3, np.random.default_rng(0), ("swap",))) == 6


def test_negative_modes_config():
    from cnn import TrainConfig
    assert TrainConfig().modes() == ("keep_first", "keep_second", "far")
    assert "swap" in TrainConfig(negative_modes="keep_first,swap").modes()
    with pytest.raises(ValueError):
        TrainConfig(negative_modes="keep_first,nope")


def test_stacked_model_equals_its_extracted_models():
    """Each group of StackedSealCNN computes exactly what its extracted SealCNN computes."""
    torch = pytest.importorskip("torch")
    from cnn import StackedSealCNN
    from features import FEATURE_DIM
    torch.manual_seed(0)
    stack = StackedSealCNN(3, channels=8, layers=2)
    stack.train()
    for _ in range(3):                      # move the BatchNorm statistics away from their start
        stack(torch.randn(16, 3 * FEATURE_DIM, 6))
    stack.eval()
    x = torch.randn(5, 3, FEATURE_DIM, 6)
    out = stack(x.reshape(5, 3 * FEATURE_DIM, 6))
    for m in range(3):
        single = stack.extract(m)
        assert torch.allclose(single(x[:, m]), out[:, m], atol=1e-5)


def test_fit_many_learns_each_task_with_its_own_epochs():
    """Two training sets with opposite labels; each model learns its own one."""
    pytest.importorskip("torch")
    from cnn import TrainConfig, fit_many, predict_windows
    from features import FEATURE_DIM
    rng = np.random.default_rng(0)
    sets = []
    for flip in (0, 1):
        seqs = []
        for i in range(6):
            n = 40
            X = rng.normal(0, 0.1, (n, FEATURE_DIM)).astype(np.float32)
            X[:, 0] += 1 if i % 2 else -1
            y = np.full(n, (i + flip) % 2, dtype=np.int64)
            seqs.append(Sequence("s", "p01", np.arange(n) * 50, X, y, np.ones(n, bool), np.zeros(n, bool), 0))
        sets.append(build_windows(seqs, 200))
    cfg = TrainConfig(window_ms=200, channels=8, layers=2, batch=32)
    models, curves = fit_many(sets, cfg, [20, 12], "cpu", vals=sets)
    assert [len(c) for c in curves] == [20, 12]
    for model, w in zip(models, sets):
        assert (predict_windows(model, w, "cpu").argmax(1) == w.y).mean() > 0.95


def test_side_lone_ignore_and_angles():
    from cnn import TrainConfig, side_lone_ignored
    from config import CLASSES
    s, _, _ = _two_hand_take("p01_dog_left_01")   # frame 0: one hand; frame 5 already ignored
    s = s._replace(y=np.full(len(s.y), CLASSES.index("dog")))
    X = s.X.copy()
    X[1:3, -1] = 0                              # frames 1, 2: only one hand too
    s = s._replace(X=X)
    assert side_lone_ignored(s).ignore.tolist() == [True, True, True, False, False, True]
    front = s._replace(stem="p01_dog_front_01")
    assert (side_lone_ignored(front).ignore == front.ignore).all()
    assert TrainConfig(angles="front").angle_list() == ("front",)
    with pytest.raises(ValueError):
        TrainConfig(angles="top")


def test_seal_lists_default_to_mediapipe_choices_and_accept_all():
    from cnn import LONE_HAND_SOURCES, TWO_HAND_SEALS, TrainConfig, lone_hand_negatives, side_lone_ignored
    from config import SEALS
    cfg = TrainConfig()
    assert cfg.lone_list() == tuple(LONE_HAND_SOURCES) and cfg.two_hand_list() == tuple(TWO_HAND_SEALS)
    cfg = TrainConfig(lone_sources="all", two_hand_seals="all")
    assert cfg.lone_list() == tuple(SEALS) == cfg.two_hand_list()
    with pytest.raises(ValueError):
        TrainConfig(lone_sources="rat,nope")

    rat, _, _ = _two_hand_take("p01_rat_front_01")
    tiger = rat._replace(stem="p01_tiger_front_01")
    negs = lone_hand_negatives([rat, tiger], 1, np.random.default_rng(0), sources=cfg.lone_list())
    assert sorted(n.stem for n in negs) == ["p01_rat_front_01", "p01_tiger_front_01"]

    from config import CLASSES
    side_tiger, _, _ = _two_hand_take("p01_tiger_left_01")
    side_tiger = side_tiger._replace(y=np.where(side_tiger.y == CLASSES.index("rat"), CLASSES.index("tiger"),
                                                side_tiger.y))
    assert (side_lone_ignored(side_tiger).ignore == side_tiger.ignore).all()        # tiger not in the default
    assert side_lone_ignored(side_tiger, cfg.two_hand_list()).ignore[0]            # frame 0 has one hand


def test_evaluate_scores_and_confusion_share():
    from cnn import confusion_share
    from config import CLASSES
    t, r = CLASSES.index("tiger"), CLASSES.index("ram")
    y = np.array([t, t, t, t, r, r])
    pred = np.array([r, t, r, t, r, t])
    ignore = np.array([False, False, False, True, False, False])
    assert confusion_share(y, pred, ignore, "tiger", "ram") == pytest.approx(2 / 3)
    assert confusion_share(y, pred, ignore, "ram", "tiger") == pytest.approx(1 / 2)
    assert np.isnan(confusion_share(y, pred, ignore, "dog", "ram"))
