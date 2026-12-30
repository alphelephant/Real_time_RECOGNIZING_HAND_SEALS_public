import numpy as np
import pytest

import verify as vf


def _hand(rng, n, x0, y0, scale=60.0):
    """Random but hand-like (N, 21, 3) hand in pixels around (x0, y0)."""
    base = rng.normal(0, 1, (21, 3)) * 0.6
    base[vf.WRIST] = 0
    base[9] = (0, -1, 0)                                 # palm length 1 before scaling
    h = base[None] * scale + rng.normal(0, 0.5, (n, 21, 3))
    h[..., 0] += x0
    h[..., 1] += y0
    return h


def _pair(rng, n=30, gap=100.0):
    return np.stack([_hand(rng, n, 300, 240), _hand(rng, n, 300 + gap, 240)], axis=1)


def test_features_ignore_position_and_size():
    rng = np.random.default_rng(0)
    h = _pair(rng)
    f, names = vf.frame_features(h)
    moved = h * 1.7
    moved[..., :2] += (55, -20)
    g, _ = vf.frame_features(moved)
    assert names == vf.feature_names()
    assert np.allclose(f, g, equal_nan=True, atol=1e-6)


def test_missing_hand_gives_nan_pair_features():
    rng = np.random.default_rng(1)
    h = _pair(rng, 5)
    h[:, 1] = np.nan
    f, names = vf.frame_features(h)
    assert (f[:, names.index("n_hands")] == 1).all()
    assert np.isnan(f[:, names.index("wrist_dist")]).all()
    assert not np.isnan(f[:, names.index("min_curl_index")]).any()      # either-hand features still work


def test_near_misses_change_what_they_should():
    rng = np.random.default_rng(2)
    n = 40
    take = vf.Take("p01_rat_front_01", "p01", "front", "rat", np.arange(n) * 33, _pair(rng, n, gap=80),
                   (640, 480), np.full(n, vf.CLASSES.index("rat")), np.zeros(n, bool))
    names = vf.feature_names()
    before, _ = vf.frame_features(take.hands)
    far = vf.frame_features(vf.near_misses(take, "far", rng, []))[0]
    assert (far[:, names.index("wrist_dist")] >= 3.4).all()
    one = vf.near_misses(take, "one_hand", rng, [])
    assert (np.isnan(one[:, :, 0, 0]).sum(1) == 1).all()
    flip = take._replace(hands=take.hands.copy())
    flip.hands[:, 1, :, 1] -= 80                              # right hand clearly higher
    f = vf.frame_features(flip.hands)[0][:, names.index("dy")]
    g = vf.frame_features(vf.near_misses(flip, "flip", rng, []))[0][:, names.index("dy")]
    assert np.allclose(g, -f)


def test_lift_moves_one_touching_fingertip_away():
    rng = np.random.default_rng(6)
    n = 30
    hands = _pair(rng, n, gap=300)                           # far apart: only the ring tips placed below touch
    for side, other in ((0, 1), (1, 0)):                     # ring tips rest on the other hand's wrist
        hands[:, side, 16] = hands[:, other, vf.WRIST] + (2.0, 0, 0)
    take = vf.Take("p01_rat_front_01", "p01", "front", "rat", np.arange(n) * 33, hands,
                   (640, 480), np.full(n, vf.CLASSES.index("rat")), np.zeros(n, bool))
    lifted = vf.near_misses(take, "lift", rng, [])
    assert lifted.shape == hands.shape
    changed = np.argwhere(np.abs(lifted - hands).max(axis=(0, 3)) > 1e-9)      # (hand, point) pairs that moved
    side = changed[0, 0]
    assert (changed[:, 0] == side).all() and sorted(changed[:, 1]) == [14, 15, 16]   # one ring finger, not its base
    palm = np.linalg.norm(hands[:, side, 9, :2] - hands[:, side, vf.WRIST, :2], axis=1)
    lift = np.linalg.norm(lifted[:, side, 16, :2] - hands[:, side, 16, :2], axis=1) / palm
    assert (lift >= vf.LIFT_DIST[0] - 1e-6).all() and (lift <= vf.LIFT_DIST[1] + 1e-6).all()
    assert np.allclose(lifted[..., 2], hands[..., 2])        # depth unchanged
    apart = take._replace(hands=_pair(rng, n, gap=400))      # nothing touches: no lift near misses
    assert len(vf.near_misses(apart, "lift", rng, [])) == 0


def test_floor_widens_a_too_narrow_range():
    rng = np.random.default_rng(7)
    who = np.repeat(["p1", "p2", "p3"], 50)
    v = 1.85 + rng.normal(0, 0.002, 150)                     # everyone almost the same
    lo, hi, _ = vf._range(v, who, margin=2.0)
    lo2, hi2, iqr2 = vf._range(v, who, margin=2.0, floor=0.05)
    assert hi - lo < 0.05 and hi2 - lo2 > 0.2 and iqr2 == 0.05
    assert not vf._inside(np.array([1.882]), lo, hi)[0] and vf._inside(np.array([1.882]), lo2, hi2)[0]


def test_fingertip_hints_say_which_way_to_move():
    assert vf.hint("tip_R_middle", True) == "Move right middle closer to left hand"
    assert vf.hint("tip_L_index", False) == "Move left index away from right hand"


def test_fit_spec_takes_consistent_useful_feature_only():
    """Feature 0: same range for everyone and negatives outside -> chosen.
    Feature 1: separates negatives too, but every person has its own range -> not chosen."""
    rng = np.random.default_rng(3)
    names = ["a", "b"]
    pos, who = [], []
    for k, p in enumerate(["p1", "p2", "p3"]):
        pos.append(np.column_stack([rng.normal(0, 1, 200), rng.normal(10 * k, 1, 200)]))
        who.append(np.full(200, p))
    pos, who = np.concatenate(pos), np.concatenate(who)
    neg = np.column_stack([rng.normal(8, 1, 300), rng.normal(-20, 1, 300)])
    spec, log = vf.fit_spec("x", pos, who, [neg], names)
    assert [r.feature for r in spec.rules] == ["a"]
    ok, hints = vf.check(spec, np.array([[0.0, 0.0], [8.0, 0.0], [np.nan, 0.0]]), names)
    assert ok.tolist() == [True, False, True]                 # NaN = cannot be measured, not a fail
    assert hints[0] is None and hints[1] is not None


def _three_persons(rng):
    """Feature a: consistent and separates the negatives. b: consistent, useless (negatives inside).
    c: consistent and separates the negatives too."""
    pos = np.concatenate([np.column_stack([rng.normal(0, 1, 200), rng.normal(0, 1, 200), rng.normal(0, 1, 200)])
                          for _ in range(3)])
    who = np.repeat(["p1", "p2", "p3"], 200)
    neg = np.column_stack([rng.normal(8, 1, 300), rng.normal(0, 1, 300), rng.normal(8, 1, 300)])
    return pos, who, [neg], ["a", "b", "c"]


def test_required_feature_comes_first_and_excluded_never():
    pos, who, neg, names = _three_persons(np.random.default_rng(8))
    chosen = [r.feature for r in vf.fit_spec("x", pos, who, neg, names)[0].rules]
    assert "b" not in chosen                                       # useless: not picked on its own
    spec, log = vf.fit_spec("x", pos, who, neg, names, require=["b"], exclude=["a"])
    features = [r.feature for r in spec.rules]
    assert features[0] == "b" and log[0]["required"] and "a" not in features
    assert not any(st["required"] for st in log[1:])
    assert vf.fit_spec("x", pos, who, neg, names, require=["b"], max_rules=1)[0].rules[0].feature == "b"
    with pytest.raises(ValueError, match="unknown features"):
        vf.fit_spec("x", pos, who, neg, names, require=["nope"])


def test_required_rule_that_costs_frames_does_not_stop_the_others():
    rng = np.random.default_rng(9)
    pos, who, neg, names = _three_persons(rng)
    pos[who == "p3", 1] += 3                                     # b: p3 mostly outside the others' range
    spec, log = vf.fit_spec("x", pos, who, neg, names, require=["b"])
    assert log[0]["required"] and log[0]["coverage_min"] < 0.5
    assert {"a", "c"} & {r.feature for r in spec.rules}          # the useful rules are still added


def test_per_seal_settings_file(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("rat:\n  require: [tip_R_middle]\n  margin: 1.0\nox:\n", encoding="utf-8")
    per_seal = vf.load_per_seal(path)
    common = {"margin": 2.0, "max_rules": 12}
    assert vf.seal_settings("rat", common, per_seal) == {"margin": 1.0, "max_rules": 12,
                                                         "require": ["tip_R_middle"], "exclude": []}
    assert vf.seal_settings("tiger", common, per_seal) == {**common, "require": [], "exclude": []}
    for text, msg in [("dragoon:\n  margin: 1\n", "not a seal"), ("rat:\n  requires: [n_hands]\n", "unknown settings"),
                      ("rat:\n  require: [tip_R_midle]\n", "unknown features"),
                      ("rat:\n  require: [n_hands]\n  exclude: [n_hands]\n", "both required and excluded")]:
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=msg):
            vf.load_per_seal(path)


def test_project_per_seal_settings_load():
    assert "tip_R_middle" in vf.load_per_seal()["rat"]["require"]


def test_hints_exist_for_every_feature():
    for name in vf.feature_names():
        for high in (True, False):
            assert vf.hint(name, high) and not vf.hint(name, high).startswith(name), name   # no fallback text


def test_save_load_and_live_verifier(tmp_path):
    names = vf.feature_names()
    spec = vf.Spec("rat", [vf.Rule("wrist_dist", 1.0, 2.0, 0.5), vf.Rule("n_hands", 2, 2, 1e-6)])
    path = tmp_path / "rules.yaml"
    vf.save_specs(path, {"rat": spec}, {"note": "test"})
    specs = vf.load_specs(path)
    assert [r.feature for r in specs["rat"].rules] == ["wrist_dist", "n_hands"]
    live = vf.LiveVerifier(specs, window_ms=100)
    rng = np.random.default_rng(5)
    close = _pair(rng, 1, gap=90)[0]          # wrist distance about 1.5 palm lengths
    far = _pair(rng, 1, gap=400)[0]
    for t in range(0, 200, 20):
        live.push(close, t)
    ok, detail = live.verify("rat")
    assert ok and live.verify("no_seal")[0] is None
    for t in range(200, 400, 20):              # the old close frames drop out of the window
        live.push(far, t)
    ok, detail = live.verify("rat")
    assert not ok and detail[0][1] > 0 and detail[0][2]      # wrist_dist above its range
    assert "wrist_dist" in names
