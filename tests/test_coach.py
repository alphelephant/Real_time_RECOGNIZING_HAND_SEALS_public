import numpy as np
import pytest

import coach
import guide
import verify as vf
from lesson import Lesson
from schema import HandPose
from tracker import SealTracker, TrackerConfig

RULES = [vf.Rule("wrist_dist", 1.0, 2.0, 0.5), vf.Rule("n_hands", 2, 2, 1e-6)]


def test_score_config_is_complete_and_sensible():
    """config/score.yaml (the one the app uses) has every setting of the tests' copy, and sane values."""
    from config import CONFIG_DIR
    real = coach.load_score_config(CONFIG_DIR / "score.yaml")
    pinned = coach.load_score_config(coach.SCORE_CONFIG)
    assert coach.SCORE_CONFIG.parent.name == "tests"                       # the tests score with their copy
    assert {k: set(v) for k, v in real.items()} == {k: set(v) for k, v in pinned.items()}
    f, g, j, sp, ls, r = (real[k] for k in ("frame", "grades", "jutsu", "speed", "lesson", "ranges"))
    for share in (f["w_rules"], f["w_worst"], f["placement_cap"], f["shape_cap"], sp["weight"]):
        assert 0 <= share <= 1
    assert f["full_iqr"] > 0 and f["verifier_window_ms"] > 0
    assert 0 < g["pass"] <= g["good"] <= 100 and 0 < ls["learn_score"] <= 100
    assert 0 < sp["fast_s"] < sp["slow_s"]
    assert all(j[k] >= 0 for k in j if k != "pose") and j["grace_ms"] > 0 and j["best_window_ms"] > 0
    assert j["pose"] in ("worst", "mean")
    assert all(ls[k] >= 0 for k in ("hold_ms", "pause_ms"))
    assert r["margin_iqr"] >= 0 and r["min_iqr"] > 0 and r["min_iqr_curl"] > 0
    assert r["min_frames"] >= 1 and r["min_persons"] >= 1


def test_score_full_partial_and_hints():
    good = coach.score([(RULES[0], 0.0, False), (RULES[1], 0.0, False)], [1.5, 2.0], 1.0)
    assert good.total == 100 and good.hints == [] and coach.grade(good.total) == "很好"
    half = coach.score([(RULES[0], 1.0, True), (RULES[1], 0.0, False)], [3.0, 2.0], 0.0)
    # rules: mean 0.75, worst 0.5 -> 0.5 * 0.75 + 0.5 * 0.5 = 0.625; the classifier unsure
    assert np.isclose(half.total, 60 * 0.625) and half.hints == ["Hands closer"]


def test_one_wrong_rule_is_not_averaged_away():
    many = [vf.Rule(f"tip_L_{f}", 0.0, 1.0, 0.5) for f in ("thumb", "index", "middle", "ring", "pinky")]
    detail = [(r, 0.0, False) for r in many[:-1]] + [(many[-1], 2.0, True)]   # one rule fully out
    s = coach.score(detail, [0.5] * 5, 1.0)
    assert coach.W_WORST == 0.5
    assert np.isclose(s.total, 100 * (0.6 * (0.5 * 0.8 + 0.5 * 0.0) + 0.4))     # 64: was 88 on the mean alone
    assert s.hints == ["Move left pinky closer to right hand"]


def test_unrecognised_pose_is_capped():
    s = coach.score([(RULES[0], 0.0, False), (RULES[1], 0.0, False)], [1.5, 2.0], 0.0)
    assert np.isclose(s.total, 60.0) and s.hints == [coach.UNSURE] and coach.grade(s.total) == "要修正"


def test_hands_out_of_place_cap_the_score():
    ok = [(RULES[0], 0.0, False), (RULES[1], 0.0, False)]
    apart = ([(RULES[0], 5.0, True)], [4.0])
    s = coach.score(ok, [1.5, 2.0], 1.0, apart)
    assert np.isclose(s.total, 40.0) and s.hints == ["Hands closer"]
    assert coach.score(ok, [1.5, 2.0], 1.0, ([(RULES[0], 0.0, False)], [1.5])).total == 100
    assert coach.score(ok, [1.5, 2.0], 1.0, ([(RULES[0], 0.0, False)], [np.nan])).total == 100


def test_a_finger_out_of_the_seal_shape_caps_the_score():
    ok = [(RULES[0], 0.0, False), (RULES[1], 0.0, False)]
    bent = vf.Rule("L_curl_index", 10.0, 60.0, 20.0)
    s = coach.score(ok, [1.5, 2.0], 1.0, None, ([(bent, 2.0, True)], [100.0]))   # 2 IQRs out: fully wrong
    assert np.isclose(s.total, 100 * coach.SHAPE_CAP) and s.hints == ["Straighten left index"]
    half = coach.score(ok, [1.5, 2.0], 1.0, None, ([(bent, 1.0, True)], [80.0]))
    assert np.isclose(half.total, 100 * (coach.SHAPE_CAP + (1 - coach.SHAPE_CAP) * 0.5))
    assert coach.score(ok, [1.5, 2.0], 1.0, None, ([(bent, 0.0, False)], [np.nan])).total == 100   # not seen
    apart = ([(RULES[0], 5.0, True)], [4.0])                       # out of place too: placement said first
    both = coach.score(ok, [1.5, 2.0], 1.0, apart, ([(bent, 2.0, True)], [100.0]))
    assert np.isclose(both.total, 40.0) and both.hints == ["Hands closer", "Straighten left index"]


def test_shape_ranges_cover_each_finger_of_the_recorded_seals():
    rng = np.random.default_rng(0)
    takes = []
    for person in ("p1", "p2", "p3"):
        h = rng.normal(0, 1, (40, 2, 21, 3))
        h[:, :, :, :2] += np.array([[[300.0, 200.0]], [[340.0, 200.0]]])          # two hands, side by side
        n = len(h)
        takes.append(vf.Take(f"{person}_rat_front_01", person, "front", "rat", np.arange(n) * 33, h, (640, 480),
                             np.full(n, vf.CLASSES.index("rat")), np.zeros(n, bool)))
    specs = coach.fit_shape(takes)
    assert list(specs) == ["rat"] and [r.feature for r in specs["rat"].rules] == list(coach.SHAPE)
    curl = next(r for r in specs["rat"].rules if r.feature == "L_curl_index")
    assert curl.scale >= coach.MIN_IQR_CURL and curl.lo < curl.hi
    assert coach.shape_path("models/seal_rules_wilor.yaml").name == "seal_shape_wilor.yaml"


def test_unmeasurable_rules_are_left_out():
    detail = [(RULES[0], 0.0, False), (RULES[1], 9.0, False)]
    one = coach.score(detail, [np.nan, 1.0], 0.5)
    assert one.measured == 1 and one.rules == 2 and one.hints == ["Show both hands"]
    assert coach.score(detail, [np.nan, np.nan], 1.0) is None
    assert coach.score([], [], 1.0) is None


def test_history_and_summary():
    h = coach.ScoreHistory(keep_ms=1000)
    for t, s in [(0, 10), (100, 80), (200, 90), (300, 100)]:
        h.push(t, "rat", s)
    assert h.of("rat", 100, 300) == 90 and h.of("ox", 0, 300) is None
    assert coach.summary(["子", "丑"], [95, 60]) == "平均 78 分，加強 丑 60"
    assert coach.summary(["子"], [95]) == "平均 95 分"
    assert coach.summary(["子"], [None]) == ""
    assert coach.summary(["子", "辰"], [95, None]) == "平均 95 分，辰 看不清楚"


def test_speed_score_runs_from_fast_to_slow_per_seal():
    assert (coach.FAST_S, coach.SLOW_S, coach.W_SPEED) == (1.0, 3.0, 0.15)
    assert coach.speed_score(4000, 4) == 100 and coach.speed_score(2000, 4) == 100    # 1 s a seal or faster
    assert coach.speed_score(8000, 4) == 50                                           # 2 s a seal
    assert coach.speed_score(12000, 4) == 0 and coach.speed_score(20000, 4) == 0      # 3 s a seal or slower
    assert coach.speed_score(18000, 9) == 50                                          # per seal, whatever the length


def test_jutsu_passes_on_its_seals_and_its_speed():
    assert coach.PASS_SCORE == 75 and coach.grade(74) == "要修正" and coach.grade(75) == "再調整"
    fast = 4000                                                    # 4 seals, 1 s each: speed 100
    s = coach.jutsu_score([95, 60, None, 90], fast)
    assert s.pose == 245 / 3 and s.speed == 100 and s.seconds == 4.0     # the unscored seal is left out
    assert np.isclose(s.total, 0.85 * 245 / 3 + 15) and s.passed
    assert coach.jutsu_score([70.2] * 4, fast).passed                   # 74.67 shows as 75: pass
    assert not coach.jutsu_score([69] * 4, fast).passed                 # 73.65 shows as 74: fail
    slow = coach.jutsu_score([85] * 4, 12000)                           # good seals, 3 s each: speed 0
    assert slow.speed == 0 and round(slow.total) == 72 and not slow.passed
    assert coach.jutsu_score([85] * 4, 6000).passed                     # 1.5 s each: speed 75 -> 83.5
    none = coach.jutsu_score([None, None], 20000)                       # nothing scored: no verdict
    assert none.total is None and none.pose is None and none.passed
    assert not coach.jutsu_score([90], 1000, pass_score=95).passed


def test_pose_by_worst_does_not_average_a_sloppy_seal_away():
    fast_sloppy = coach.jutsu_score([100, 100, 55, 100], 4000, pose_by="worst")   # 1 s a seal
    slow_correct = coach.jutsu_score([90, 88, 92, 90], 10000, pose_by="worst")    # 2.5 s a seal
    assert fast_sloppy.pose == 55 and not fast_sloppy.passed                     # 0.85 * 55 + 15 = 61.75
    assert slow_correct.pose == 88 and slow_correct.passed                       # 0.85 * 88 + 3.75 = 78.55
    assert coach.jutsu_score([100, 100, 55, 100], 4000, pose_by="mean").passed   # averaged: 88.75
    assert coach.jutsu_score([95, None, 70], 3000, pose_by="worst").pose == 70   # unscored seals left out


def test_best_score_is_the_best_sustained_stretch_of_the_hold():
    h = coach.ScoreHistory()
    for t in range(0, 1000, 50):                   # 50 at first, settles into 95 from 500 ms, one lucky 100
        h.push(t, "rat", 100 if t == 150 else (50 if t < 500 else 95))
    assert h.of("rat", 0, 150) == 50                # what the score was: start .. confirmation
    assert h.best("rat", 0, 950) == 95              # settled in, held for 300 ms
    assert h.best("rat", 0, 400) == 50              # the lucky frame alone does not count
    assert h.best("rat", 0, 200) == 50              # shorter than 300 ms: the median of all of it
    assert h.best("ox", 0, 950) is None


def _judge(scores_by_t, grace_ms=1000):
    """A two-seal jutsu: rat held 0-400 ms (score 90), then ox from 500 ms, confirmed at 650 ms,
    scored per frame by scores_by_t(t)."""
    from schema import MatchResult, SealEvent
    h = coach.ScoreHistory()
    for t in range(0, 500, 50):
        h.push(t, "rat", 90)
    judge = coach.JutsuJudge(h, grace_ms=grace_ms)
    result = MatchResult("X", [SealEvent("rat", 0, 150, 1.0), SealEvent("ox", 500, 650, 1.0)])
    return h, judge, result


def _hold_last(h, judge, score_at):
    """As in app.py: score ox's frame, then judge, with ox held all along. -> (verdict, t)."""
    t = 650
    while True:
        h.push(t, "ox", score_at(t))
        if (verdict := judge.update(t, t)) is not None:
            return verdict, t
        t += 50


def test_a_good_jutsu_passes_once_its_last_seal_has_settled():
    assert coach.SETTLE_MS == 700
    h, judge, result = _judge(None)
    for t in range(500, 650, 50):
        h.push(t, "ox", 92)
    judge.start(result)
    (got, score), t = _hold_last(h, judge, lambda t: 92)
    assert t == 500 + coach.SETTLE_MS                                 # not at confirmation (650)
    assert got is result and score.seals == [90, 92] and score.passed and judge.pending is None
    assert score.seconds == 0.65 and score.speed == 100              # rat's start .. ox's confirmation


def test_the_last_seal_is_not_scored_on_the_hands_still_arriving():
    # ox scores 60 while the hands come in (live, the verifier still sees the previous seal), 100 once
    # in place. At confirmation the jutsu already passes (0.85 * 75 + 15 = 78.75), and used to be
    # decided right there with ox at 60: now ox gets until SETTLE_MS into its hold.
    h, judge, result = _judge(None)
    for t in range(500, 650, 50):
        h.push(t, "ox", 60)
    judge.start(result)
    assert coach.jutsu_score(judge.scores(650), result.duration_ms).passed     # would have passed with ox 60
    (_, score), t = _hold_last(h, judge, lambda t: 60 if t < 800 else 100)
    assert t == 1200 and score.seals[1] == 100 and score.passed      # scored once settled


def test_the_last_seal_gets_time_to_be_fixed():
    h, judge, result = _judge(None)
    for t in range(500, 700, 50):
        h.push(t, "ox", 30)                       # (90 + 30) / 2 = 60 -> 66 with the speed: not yet
    judge.start(result)
    assert judge.update(650, 650) is None and judge.pending is result
    t = 700
    while True:                                     # still held, and now done right
        h.push(t, "ox", 95)
        if (verdict := judge.update(t, t)) is not None:
            break
        t += 50
    assert verdict[1].passed and verdict[1].seals[1] == 95 and t < 650 + 1000
    assert verdict[1].seconds == 0.65                 # the wait does not count as time


def test_the_verdict_fails_when_let_go_or_out_of_time_or_forced():
    for held, decided_at in [(700, 1000), (None, 1650)]:     # let go at 700 ms / held all along
        h, judge, result = _judge(None)
        judge.start(result)
        t = 650
        while True:                                          # as in app.py: score the frame, then judge
            h.push(t, "ox", 30)
            if (verdict := judge.update(t, held if held is not None else t)) is not None:
                break
            t += 50
        assert not verdict[1].passed and t == decided_at
    h, judge, result = _judge(None)
    h.push(650, "ox", 30)
    judge.start(result)
    assert judge.update(700, 700, force=True)[1].passed is False   # a new seal: decided now


def test_guide_pins_the_shape_to_the_wrist(tmp_path):
    shape = np.zeros((2, 21, 2))
    shape[:, :, 0] = np.array([-0.5, 0.5])[:, None]                # wrists one palm apart
    shape[:, 9, 1] = -1.0
    path = tmp_path / "ref.npz"
    np.savez(path, **{"rat/front": shape})
    g = guide.Guide(path)

    def hand(x, y):
        lm = np.zeros((21, 3), np.float32)
        lm[:, :2] = (x / 640, y / 480)
        lm[9, 1] = (y - 50) / 480
        return lm

    placed = g.place("rat", HandPose(t_ms=0, left=hand(200, 300), right=hand(250, 200)), (640, 480))
    off = [np.linalg.norm(placed[0, 0, :2] - (200, 300)), np.linalg.norm(placed[1, 0, :2] - (250, 200))]
    assert min(off) < 1e-3                                          # pinned to one of the two wrists
    assert np.allclose(placed[1, 0, :2] - placed[0, 0, :2], (50, 0), atol=1e-3)     # the other: where it belongs
    assert g.place("rat", HandPose(t_ms=1), (640, 480)).shape == (2, 21, 3)     # an old flat file: depth 0
    assert g.place("ox", HandPose(t_ms=2), (640, 480)) is None


def test_coach_mode_keys():
    m = coach.CoachMode(["rat", "ox", "tiger"], ["tiger", "rat"])
    assert not m.key("1") and m.seal is None                 # digits do nothing in the normal mode
    assert m.key("c") and m.active and m.seal is None        # C: the menu
    assert not m.key("2")                                    # ox cannot be scored
    assert m.key("3") and m.seal == "tiger"
    assert m.key("n") and m.seal == "rat"                    # skips ox, wraps around
    assert m.key("B") and m.seal == "tiger"
    assert m.key("m") and m.active and m.seal is None
    assert m.key("c") and not m.active


def test_coach_mode_jutsu_menu():
    table = {"a": ["rat", "ox"], "b": ["tiger"], "c": ["ox", "rat"]}
    m = coach.CoachMode(["rat", "ox", "tiger"], ["rat", "ox"], table)
    assert m.jutsus == ["a", "c"]                            # b needs a seal that cannot be scored
    m.key("c")
    assert m.key("j") and m.tab == "jutsu"
    assert not m.key("1") and m.seal is None                 # digits pick seals only in the seal menu
    assert m.key("n") and m.key("\r") and m.jutsu == "c"
    assert not m.key("n") and not m.key("\r")                # in a lesson these keys are the lesson's
    assert m.key("m") and m.jutsu is None and m.active
    assert m.key("j") and m.key("1") and m.seal == "rat"


def lesson_rig():
    history = coach.ScoreHistory()
    classes = ["rat", "ox", "no_seal"]
    lesson = Lesson("j", ["rat", "ox"], history, SealTracker(TrackerConfig(), classes=classes), 3000, 0)
    return lesson, history, classes


def run(lesson, history, classes, t, seal, total, frames=12):
    """frames of 50 ms showing seal, scored total; returns the new time and what happened."""
    seen = []
    for _ in range(frames):
        probs = np.eye(len(classes))[classes.index(seal)]
        if seal != "no_seal":
            history.push(t, seal, total)
        out = lesson.update(t, probs)
        seen += [out] if out else []
        t += 50
    return t, seen


def test_lesson_learn_needs_the_full_score():
    lesson, history, classes = lesson_rig()
    t, seen = run(lesson, history, classes, 0, "rat", 99.0)
    assert seen == [] and lesson.target == "rat"
    t, seen = run(lesson, history, classes, t, "rat", 100.0)
    assert seen == ["learned"] and lesson.target == "ox"
    assert lesson.key("n", t) and lesson.phase == "ready"            # skip
    assert lesson.learned == [100.0, None]


@pytest.mark.parametrize("total, verdict", [(90.0, "passed"), (50.0, "failed")])
def test_lesson_test_judges_the_whole_jutsu(total, verdict):
    lesson, history, classes = lesson_rig()
    lesson.test(0)
    t, seen = run(lesson, history, classes, 0, "rat", total)
    assert seen == [] and lesson.confirmed() == 1
    t, seen = run(lesson, history, classes, t, "ox", total, frames=40)
    assert seen == [verdict] and lesson.phase == "result" and len(lesson.scores) == 2
    assert lesson.result.seals == lesson.scores and lesson.result.passed == (verdict == "passed")
    assert lesson.key("\r", t) and lesson.phase == "test" and lesson.confirmed() == 0


def _preview(seal):
    return guide.Guide().place(seal, HandPose(t_ms=0, left=None, right=None), (640, 480))


def test_reference_shapes_have_depth():
    shape = _preview("tiger")
    assert shape.shape == (2, 21, 3) and np.ptp(shape[..., 2]) > 10      # WiLoR's depth, in pixels


def test_draw_guide_is_a_see_through_hand():
    shape = _preview("tiger")
    view = np.full((480, 640, 3), 120, np.uint8)
    before = view.copy()
    guide.draw_guide(view, shape)
    changed = (np.abs(view.astype(int) - before).max(axis=2) > 8)
    assert changed.sum() > 2000                                   # filled hands, not just lines
    assert not (view == np.array(guide.COLORS[0])).all(axis=2).any()   # nothing painted over solid
    again = before.copy()
    guide.draw_guide(again, shape)
    assert np.array_equal(view, again)                            # the same every time (no flicker)
    faded = before.copy()
    guide.draw_guide(faded, shape, alpha=0.5)
    assert 0 < np.abs(faded.astype(int) - before).sum() < np.abs(view.astype(int) - before).sum()
    flat = before.copy()
    guide.draw_guide(flat, shape[..., :2])                        # without depth it still draws
    assert (flat != before).any()


def test_draw_guide_survives_hands_off_the_picture():
    shape = _preview("rat")
    for shift in ((-2000, 0, 0), (0, 2000, 0), (600, 400, 0)):    # far outside, and half outside
        view = np.full((480, 640, 3), 120, np.uint8)
        guide.draw_guide(view, shape + shift)
        assert view.shape == (480, 640, 3)


@pytest.mark.parametrize("seal", ["tiger", "dragon", "rat", "bird"])
def test_motion_opens_then_closes_into_the_seal(seal):
    final = _preview(seal)
    bones = [(a, b) for chain in guide.FINGERS for a, b in zip(chain, chain[1:])]
    length = lambda h: np.array([[np.linalg.norm(h[s, b] - h[s, a]) for a, b in bones] for s in (0, 1)])
    for k in np.linspace(0, 1, 11):                               # no finger grows or shrinks on the way
        assert np.allclose(length(guide.pose_at(final, k)), length(final), rtol=1e-6)
    assert np.allclose(guide.pose_at(final, 1.0), final)
    start = guide.pose_at(final, 0.0)
    left, right = start[0], start[1]
    assert left[0, 0] - right[0, 0] > 2 * np.linalg.norm(final[0, 9] - final[0, 0])   # apart (unmirrored: left on the right)
    for slot, hand in enumerate(start):
        assert (hand[12, 1] < hand[0, 1])                         # fingers up
        assert not guide._back_to_camera(hand, slot, guide._hand_size(hand))   # palms to the camera
    assert (left[4, 0] - left[0, 0]) < 0 < (right[4, 0] - right[0, 0])          # thumbs towards the middle


def test_motion_loops_and_restarts():
    final = _preview("tiger")
    m = guide.GuideMotion()
    first, a0 = m.frame(final, 1000, "tiger")
    assert a0 == 0 and np.allclose(first, guide.pose_at(final, 0))            # fades in, open hands
    t = 1000 + guide.FADE_IN + guide.OPEN_HOLD + guide.MOVE + 10
    for t_ms in range(1100, t, 100):                                          # shown every frame (no gap)
        m.frame(final, t_ms, "tiger")
    seal, a1 = m.frame(final, t, "tiger")
    assert a1 == 1 and np.allclose(seal, final)                               # then the seal, held
    k, _ = m.phase(1000 + guide.CYCLE + guide.FADE_IN + 1)
    assert k == 0                                                             # and again
    for step in range(1, 30):                                                 # shown without a gap: keeps going
        m.frame(final, t + 100 * step, "tiger")
    assert m.start == 1000
    m.frame(final, t + 100 * 29 + guide.RESTART_GAP + 1, "tiger")             # hidden a while: starts over
    assert m.start == t + 100 * 29 + guide.RESTART_GAP + 1
    m.frame(final, m.start + 50, "rat")                                       # another seal: starts over
    assert m.start == m.last


def test_rat_has_the_left_index_and_middle_straight_inside_the_right_hand():
    def bend(h, chain):                                           # degrees, summed over the finger's joints
        v = [h[b] - h[a] for a, b in zip(chain, chain[1:])]
        return sum(np.degrees(np.arccos(np.clip(u @ w / np.linalg.norm(u) / np.linalg.norm(w), -1, 1)))
                   for u, w in zip(v, v[1:]))
    for angle, shape in guide.Guide().shapes["rat"].items():
        assert bend(shape[0], guide.FINGERS[1]) < 5 and bend(shape[0], guide.FINGERS[2]) < 5, angle
        assert bend(shape[1], guide.FINGERS[1]) > 45, angle                # the right hand is closed round them
    assert guide.hidden("rat") == [(0, 1), (0, 2)] and guide.hidden("ox") == []
    shape = _preview("rat")
    plain, dashed = (np.full((480, 640, 3), 120, np.uint8) for _ in range(2))
    guide.draw_guide(plain, shape)
    guide.draw_guide(dashed, shape, through=guide.hidden("rat"))
    assert (plain != dashed).any()                                # the hidden fingers are drawn on top
