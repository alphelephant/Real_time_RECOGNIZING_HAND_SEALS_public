import numpy as np

import eval_sequences as E
from config import CLASSES
from jutsu import JutsuMatcher
from schema import HandPose
from tracker import TrackerConfig

CFG = TrackerConfig(enter=0.6, exit=0.4, min_hold_ms=150, release_ms=150)


class Script:
    """Fake classifier: the top class of each frame comes from a list of (until_ms, class)."""

    classes, landmarks = list(CLASSES), None

    def __init__(self, plan):
        self.plan = plan

    def reset(self):
        pass

    def predict_proba(self, pose, size):
        name = next(c for until, c in self.plan if pose.t_ms < until)
        p = np.full(len(self.classes), 0.01)
        p[self.classes.index(name)] = 0.9
        return p


def poses(until_ms, step=33):
    return [HandPose(t, None, None, None, None, None, None) for t in range(0, until_ms, step)]


def run(plan, end, table):
    return E.replay(Script(plan), poses(end), (640, 480), CFG, JutsuMatcher(table, timeout_ms=3000))


def test_replay_marks_and_fires():
    plan = [(500, "no_seal"), (1500, "dog"), (2000, "no_seal"), (3000, "horse"), (3500, "no_seal"),
            (4500, "bird"), (6000, "no_seal")]
    events, released, results, verdicts = run(plan, 6000, {"風遁·突破": ["dog", "horse", "bird"]})
    assert [e.seal for e in events] == ["dog", "horse", "bird"]
    assert 500 <= events[0].start_ms < 540 and events[0].confirm_ms - events[0].start_ms >= 150
    assert 1450 < released[0] < 1500                     # last frame dog was held
    assert [r.jutsu for r in results] == ["風遁·突破"]
    (result, score), = verdicts                           # no rules: nothing scored, it passes
    assert score.passed and score.seals == [None, None, None]


def test_long_gap_times_out():
    plan = [(500, "no_seal"), (1500, "dog"), (5000, "no_seal"), (6000, "horse"), (6500, "no_seal"),
            (7500, "bird"), (9000, "no_seal")]
    events, released, results, _ = run(plan, 9000, {"風遁·突破": ["dog", "horse", "bird"]})
    assert [e.seal for e in events] == ["dog", "horse", "bird"]
    assert results == []                                  # 3.5 s between dog and horse: sequence cleared
    row = {"seals": [{"seal": e.seal, "gap_ms": None if i == 0 else e.confirm_ms - released[i - 1]}
                     for i, e in enumerate(events)]}
    assert E.timeouts(row, 3000) == ["午"]


def test_align():
    assert sorted(k for k, _, _ in E.align(["dog", "horse", "bird"], ["dog", "horse", "horse", "bird"])) == \
        ["extra", "ok", "ok", "ok"]
    assert [k for k, _, _ in E.align(["ox", "hare", "monkey"], ["hare", "monkey"])] == ["missed", "ok", "ok"]


def test_separation_counts_passing_takes_per_mark():
    correct = [{"fired_ok": True, "score": 90}, {"fired_ok": True, "score": 78}, {"fired_ok": False, "score": None}]
    mistakes = [{"fired_ok": True, "score": 72}, {"fired_ok": True, "score": 81}, {"fired_ok": False, "score": None}]
    sep = {r["mark"]: r for r in E.separation(correct, mistakes, [70, 75, 80, 85])}
    assert (sep[70]["correct"], sep[70]["mistakes"]) == (2, 2)
    assert (sep[75]["correct"], sep[75]["mistakes"]) == (2, 1)
    assert (sep[80]["correct"], sep[80]["mistakes"]) == (1, 1)
    assert sep[75]["gap"] > sep[70]["gap"]
