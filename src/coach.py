# Coaching score: how well the hands form a seal (0-100) and what to fix, from verify.py's rules.
"""
    score = 100 * (W_RULES * rules + (1 - W_RULES) * p)

    rules  each of the seal's rules gives 1 inside its range, falling to 0 at FULL_IQR outside;
           rules = (1 - W_WORST) * their mean + W_WORST * the worst one, so one clearly wrong part
           costs up to 30 points instead of being averaged away among the others
    p      the classifier's probability of that seal

A rule that cannot be measured (its hand or finger is not seen) is left out rather than
failed: in several seals MediaPipe only ever sees one hand, even when done right. With
fewer than half of the rules measurable there is no score.

Placement. The rules are chosen to tell seals apart, and most seals have none about where the
hands are relative to each other: hands drifting apart still passed them all. So every seal
also has a range for PLACEMENT (from the training takes, seals where both hands are usually
seen), and leaving it caps the score: at most 100 * (CAP + (1 - CAP) * place), place = 1
inside, 0 at FULL_IQR outside, taken over the worst feature. To remake the files:

    python src/coach.py --save models/seal_placement.yaml
    python src/coach.py --save models/seal_placement_wilor.yaml --landmarks-dir data/landmarks_wilor

Hand shape. The rules check only what tells the seals apart (3-8 features a seal), so a wrong
finger that no rule looks at cost nothing: on the recorded takes, a near miss with one finger bent
or straightened still scored 100 (96% of them 75 or more), a fingertip lifted off the other hand
too. So every seal also has a range for each finger's curl and each fingertip's distance to the
other hand (SHAPE, from the training takes, made the same way as the placement ranges), and leaving
it caps the score at 100 * (SHAPE_CAP + (1 - SHAPE_CAP) * shape), shape over the worst feature.
Leave-one-person-out on data/landmarks (2026-12-18, the classifier taken as sure), with W_WORST:
correct seals scoring under 75 went from 0% to 7%; near misses scoring 75 or more: one finger
96% -> 32%, fingertip lifted 99% -> 38%, hand turned 47% -> 7%, a hand of another seal 76% -> 12%.

    python src/coach.py --shape --save models/seal_shape.yaml
    python src/coach.py --shape --save models/seal_shape_wilor.yaml --landmarks-dir data/landmarks_wilor

Checked leave-one-person-out on data/landmarks: the score tells the right seal from other
seals well, but is coarse about small mistakes (one wrong finger often still scores high).
Treat it as a band (GRADES), not as an exact number.
"""
import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

import verify
from config import CONFIG_DIR, LANDMARKS_DIR, SEALS
from schema import MatchResult

# Every number of the score is in config/score.yaml (the tests point SCORE_CONFIG at their own copy).
SCORE_CONFIG = Path(os.environ.get("SCORE_CONFIG") or CONFIG_DIR / "score.yaml")


def load_score_config(path: str | Path = SCORE_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_score_config()
_frame, _jutsu, _speed, _ranges = CFG["frame"], CFG["jutsu"], CFG["speed"], CFG["ranges"]
W_RULES = _frame["w_rules"]             # a pose the classifier does not recognise gets at most 100 * this
W_WORST = _frame["w_worst"]             # share of the rules part that is the worst rule (the rest: their mean)
FULL_IQR = _frame["full_iqr"]
CAP = _frame["placement_cap"]           # score cap with the hands completely out of place
SHAPE_CAP = _frame["shape_cap"]         # score cap with a finger completely out of the seal's hand shape
VERIFIER_WINDOW_MS = _frame["verifier_window_ms"]   # for the app's verify.LiveVerifier
GRADES = ((CFG["grades"]["good"], "很好"), (CFG["grades"]["pass"], "再調整"), (0, "要修正"))
# A completed jutsu whose score (jutsu_score: its pose and its speed) is below this
# fails: app.py shows 結印失敗 instead of its effect (JutsuJudge decides when). The same number
# as the coaching grade 再調整, so a seal graded 要修正 in coaching is red in a jutsu too.
PASS_SCORE = GRADES[1][0]
# Speed: a jutsu's time is all its seal times added up (MatchResult.duration_ms: the first seal's
# start .. the last seal's confirmation). Per seal on average, FAST_S or less scores 100, SLOW_S
# or more 0, linear between; it is W_SPEED of the jutsu score.
FAST_S, SLOW_S, W_SPEED = _speed["fast_s"], _speed["slow_s"], _speed["weight"]
# A seal's score in a jutsu: its best stretch this long while it was held (ScoreHistory.best).
# The first 150 ms (start .. confirmation) score low: the hands have only just arrived, the classifier
# is barely sure, and most of the verifier's window is still before the hold. Recorded takes
# (2026-12-17, both trackers): 6% of correct seals score < 70 at confirmation, 0-1% on their best 300 ms.
BEST_WINDOW_MS = _jutsu["best_window_ms"]
# The last seal of a jutsu is not judged before it has been held this long (from its hold's start),
# unless it is let go: the verifier's median still holds the frames of the hands coming into the
# seal (from the previous seal, so placement and rules fail: a score of 40), and the classifier is
# barely sure yet. Judged at its confirmation (150 ms), it scored far below the seals before it,
# which are scored over their whole hold (live, 2026-12-17: 未44, 申40 after 辰100, 卯100).
SETTLE_MS = _jutsu["settle_ms"]
GRACE_MS = _jutsu["grace_ms"]           # the last seal may be held this long after confirmation to reach PASS_SCORE
LET_GO_MS = _jutsu["let_go_ms"]         # ... unless let go: below the tracker's exit probability for this long
# A jutsu's pose score: its weakest seal ("worst") or its seals' average ("mean"). With the average a
# fast jutsu with one sloppy seal outscored a slow, correct one (the sloppy seal is averaged away and
# the speed makes up the rest). Recorded takes (2026-12-21, p01-p04 correct vs p04's deliberate
# mistakes): a slow correct take beat a fast mistaken one 52% (WiLoR) / 55% (MediaPipe) of the time
# with "mean", 63% / 70% with "worst".
POSE_BY = _jutsu["pose"]
# Making the placement / hand shape ranges (fit_placement, fit_shape; only when they are made again).
MARGIN_IQR = _ranges["margin_iqr"]      # the range is widened by this much (0.5 marked well-held seals down)
MIN_IQR = _ranges["min_iqr"]            # palm lengths; keeps a very steady feature from being too strict
MIN_IQR_CURL = _ranges["min_iqr_curl"]  # degrees, the same for a finger's curl
MIN_FRAMES, MIN_PERSONS = _ranges["min_frames"], _ranges["min_persons"]
PLACEMENT = ("wrist_dist", "dx", "dy", "center_dist", "min_contact")
_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SHAPE = (tuple(f"{side}_curl_{f}" for side in "LR" for f in _FINGERS)        # degrees
         + tuple(f"tip_{side}_{f}" for side in "LR" for f in _FINGERS))      # palm lengths to the other hand
MAX_HINTS = 2
UNSURE = "Does not look like this seal yet"


@dataclass
class Score:
    total: float                # 0..100
    hints: list[str]            # what to fix, worst first
    measured: int               # rules that could be measured
    rules: int                  # rules of the seal


def grade(total: float) -> str:
    return next(name for low, name in GRADES if total >= low)


def score(detail: list, values: list[float], p: float, placement: tuple | None = None,
          shape: tuple | None = None) -> Score | None:
    """detail: LiveVerifier.verify()'s [(rule, how far out in IQRs, above range)]; values: the
    measured value of each rule's feature (NaN = not measurable); p: probability of the seal;
    placement, shape: (detail, values) of the seal's placement and hand shape ranges, the same way."""
    seen = [d for d, v in zip(detail, values) if not np.isnan(v)]
    if not detail or 2 * len(seen) < len(detail):
        return None
    credit = [max(0.0, 1.0 - out / FULL_IQR) for _, out, _ in seen]
    rules = (1 - W_WORST) * float(np.mean(credit)) + W_WORST * min(credit)
    wrong = sorted((d for d in seen if d[1] > 0), key=lambda d: -d[1])
    hints = [verify.hint(r.feature, above) for r, _, above in wrong]
    total = 100 * (W_RULES * rules + (1 - W_RULES) * float(p))
    moves = []                     # placement first (hands out of place: say that first), then the shape
    for ranges, cap in ((placement, CAP), (shape, SHAPE_CAP)):
        if ranges is None:
            continue
        out = sorted((d for d, v in zip(*ranges) if not np.isnan(v) and d[1] > 0), key=lambda d: -d[1])
        if out:
            total = min(total, 100 * (cap + (1 - cap) * max(0.0, 1.0 - out[0][1] / FULL_IQR)))
            moves += [verify.hint(r.feature, above) for r, _, above in out]
    hints = list(dict.fromkeys(moves + hints))[:MAX_HINTS]
    if total >= GRADES[0][0]:
        hints = []                                          # good enough: nothing to fix
    elif not hints and p < 0.5:
        hints = [UNSURE]
    return Score(total, hints, len(seen), len(detail))


def placement_path(rules_path: str | Path) -> Path:
    """models/seal_rules*.yaml -> models/seal_placement*.yaml."""
    path = Path(rules_path)
    return path.with_name(path.name.replace("rules", "placement"))


def shape_path(rules_path: str | Path) -> Path:
    """models/seal_rules*.yaml -> models/seal_shape*.yaml."""
    path = Path(rules_path)
    return path.with_name(path.name.replace("rules", "shape"))


def _seal_frames(takes: list, seal: str, both: bool) -> tuple[np.ndarray, np.ndarray] | None:
    """Features of the held frames of `seal` (both: only frames with both hands) and whose they are."""
    frames, who = [], []
    for t in takes:
        if t.item != seal:
            continue
        h = t.hands[verify.held(t)]
        if both:
            h = h[~np.isnan(h[:, :, verify.WRIST, 0]).any(1)]
        if len(h):
            frames.append(verify.frame_features(h)[0])
            who += [t.person] * len(h)
    return (np.concatenate(frames), np.array(who)) if frames else None


def _enough(measured: np.ndarray, who: np.ndarray) -> bool:
    return sum((measured & (who == p)).sum() >= MIN_FRAMES for p in set(who)) >= MIN_PERSONS


def _rule(name: str, v: np.ndarray, who: np.ndarray, min_iqr: float) -> verify.Rule:
    lo, hi, iqr = verify._range(v, who, 0.0)
    iqr = max(iqr, min_iqr)
    return verify.Rule(name, float(lo - MARGIN_IQR * iqr), float(hi + MARGIN_IQR * iqr), float(iqr))


def fit_placement(takes: list) -> dict:
    """verify.Spec per seal holding the PLACEMENT ranges, from verify.load_takes() output."""
    names = verify.feature_names()
    specs = {}
    for seal in SEALS:
        got = _seal_frames(takes, seal, both=True)
        if got is None or not _enough(np.ones(len(got[1]), bool), got[1]):
            continue
        F, who = got
        specs[seal] = verify.Spec(seal, [_rule(n, F[:, names.index(n)], who, MIN_IQR) for n in PLACEMENT])
    return specs


def fit_shape(takes: list) -> dict:
    """verify.Spec per seal holding the hand SHAPE ranges. A feature is left out of a seal when it
    is seldom measured in it (e.g. a hand MediaPipe rarely sees)."""
    names = verify.feature_names()
    specs = {}
    for seal in SEALS:
        got = _seal_frames(takes, seal, both=False)
        if got is None:
            continue
        F, who = got
        rules = []
        for n in SHAPE:
            v = F[:, names.index(n)]
            if _enough(~np.isnan(v), who):
                rules.append(_rule(n, v, who, MIN_IQR_CURL if "_curl_" in n else MIN_IQR))
        if rules:
            specs[seal] = verify.Spec(seal, rules)
    return specs


MENU_KEYS = "1234567890-="        # one key per seal, in the order of config.SEALS


class CoachMode:
    """Which screen of the coaching mode the app is on, driven by the keys.
    active False: the normal mode. active with seal and jutsu None: a menu (tab "seal" or "jutsu").
    Else: practising seal, or in the lesson of jutsu (lesson.py).
    seals: all seals in menu order; available: those that can be scored; table: jutsu -> seals,
    of which those made only of available seals are offered."""

    def __init__(self, seals: list[str], available: list[str], table: dict[str, list[str]] | None = None):
        self.seals, self.available = list(seals), [s for s in seals if s in set(available)]
        self.jutsus = [j for j, need in (table or {}).items() if set(need) <= set(self.available)]
        self.active, self.seal, self.jutsu = False, None, None
        self.tab, self.cursor = "seal", 0          # the menu shown; the highlighted jutsu

    def key(self, ch: str) -> bool:
        """Handle one key press. True = it changed the mode or the seal."""
        before = (self.active, self.seal, self.jutsu, self.tab, self.cursor)
        ch = ch.lower()
        menu = self.active and self.seal is None and self.jutsu is None
        if ch == "c" and self.available:
            self.active, self.seal, self.jutsu = not self.active, None, None
        elif menu and ch == "j" and self.jutsus:
            self.tab = "jutsu" if self.tab == "seal" else "seal"
        elif menu and self.tab == "jutsu":
            if ch in ("n", "b"):
                self.cursor = (self.cursor + (1 if ch == "n" else -1)) % len(self.jutsus)
            elif ch in ("\r", "\n"):
                self.jutsu = self.jutsus[self.cursor]
        elif self.active and self.jutsu is None and len(ch) == 1 and ch in MENU_KEYS:
            i = MENU_KEYS.index(ch)
            if i < len(self.seals) and self.seals[i] in self.available:
                self.seal = self.seals[i]
        elif self.active and ch == "m":
            self.seal = self.jutsu = None
        elif self.seal is not None and ch in ("n", "b"):
            i = self.available.index(self.seal) + (1 if ch == "n" else -1)
            self.seal = self.available[i % len(self.available)]
        return (self.active, self.seal, self.jutsu, self.tab, self.cursor) != before


class ScoreHistory:
    """Frame scores of the last seconds, to give a confirmed seal the score of its whole hold.
    keep_ms covers a long jutsu: 9 seals, up to the matcher's 3 s timeout apart."""

    def __init__(self, keep_ms: int = 30000):
        self.keep_ms = keep_ms
        self.reset()

    def reset(self) -> None:
        self._frames: list[tuple[int, str, float]] = []

    def push(self, t_ms: int, seal: str, total: float) -> None:
        self._frames.append((t_ms, seal, total))
        while self._frames and self._frames[0][0] < t_ms - self.keep_ms:
            del self._frames[0]

    def of(self, seal: str, start_ms: int, end_ms: int) -> float | None:
        """Median score of `seal` over start_ms..end_ms; None if it was never scored there."""
        v = [s for t, name, s in self._frames if name == seal and start_ms <= t <= end_ms]
        return float(np.median(v)) if v else None

    def best(self, seal: str, start_ms: int, end_ms: int, window_ms: int = BEST_WINDOW_MS) -> float | None:
        """Best sustained score of `seal` over start_ms..end_ms: the highest median over any
        window_ms stretch (over all of it when shorter), so one lucky frame does not count but
        settling into the seal does. None if it was never scored there."""
        frames = [(t, s) for t, name, s in self._frames if name == seal and start_ms <= t <= end_ms]
        if not frames:
            return None
        t = np.array([f[0] for f in frames])
        s = np.array([f[1] for f in frames])
        if t[-1] - t[0] <= window_ms:
            return float(np.median(s))
        ends = np.flatnonzero(t - t[0] >= window_ms)
        starts = np.searchsorted(t, t[ends] - window_ms)
        return float(max(np.median(s[a:b + 1]) for a, b in zip(starts, ends)))


def speed_score(duration_ms: int, n_seals: int) -> float:
    """0..100: 100 at FAST_S a seal or faster, 0 at SLOW_S a seal or slower."""
    per_seal = duration_ms / 1000 / max(n_seals, 1)
    return float(100 * np.clip((SLOW_S - per_seal) / (SLOW_S - FAST_S), 0.0, 1.0))


@dataclass
class JutsuScore:
    seals: list[float | None]   # each seal's score (best stretch of its hold); None = not scored
    seconds: float              # all its seal times added up (MatchResult.duration_ms)
    speed: float                # 0..100, speed_score()
    pose: float | None          # mean of the scored seals; None = none could be scored
    total: float | None         # (1 - W_SPEED) * pose + W_SPEED * speed; None with pose None
    passed: bool


def jutsu_score(seals: list[float | None], duration_ms: int, pass_score: float = PASS_SCORE,
                pose_by: str = POSE_BY) -> JutsuScore:
    """A completed jutsu's score: its pose (weakest seal or seals' average, pose_by) and its speed. It passes when the total,
    rounded as the screen shows it (74.6 shows as 75 and passes), reaches pass_score.
    Seals without a score (hands not clear enough) do not count against it; with none scored
    (e.g. no rules file, so nothing is scored at all) there is no total and it passes."""
    known = [s for s in seals if s is not None]
    speed = speed_score(duration_ms, len(seals))
    pose = None if not known else float(min(known) if pose_by == "worst" else np.mean(known))
    total = None if pose is None else (1 - W_SPEED) * pose + W_SPEED * speed
    return JutsuScore(list(seals), duration_ms / 1000, speed, pose, total,
                      total is None or round(total) >= pass_score)


class JutsuJudge:
    """Decides whether a completed jutsu passed, giving its last seal time to settle.

    Each seal is scored on its best stretch while held (ScoreHistory.best): from its hold's start
    to the next seal's start, the last seal up to now; with the jutsu's speed they make its
    jutsu_score(). The verdict waits while the last seal is still held: first until it has been
    held settle_ms (so its score is not that of the hands still arriving), then passed as soon as
    the score reaches pass_score, failed once the last seal is let go (let_go_ms below the
    tracker's exit) or grace_ms after it was confirmed. The time stops at the last seal's
    confirmation, so the wait does not make the jutsu slower.

        judge.start(result)                                  # matcher.push() returned a jutsu
        verdict = judge.update(t_ms, tracker.last_held_ms)   # every frame: None while waiting
        if verdict: result, score = verdict                  # score: JutsuScore
    """

    def __init__(self, history: ScoreHistory, grace_ms: int = GRACE_MS, let_go_ms: int = LET_GO_MS,
                 pass_score: float = PASS_SCORE, settle_ms: int = SETTLE_MS):
        self.history, self.grace_ms, self.let_go_ms, self.pass_score = history, grace_ms, let_go_ms, pass_score
        self.settle_ms = settle_ms
        self.reset()

    def reset(self) -> None:
        self.pending: MatchResult | None = None

    def start(self, result: MatchResult) -> None:
        self.pending = result

    def scores(self, t_ms: int) -> list[float | None]:
        """The pending jutsu's seal scores so far."""
        events = self.pending.events
        ends = [e.start_ms for e in events[1:]] + [t_ms]
        return [self.history.best(e.seal, e.start_ms, end) for e, end in zip(events, ends)]

    def update(self, t_ms: int, last_held_ms: int | None,
               force: bool = False) -> tuple[MatchResult, JutsuScore] | None:
        """(result, its JutsuScore) on the frame the pending jutsu is decided, else None.
        force: decide now (e.g. a new seal was confirmed)."""
        if self.pending is None:
            return None
        score = jutsu_score(self.scores(t_ms), self.pending.duration_ms, self.pass_score)
        last = self.pending.events[-1]
        held = max(last.confirm_ms, last_held_ms or 0)
        settled = t_ms - last.start_ms >= self.settle_ms
        if ((score.passed and settled) or force or t_ms - last.confirm_ms >= self.grace_ms
                or t_ms - held > self.let_go_ms):
            result, self.pending = self.pending, None
            return result, score
        return None


def summary(seals: list[str], scores: list[float | None]) -> str:
    """One line for a completed jutsu: the average and, when it needs work, the weakest seal;
    seals without a score are named."""
    unseen = "".join(name for name, s in zip(seals, scores) if s is None)
    known = [(s, name) for name, s in zip(seals, scores) if s is not None]
    if not known:
        return ""
    low, name = min(known)
    text = f"平均 {np.mean([s for s, _ in known]):.0f} 分"
    text += f"，加強 {name} {low:.0f}" if low < GRADES[0][0] else ""
    return text + (f"，{unseen} 看不清楚" if unseen else "")


def main():
    ap = argparse.ArgumentParser(description="Make the placement (or, --shape, hand shape) ranges used by the coaching score")
    ap.add_argument("--save", type=Path, required=True)
    ap.add_argument("--shape", action="store_true", help="hand shape ranges (SHAPE) instead of placement")
    ap.add_argument("--landmarks-dir", type=Path, default=LANDMARKS_DIR)
    ap.add_argument("--persons", default="p01,p02,p03,p04,p06")
    args = ap.parse_args()
    persons = args.persons.split(",")
    specs = (fit_shape if args.shape else fit_placement)(verify.load_takes(persons, args.landmarks_dir))
    verify.save_specs(args.save, specs, {"persons": persons, "landmarks_dir": args.landmarks_dir.name})
    print(f"saved {args.save}: {', '.join(specs)}; no range: {', '.join(s for s in SEALS if s not in specs)}")


if __name__ == "__main__":
    main()
