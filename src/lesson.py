# A jutsu lesson in coaching mode: learn the seals one by one, then perform the whole jutsu.
"""
learn   the seals in order, one at a time: the next one comes once the seal has been held at
        LEARN_SCORE (B goes back, N skips a seal that will not get there)
ready   all learned; Enter starts the test
test    the whole jutsu from the first seal, judged exactly as the normal mode judges it
        (SealTracker, JutsuMatcher with this jutsu only, coach.JutsuJudge: the seals' average
        and the speed, coach.jutsu_score() >= coach.PASS_SCORE)
result  passed or not; Enter or R try again

No scoring of its own: every score comes from coach.score() through the ScoreHistory the app
fills, and the thresholds of the test are coach.py's.
"""
import coach
from jutsu import JutsuMatcher
from tracker import SealTracker

_cfg = coach.CFG["lesson"]              # config/score.yaml
LEARN_SCORE = _cfg["learn_score"]       # learn: the score to hold, as shown (rounded)
HOLD_MS = _cfg["hold_ms"]               # ... its median over this long
PAUSE_MS = _cfg["pause_ms"]             # after a seal is learned, before the next one is scored


class Lesson:
    def __init__(self, name: str, seals: list[str], history: coach.ScoreHistory, tracker: SealTracker,
                 timeout_ms: int, t_ms: int):
        self.name, self.seals = name, list(seals)
        self.history, self.tracker = history, tracker
        self.matcher = JutsuMatcher({name: self.seals}, timeout_ms)
        self.judge = coach.JutsuJudge(history)
        self.learn(t_ms)

    # ------------------------------------------------------------ phases

    def learn(self, t_ms: int) -> None:
        self.phase, self.step = "learn", 0
        self.learned: list[float | None] = [None] * len(self.seals)     # None: not yet, or skipped
        self.since = t_ms

    def test(self, t_ms: int) -> None:
        self.phase = "test"
        self.scores: list[float | None] = []
        self.passed = False
        self.result: coach.JutsuScore | None = None      # the test's score, once decided
        self.tracker.reset()
        self.matcher.reset()
        self.judge.reset()

    def restart(self, t_ms: int) -> None:
        """R: the current part again from its first seal."""
        (self.learn if self.phase == "learn" else self.test)(t_ms)

    def key(self, ch: str, t_ms: int) -> bool:
        """Handle one key press. True = the lesson changed."""
        ch = ch.lower()
        if ch == "r":
            self.restart(t_ms)
        elif ch == "l":
            self.learn(t_ms)
        elif ch in ("\r", "\n") and self.phase in ("ready", "result"):
            self.test(t_ms)
        elif ch == "n" and self.phase == "learn":
            self._next(None, t_ms)
        elif ch == "b" and self.phase in ("learn", "ready"):
            self.step = max(0, min(self.step, len(self.seals)) - 1)
            self.phase, self.since = "learn", t_ms
        else:
            return False
        return True

    # ------------------------------------------------------------ every frame

    @property
    def target(self) -> str | None:
        """The seal to score and guide now (learn only; in the test it is whatever is shown)."""
        return self.seals[self.step] if self.phase == "learn" else None

    def confirmed(self) -> int:
        """test: how many seals of the jutsu are done."""
        return len(self.judge.pending.events) if self.judge.pending is not None else len(self.matcher.sequence)

    def update(self, t_ms: int, probs) -> str | None:
        """Call once a frame, after this frame's score is in the history. Returns "learned"
        (a seal passed), "passed" or "failed" (the test was decided) on that frame, else None."""
        if self.phase == "learn":
            if t_ms - self.since < HOLD_MS:
                return None
            held = self.history.of(self.target, t_ms - HOLD_MS, t_ms)
            if held is None or round(held) < LEARN_SCORE:
                return None
            self._next(held, t_ms)
            return "learned"
        if self.phase != "test":
            return None
        self.matcher.keep_alive(self.tracker.last_held_ms)
        self.matcher.expire(t_ms)
        event = None if self.judge.pending is not None else self.tracker.update(probs, t_ms)
        if event is not None:
            result = self.matcher.push(event)
            if result is not None:
                self.judge.start(result)
        verdict = self.judge.update(t_ms, self.tracker.last_held_ms)
        if verdict is None:
            # the last seal is still held below the pass score: keep the tracker's clock going
            if self.judge.pending is not None:
                self.tracker.update(probs, t_ms)
            return None
        _, self.result = verdict
        self.scores, self.passed = self.result.seals, self.result.passed
        self.phase = "result"
        return "passed" if self.passed else "failed"

    def _next(self, score: float | None, t_ms: int) -> None:
        self.learned[self.step] = score
        self.step += 1
        self.since = t_ms + PAUSE_MS
        if self.step == len(self.seals):
            self.phase = "ready"
