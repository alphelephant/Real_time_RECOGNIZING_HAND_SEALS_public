# JutsuMatcher: seal events -> jutsu, with timeout and wrong-order detection.
"""
The matcher keeps `sequence`: the longest run of recent seal events that is the start of some
jutsu in the table. A new event either extends it, or (wrong order) the sequence falls back to
the longest ending that still starts a jutsu, which may be empty. Example with 巳辰卯寅:
巳 辰 巳 -> 巳 (the 巳 can start again). When the sequence equals a whole jutsu, push() returns
a MatchResult and the sequence starts over.

The same seal twice in a row, when it does not extend the sequence, is taken as one long hold
counted twice (the probability dipped for a moment) and ignored instead of breaking the order.

Timeout: more than timeout_ms since the last seal was let go clears the sequence. "Let go" is
the last time passed to keep_alive() (call it every frame with SealTracker.last_held_ms), or
the last event's confirm_ms without it. Checked in push(), and by expire() every frame so the
UI can clear on time.

Prefix checks run over the whole table; with a handful of jutsu that is as fast as a trie.
If one jutsu is the start of a longer one, the shorter one fires first.
"""
from config import SEALS, load_yaml
from schema import MatchResult, SealEvent


def load_table(name: str = "jutsu.yaml") -> dict[str, list[str]]:
    """Jutsu name -> list of seals from config/<name>; checks every seal name."""
    table = {str(k): list(v) for k, v in load_yaml(name).items()}
    for jutsu, seals in table.items():
        bad = [s for s in seals if s not in SEALS]
        if bad or not seals:
            raise ValueError(f"{name}: {jutsu} has unknown seals {bad} (or none at all)")
    return table


class JutsuMatcher:
    def __init__(self, table: dict[str, list[str]], timeout_ms: int = 3000):
        self.table = table
        self.timeout_ms = timeout_ms
        self.reset()

    @classmethod
    def from_yaml(cls, table: str = "jutsu.yaml", params: str = "tracker.yaml") -> "JutsuMatcher":
        return cls(load_table(table), **load_yaml(params).get("matcher", {}))

    def reset(self) -> None:
        self.sequence: list[SealEvent] = []
        self.last_ms: int | None = None     # last time a seal of the sequence was held
        self.ignored_repeat = False         # the last push() was a repeat that was ignored

    def keep_alive(self, held_ms: int | None) -> None:
        """The last seal was still held at held_ms: the timeout counts from there."""
        if self.sequence and held_ms is not None:
            self.last_ms = max(self.last_ms, held_ms)

    def expire(self, t_ms: int) -> bool:
        """Clear the sequence if its last seal was let go more than timeout_ms ago. True if cleared."""
        if self.sequence and t_ms - self.last_ms > self.timeout_ms:
            self.sequence = []
            return True
        return False

    def push(self, event: SealEvent) -> MatchResult | None:
        """Add one confirmed seal; returns the MatchResult when it completes a jutsu."""
        self.expire(event.confirm_ms)
        seq = self.sequence + [event]
        self.ignored_repeat = (not self._is_prefix(seq) and bool(self.sequence)
                               and self.sequence[-1].seal == event.seal)
        if self.ignored_repeat:                       # the same seal again: one long hold
            self.last_ms = event.confirm_ms
            return None
        for k in range(len(seq) + 1):                 # longest ending that starts a jutsu
            if self._is_prefix(seq[k:]):
                seq = seq[k:]
                break
        names = [e.seal for e in seq]
        for jutsu, seals in self.table.items():
            if names == seals:
                self.reset()
                return MatchResult(jutsu, seq)
        self.sequence = seq
        self.last_ms = event.confirm_ms
        return None

    def _is_prefix(self, seq: list[SealEvent]) -> bool:
        names = [e.seal for e in seq]
        return any(seals[:len(names)] == names for seals in self.table.values())
