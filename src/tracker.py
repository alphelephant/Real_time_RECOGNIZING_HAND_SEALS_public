# SealTracker: per-frame class probabilities -> confirmed seal events (min hold, hysteresis, release).
"""
States, per frame (update() is called for every frame, probs=None when no hand is visible):

    hold     a seal is the top class with p >= enter: a hold starts. It continues while the
             seal stays the top class with p >= exit; after min_hold_ms it emits one SealEvent.
    locked   the seal just emitted. It cannot start a new hold until its probability has been
             below exit for release_ms (or another seal has been emitted), so keeping one seal
             up gives one event, while repeating it (seal, let go, seal) gives two.

ya / good / no_seal / transition never emit events. last_held_ms is the last frame the last
emitted seal was still held, for JutsuMatcher.keep_alive(): the timeout between seals counts
from letting go of a seal, not from its confirmation, so holding a seal longer is fine.
Parameters: config/tracker.yaml, section tracker.
"""
from dataclasses import dataclass

import numpy as np

from config import CLASSES, SEALS, load_yaml
from schema import SealEvent


@dataclass
class TrackerConfig:
    enter: float = 0.6
    exit: float = 0.4
    min_hold_ms: int = 200
    release_ms: int = 150

    @classmethod
    def from_yaml(cls, name: str = "tracker.yaml") -> "TrackerConfig":
        return cls(**load_yaml(name).get("tracker", {}))


class SealTracker:
    def __init__(self, cfg: TrackerConfig | None = None, classes: list[str] = CLASSES):
        self.cfg = cfg or TrackerConfig()
        self.classes = list(classes)
        self._seal_idx = {c: i for i, c in enumerate(self.classes) if c in SEALS}
        self.reset()

    def reset(self) -> None:
        self._hold: str | None = None       # seal being held toward confirmation
        self._hold_start = 0
        self._hold_psum = 0.0
        self._hold_n = 0
        self._locked: str | None = None     # last emitted seal, until released
        self._below_since: int | None = None
        self.last_held_ms: int | None = None  # last frame the last emitted seal was still held (p >= exit)

    def update(self, probs: np.ndarray | None, t_ms: int) -> SealEvent | None:
        """Feed one frame; returns a SealEvent on the frame a seal is confirmed, else None."""
        cfg = self.cfg
        if self._locked is not None:
            p_locked = 0.0 if probs is None else float(probs[self._seal_idx[self._locked]])
            if p_locked < cfg.exit:
                if self._below_since is None:
                    self._below_since = t_ms
                if t_ms - self._below_since >= cfg.release_ms:
                    self._locked = None
            else:
                self._below_since = None
                self.last_held_ms = t_ms

        if probs is None:
            self._hold = None
            return None
        top = int(np.argmax(probs))
        name, p = self.classes[top], float(probs[top])

        if self._hold is not None and (name != self._hold or p < cfg.exit):
            self._hold = None
        if self._hold is None:
            if name in self._seal_idx and p >= cfg.enter and name != self._locked:
                self._hold, self._hold_start, self._hold_psum, self._hold_n = name, t_ms, 0.0, 0
            else:
                return None

        self._hold_psum += p
        self._hold_n += 1
        if t_ms - self._hold_start < cfg.min_hold_ms:
            return None
        event = SealEvent(self._hold, self._hold_start, t_ms, self._hold_psum / self._hold_n)
        self._locked, self._below_since, self._hold = self._hold, None, None
        self.last_held_ms = t_ms
        return event

    def holding(self, t_ms: int) -> tuple[str, float] | None:
        """(seal, progress 0..1) of the hold in progress, for the UI; None when not holding."""
        if self._hold is None:
            return None
        return self._hold, min(1.0, (t_ms - self._hold_start) / max(self.cfg.min_hold_ms, 1))
