# Shared data types passed between modules (HandPose, Segment, SealEvent, MatchResult).
from dataclasses import dataclass

import numpy as np


@dataclass
class HandPose:
    """Both hands in one frame. A hand that was not detected is None.

    left / right:             (21, 3) image landmarks; x, y in [0, 1] of image width / height,
                              z is relative depth (wrist = 0). Camera image coordinates (not mirrored).
    left_world / right_world: (21, 3) world landmarks in metres, centred on the hand.
    left_score / right_score: handedness confidence from MediaPipe.
    """

    t_ms: int
    left: np.ndarray | None = None
    right: np.ndarray | None = None
    left_world: np.ndarray | None = None
    right_world: np.ndarray | None = None
    left_score: float | None = None
    right_score: float | None = None

    @property
    def num_hands(self) -> int:
        return (self.left is not None) + (self.right is not None)


@dataclass
class Segment:
    """A labelled time range [start_ms, end_ms) relative to the start of a recording."""

    start_ms: int
    end_ms: int
    label: str


@dataclass
class SealEvent:
    """One confirmed seal from SealTracker. Times are the stream's t_ms.

    start_ms:   first frame of the hold that confirmed it
    confirm_ms: frame where the hold reached min_hold_ms (when the event was emitted)
    prob:       mean probability of the seal over the hold
    """

    seal: str
    start_ms: int
    confirm_ms: int
    prob: float


@dataclass
class MatchResult:
    """A completed jutsu from JutsuMatcher: its name and the seal events that formed it."""

    jutsu: str
    events: list[SealEvent]

    @property
    def duration_ms(self) -> int:
        """From the start of the first seal's hold to the confirmation of the last."""
        return self.events[-1].confirm_ms - self.events[0].start_ms
