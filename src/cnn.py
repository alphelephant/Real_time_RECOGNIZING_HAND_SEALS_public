# 1D-CNN (temporal) seal classifier: causal windows over resampled frame sequences.
"""
The model reads the last `window_ms` of features, resampled to a fixed rate, because the
recordings run anywhere from 13 to 30 fps: a fixed number of raw frames would cover twice
as much time for one person as for another.

Window of a frame at time t: the K = window_ms * hz / 1000 sample times
    t - (K-1) * step, ..., t - step, t          (step = 1000 / hz ms)
each filled with the latest frame at or before that time (causal: never looks ahead). Sample
times before the take's first frame get all-zero features, the same as "no hand"; the same
happens in real time right after start / reset().

    seqs = dataset.load_sequences(persons=["p01", "p02"])
    win = build_windows(seqs, window_ms=500, hz=20)
    x = win.inputs(np.arange(64))        # (64, FEATURE_DIM, K) for torch Conv1d

One window per frame that has a hand and a label, in the same order as
dataset.flatten_sequences(seqs), so frame models and this model are scored on the same frames.

Leave-one-person-out evaluation from the command line (results go to document/1D-CNN 結果/):
    python src/cnn.py --window 500
For every test person, the number of epochs is chosen without looking at that person: each
remaining person is the validation person once (trained on the other two), the validation
macro-F1 curves are averaged, and the model is retrained on all remaining persons for the
best epoch count. Transition frames next to the main segment (dataset.ignore_mask) count
neither in the loss nor in any score.

Scores treat transition and no_seal as one class ("not a seal"), because the seal tracker only
needs to know which seal is held, if any: macro-F1 over the other 15 classes. The 16-class
macro-F1 is reported too. TrainConfig.transition chooses how transition frames are trained:
    "class"  its own class (with balanced class weights, like every class)
    "merge"  trained as no_seal
    "drop"   not in the loss at all (only seals, gestures and resting hands are taught)
seal_fp_on_transition = share of scored transition frames predicted as a seal / ya / good:
the false seals a tracker would see while the hands move.

Lone-hand negatives (TrainConfig.negatives): the recordings have no "one hand up, but no
seal" frames, so a single hand easily looks like tiger / ram / monkey (whose two hands are
often detected as one). Takes of seals whose two hands are nearly always both detected
(LONE_HAND_SOURCES) are copied with one hand removed, or moved far from the other, and their
held frames labelled no_seal. lone_hand_fp = share of such frames of the test person predicted
as a seal / ya / good (same transformation, so it shows how well it carries over to a new
person, not how well it works on real lone hands).
"""
import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from config import CLASSES, FEATURE_VERSION, LANDMARKS_DIR, NO_SEAL, ROOT, SEALS, TRANSITION, landmark_source
from dataset import Sequence
from impute import load_sequences_imputed
from features import FEATURE_DIM, HAND_DIM

DEFAULT_HZ = 20
RESULTS_DIR = ROOT / "document" / "1D-CNN 結果"
IGNORE_INDEX = -100
TRANSITION_MODES = ("class", "merge", "drop")
_TR, _NS = CLASSES.index(TRANSITION), CLASSES.index(NO_SEAL)
MERGED_LABELS = [i for i in range(len(CLASSES)) if i != _TR]     # 15 classes scored
SEAL_LIKE = [i for i in range(len(CLASSES)) if i not in (_TR, _NS)]   # 12 seals + ya + good


def merge_transition(y: np.ndarray) -> np.ndarray:
    """transition -> no_seal (other values unchanged)."""
    return np.where(y == _TR, _NS, y)


# ---------------------------------------------------------------- lone-hand negatives

# Seals whose hands are both detected in nearly every frame (single-hand share <= 11 % for at
# least 3 of the 4 persons, 2026-11-30 check).
LONE_HAND_SOURCES = ["rat", "hare", "horse", "bird", "dog"]
NEGATIVE_MODES = ("keep_first", "keep_second", "far", "swap")
DEFAULT_NEGATIVE_MODES = "keep_first,keep_second,far"    # what TrainConfig uses unless told otherwise
FAR_RANGE = (3.5, 6.0)      # wrist distance in mean palm lengths; held seals stay below ~3
# Feature layout (features.normalize_batch): slot 0, slot 1, relation (dx, dy, length), present flags.
_SLOT0, _SLOT1 = slice(0, HAND_DIM), slice(HAND_DIM, 2 * HAND_DIM)
_REL = slice(2 * HAND_DIM, 2 * HAND_DIM + 3)
_PRESENT0, _PRESENT1 = 2 * HAND_DIM + 3, 2 * HAND_DIM + 4


def take_item(stem: str) -> str:
    """'p01_rat_front_01' -> 'rat'."""
    return stem.split("_")[1]


def take_angle(stem: str) -> str:
    """'p01_rat_front_01' -> 'front'."""
    return stem.split("_")[2]


ANGLES = ("front", "left", "right")
# Seals whose two hands are both detected in >= 90 % of the held front frames (all persons,
# 2026-12-10 check). Seen from the side, MediaPipe often finds only one of them.
TWO_HAND_SEALS = ["rat", "ox", "hare", "dragon", "horse", "bird", "dog"]


def side_lone_ignored(s: Sequence, seals: list[str] | tuple[str, ...] = tuple(TWO_HAND_SEALS)) -> Sequence:
    """Side-angle take of a two-hand seal (`seals`, default TWO_HAND_SEALS): its held frames with
    only one hand detected are left out of the loss (ignore), so the model is not taught
    "one hand is enough"."""
    item = take_item(s.stem)
    if take_angle(s.stem) == "front" or item not in seals:
        return s
    both = (s.X[:, _PRESENT0] > 0) & (s.X[:, _PRESENT1] > 0)
    lone = (s.y == CLASSES.index(item)) & s.has_hand & ~both
    return s._replace(ignore=s.ignore | lone)


Donors = dict[str, list[np.ndarray]]     # seal -> per take, (n, 2, HAND_DIM) hands of its held two-hand frames


def swap_donors(seqs: list[Sequence]) -> Donors:
    """Both hands of every held two-hand frame, per seal and take, in time order (for "swap")."""
    donors: Donors = {}
    for s in seqs:
        item = take_item(s.stem)
        if item not in SEALS:
            continue
        m = (s.y == CLASSES.index(item)) & (s.X[:, _PRESENT0] > 0) & (s.X[:, _PRESENT1] > 0)
        if m.any():
            donors.setdefault(item, []).append(np.stack([s.X[m, _SLOT0], s.X[m, _SLOT1]], axis=1))
    return donors


def lone_hand_version(s: Sequence, mode: str, rng: np.random.Generator, donors: Donors | None = None) -> Sequence:
    """Copy of a take where every frame with both hands loses one (keep_first / keep_second),
    has the two hands moved far apart (far, one random distance and direction per take), or
    has one hand replaced by the same-side hand of another seal (swap, one donor take per take,
    its frames in order so the hand moves naturally; the relation between the hands is kept).

    Matches what features.normalize_batch gives for the changed hands: a lone hand always
    sits in slot 0 and the relation is 0. Held frames of the take's seal become no_seal; the
    other frames stay in the windows' history but are not window ends (y = -1).
    """
    X = s.X.copy()
    both = (X[:, _PRESENT0] > 0) & (X[:, _PRESENT1] > 0)
    if mode == "swap":
        others = sorted(k for k in (donors or {}) if k != take_item(s.stem))
        if not others:
            raise ValueError("swap needs donor hands of another seal (swap_donors)")
        pool = donors[others[rng.integers(len(others))]]
        donor = pool[rng.integers(len(pool))]
        side = int(rng.integers(2))
        rows = (np.arange(int(both.sum())) + rng.integers(len(donor))) % len(donor)
        X[both, _SLOT1 if side else _SLOT0] = donor[rows, side]
    elif mode in ("keep_first", "keep_second"):
        if mode == "keep_second":
            X[both, _SLOT0] = X[both, _SLOT1]
        X[both, _SLOT1] = 0
        X[both, _REL] = 0
        X[both, _PRESENT1] = 0
    elif mode == "far":
        d, a = rng.uniform(*FAR_RANGE), rng.uniform(0, 2 * np.pi)
        X[both, _REL] = (d * np.cos(a), d * np.sin(a), d)
    else:
        raise ValueError(f"mode must be one of {NEGATIVE_MODES}, not {mode!r}")
    held = (s.y == CLASSES.index(take_item(s.stem))) & both & ~s.ignore
    return s._replace(X=X, y=np.where(held, _NS, -1), ignore=np.zeros_like(s.ignore), copy=-1)


def lone_hand_negatives(seqs: list[Sequence], copies: int, rng: np.random.Generator,
                        modes: tuple[str, ...] = tuple(DEFAULT_NEGATIVE_MODES.split(",")),
                        sources: list[str] | tuple[str, ...] = tuple(LONE_HAND_SOURCES)) -> list[Sequence]:
    """`copies` negative versions (random mode out of `modes` each) of every take of a
    `sources` seal (default LONE_HAND_SOURCES). Swap donors come from the same `seqs`."""
    donors = swap_donors(seqs) if "swap" in modes else None
    return [lone_hand_version(s, modes[rng.integers(len(modes))], rng, donors)
            for s in seqs if take_item(s.stem) in sources for _ in range(copies)]


def window_offsets(window_ms: int, hz: int = DEFAULT_HZ) -> np.ndarray:
    """(K,) int64 sample times relative to the current frame, oldest first, last one 0."""
    step = 1000 / hz
    k = round(window_ms / step)
    if k < 1:
        raise ValueError(f"window_ms={window_ms} is shorter than one step at {hz} Hz")
    return -np.round(np.arange(k - 1, -1, -1) * step).astype(np.int64)


def sample_index(t_ms: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Index of the latest frame with t_ms <= each time (t_ms sorted), -1 if there is none."""
    return np.searchsorted(np.asarray(t_ms), np.asarray(times), side="right") - 1


class Windows(NamedTuple):
    """Causal windows of many takes, stored as indices into one frame table."""
    frames: np.ndarray    # (F + 1, FEATURE_DIM) float32, every frame of every take; last row all 0
    index: np.ndarray     # (M, K) int64 rows of `frames`, oldest first; F = before the take started
    y: np.ndarray         # (M,) label of the window's last frame
    ignore: np.ndarray    # (M,) bool, last frame is a transition next to the main segment
    person: np.ndarray    # (M,) str
    take: np.ndarray      # (M,) int, position in the list given to build_windows
    t_ms: np.ndarray      # (M,) time of the last frame
    window_ms: int
    hz: int

    def inputs(self, rows: np.ndarray) -> np.ndarray:
        """(len(rows), FEATURE_DIM, K) float32, the layout torch Conv1d expects."""
        return self.frames[self.index[rows]].transpose(0, 2, 1)


def build_windows(seqs: list[Sequence], window_ms: int, hz: int = DEFAULT_HZ) -> Windows:
    """One causal window for every frame that has a hand and a label (see module docstring)."""
    offsets = window_offsets(window_ms, hz)
    n_frames = sum(len(s.t_ms) for s in seqs)
    pad = n_frames                                   # row index of the all-zero frame
    index, y, ignore, person, take, t_end = [], [], [], [], [], []
    start = 0
    for k, s in enumerate(seqs):
        rows = np.flatnonzero(s.has_hand & (s.y >= 0))
        idx = sample_index(s.t_ms, s.t_ms[rows, None] + offsets[None, :])     # (m, K)
        index.append(np.where(idx >= 0, idx + start, pad))
        y.append(s.y[rows])
        ignore.append(s.ignore[rows])
        person.append(np.full(len(rows), s.person))
        take.append(np.full(len(rows), k))
        t_end.append(s.t_ms[rows])
        start += len(s.t_ms)

    if not seqs:
        raise ValueError("No sequences given")
    dim = seqs[0].X.shape[1]
    frames = np.concatenate([s.X for s in seqs] + [np.zeros((1, dim), dtype=np.float32)])
    return Windows(frames, np.concatenate(index), np.concatenate(y), np.concatenate(ignore),
                   np.concatenate(person), np.concatenate(take), np.concatenate(t_end),
                   window_ms, hz)


# ---------------------------------------------------------------- model

class SealCNN(nn.Module):
    """Small temporal CNN: (B, FEATURE_DIM, K) -> (B, n_classes) logits.

    Input BatchNorm (learns the feature scaling), `layers` blocks of Conv1d + BatchNorm + ReLU
    + Dropout with dilation 1, 2, 4, ..., then the mean over time and the last time step
    (the current frame) side by side into one linear layer.
    """

    def __init__(self, in_dim: int = FEATURE_DIM, n_classes: int = len(CLASSES), channels: int = 64,
                 layers: int = 3, kernel: int = 3, dropout: float = 0.2):
        super().__init__()
        self.inp = nn.BatchNorm1d(in_dim)
        blocks, c = [], in_dim
        for i in range(layers):
            d = 2 ** i
            blocks += [nn.Conv1d(c, channels, kernel, padding=d * (kernel - 1) // 2, dilation=d),
                       nn.BatchNorm1d(channels), nn.ReLU(), nn.Dropout(dropout)]
            c = channels
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(2 * channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(self.inp(x))
        return self.head(torch.cat([h.mean(dim=2), h[:, :, -1]], dim=1))


@dataclass
class TrainConfig:
    window_ms: int = 500
    hz: int = DEFAULT_HZ
    channels: int = 64
    layers: int = 3
    kernel: int = 3
    dropout: float = 0.2
    epochs: int = 40              # maximum while choosing; the final fit uses the chosen count
    batch: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    augment_copies: int = 2       # per-take augmented copies of every training take
    transition: str = "class"     # one of TRANSITION_MODES
    drop_hand_prob: float = 0.1   # augmented copies: two-hand frames that lose a hand, label kept
    negatives: int = 0            # lone-hand negative copies of every lone_sources training take
    class_weight_power: float = 1.0   # 1 = balanced weights, 0.5 = square root of them, 0 = none
    negative_modes: str = DEFAULT_NEGATIVE_MODES   # comma-separated, out of NEGATIVE_MODES
    angles: str = ",".join(ANGLES)  # takes used for training and validation (test: always all)
    side_lone_ignore: int = 0       # 1 = side_lone_ignored() on the training takes
    impute: int = 0                 # 1 = fill in a hand that merged into the other (impute.HandImputer)
    impute_max_age_ms: int = 10000
    impute_near: float = 2.5        # fill in only if it vanished within this many palm lengths
    impute_flag: int = 1            # 1 = present flag 0.5 for a filled-in hand
    lone_whole: int = 0             # one-hand-only copies (impute.one_hand_only) of every seal take
    # Seal lists chosen from MediaPipe's detection rates; "all" = every seal (WiLoR finds both
    # hands of every seal held in front, 2026-12-14 check of p01-p04).
    lone_sources: str = ",".join(LONE_HAND_SOURCES)     # takes the lone-hand negatives are made from
    two_hand_seals: str = ",".join(TWO_HAND_SEALS)      # seals side_lone_ignore applies to
    seed: int = 0

    def __post_init__(self):
        if self.transition not in TRANSITION_MODES:
            raise ValueError(f"transition must be one of {TRANSITION_MODES}, not {self.transition!r}")
        bad = set(self.modes()) - set(NEGATIVE_MODES)
        if bad:
            raise ValueError(f"unknown negative modes {sorted(bad)}; choose from {NEGATIVE_MODES}")
        bad = set(self.angle_list()) - set(ANGLES)
        if bad:
            raise ValueError(f"unknown angles {sorted(bad)}; choose from {ANGLES}")
        for name in ("lone_sources", "two_hand_seals"):
            bad = set(_seal_list(getattr(self, name))) - set(SEALS)
            if bad:
                raise ValueError(f"{name}: unknown seals {sorted(bad)}")

    def modes(self) -> tuple[str, ...]:
        return tuple(self.negative_modes.split(","))

    def angle_list(self) -> tuple[str, ...]:
        return tuple(self.angles.split(","))

    def lone_list(self) -> tuple[str, ...]:
        return _seal_list(self.lone_sources)

    def two_hand_list(self) -> tuple[str, ...]:
        return _seal_list(self.two_hand_seals)


def _seal_list(text: str) -> tuple[str, ...]:
    """Comma-separated seal names, or "all" for every seal."""
    return tuple(SEALS) if text == "all" else tuple(x for x in text.split(",") if x)


def make_model(cfg: TrainConfig) -> SealCNN:
    return SealCNN(channels=cfg.channels, layers=cfg.layers, kernel=cfg.kernel, dropout=cfg.dropout)


def targets(w: Windows, transition: str = "class") -> np.ndarray:
    """Training labels: ignored frames -> IGNORE_INDEX, transition handled as in TrainConfig."""
    y = np.where(w.ignore, IGNORE_INDEX, w.y)
    if transition == "merge":
        y = merge_transition(y)
    elif transition == "drop":
        y = np.where(y == _TR, IGNORE_INDEX, y)
    return y


def class_weights(y: np.ndarray, n_classes: int = len(CLASSES), power: float = 1.0) -> np.ndarray:
    """Balanced weights n / (C * count_c) over the frames that count (y >= 0), raised to `power`
    (1 = balanced, 0 = every class 1). Classes without frames get 0."""
    y = y[y >= 0]
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = np.where(counts > 0, len(y) / (n_classes * np.maximum(counts, 1)), 0.0) ** power
    return np.where(counts > 0, w, 0.0).astype(np.float32)


def _gather(frames: torch.Tensor, index: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    return frames[index[rows]].transpose(1, 2)


@torch.no_grad()
def predict_windows(model: nn.Module, w: Windows, device: str, batch: int = 4096) -> np.ndarray:
    """(M, n_classes) probabilities for every window."""
    model.eval()
    frames = torch.from_numpy(w.frames).to(device)
    index = torch.from_numpy(w.index).to(device)
    out = []
    for s in range(0, len(w.y), batch):
        rows = torch.arange(s, min(s + batch, len(w.y)), device=device)
        out.append(torch.softmax(model(_gather(frames, index, rows)), dim=1).cpu())
    return torch.cat(out).numpy()


def macro_f1(y: np.ndarray, pred: np.ndarray, ignore: np.ndarray, merged: bool = True) -> float:
    """Macro-F1 over the frames that count. merged: transition and no_seal are one class (15)."""
    keep = ~ignore & (y >= 0)
    y, pred = y[keep], pred[keep]
    if merged:
        y, pred = merge_transition(y), merge_transition(pred)
    labels = MERGED_LABELS if merged else list(range(len(CLASSES)))
    from sklearn.metrics import f1_score            # here: live use (CNNStream) does not need sklearn
    return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))


def seal_fp_on_transition(y: np.ndarray, pred: np.ndarray, ignore: np.ndarray) -> float:
    """Share of scored transition frames predicted as a seal / ya / good."""
    tr = (y == _TR) & ~ignore
    return float(np.isin(pred[tr], SEAL_LIKE).mean()) if tr.any() else 0.0


def fit(train: Windows, cfg: TrainConfig, epochs: int, device: str,
        val: Windows | None = None, seed: int = 0) -> tuple[SealCNN, list[float]]:
    """Train for `epochs` epochs. Returns the model and the validation macro-F1 after each epoch."""
    torch.manual_seed(seed)
    model = make_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    y_np = targets(train, cfg.transition)
    loss_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights(y_np, power=cfg.class_weight_power)).to(device),
                                  ignore_index=IGNORE_INDEX)
    frames = torch.from_numpy(train.frames).to(device)
    index = torch.from_numpy(train.index).to(device)
    y = torch.from_numpy(y_np).to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    curve = []
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(y), device=device, generator=gen)
        for s in range(0, len(order), cfg.batch):
            rows = order[s:s + cfg.batch]
            if len(rows) < 2:                      # BatchNorm needs more than one sample
                continue
            loss = loss_fn(model(_gather(frames, index, rows)), y[rows])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if val is not None:
            pred = predict_windows(model, val, device).argmax(1)
            curve.append(macro_f1(val.y, pred, val.ignore))
    return model, curve


# ---------------------------------------------------------------- many models at once

class StackedSealCNN(nn.Module):
    """n independent SealCNNs in one module (grouped convolutions), trained in one pass.

    Input (B, n * in_dim, K): model m reads channels m*in_dim .. (m+1)*in_dim, its own batch.
    Output (B, n, n_classes). Every layer is per group (grouped Conv1d, per-channel BatchNorm,
    element-wise Dropout) and AdamW updates every number on its own, so training the stack
    is the same as training the n models one after the other, but with n times fewer GPU
    calls: a SealCNN is so small that a single one leaves the GPU idle most of the time.
    """

    def __init__(self, n: int, in_dim: int = FEATURE_DIM, n_classes: int = len(CLASSES), channels: int = 64,
                 layers: int = 3, kernel: int = 3, dropout: float = 0.2):
        super().__init__()
        self.n, self.in_dim, self.n_classes, self.channels = n, in_dim, n_classes, channels
        self.args = dict(in_dim=in_dim, n_classes=n_classes, channels=channels, layers=layers,
                         kernel=kernel, dropout=dropout)
        self.inp = nn.BatchNorm1d(n * in_dim)
        blocks, c = [], in_dim
        for i in range(layers):
            d = 2 ** i
            blocks += [nn.Conv1d(n * c, n * channels, kernel, padding=d * (kernel - 1) // 2, dilation=d, groups=n),
                       nn.BatchNorm1d(n * channels), nn.ReLU(), nn.Dropout(dropout)]
            c = channels
        self.body = nn.Sequential(*blocks)
        self.head = nn.Conv1d(n * 2 * channels, n * n_classes, 1, groups=n)   # n linear layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = self.body(self.inp(x)).view(b, self.n, self.channels, -1)
        feat = torch.cat([h.mean(dim=3), h[..., -1]], dim=2)              # (B, n, 2C) like SealCNN
        return self.head(feat.reshape(b, -1, 1)).view(b, self.n, self.n_classes)

    @torch.no_grad()
    def extract(self, m: int) -> SealCNN:
        """Model m as a stand-alone SealCNN (copied weights and BatchNorm statistics), on the CPU."""
        single = SealCNN(**self.args)
        for big, small in [(self.inp, single.inp)] + list(zip(self.body, single.body)):
            for name, t in small.state_dict().items():
                src = big.state_dict()[name]
                t.copy_(src if t.dim() == 0 else src[m * t.shape[0]:(m + 1) * t.shape[0]])
        k = self.n_classes
        single.head.weight.copy_(self.head.weight[m * k:(m + 1) * k, :, 0])
        single.head.bias.copy_(self.head.bias[m * k:(m + 1) * k])
        return single.eval()


def fit_many(trains: list[Windows], cfg: TrainConfig, epochs: int | list[int], device: str,
             vals: list[Windows | None] | None = None, seed: int = 0) -> tuple[list[SealCNN], list[list[float]]]:
    """Train one SealCNN per training set, all at once (StackedSealCNN). Same result as
    fit() on each set (up to random draws): own class weights, own shuffling, own epochs.

    epochs: one count for all, or one per model; model m is copied out at the end of its
    epochs[m]-th epoch (the stack keeps training until the longest one is done).
    vals: validation windows per model (or None) -> macro-F1 after each of its epochs.
    Every step takes cfg.batch windows from each set; an epoch of model m is len(set m) windows.
    Returns the models (on the CPU, eval mode) and the validation curves.
    """
    n = len(trains)
    epochs = [epochs] * n if isinstance(epochs, int) else list(epochs)
    vals = vals or [None] * n
    torch.manual_seed(seed)
    stack = StackedSealCNN(n, channels=cfg.channels, layers=cfg.layers, kernel=cfg.kernel,
                           dropout=cfg.dropout).to(device)
    opt = torch.optim.AdamW(stack.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                            fused=device == "cuda")

    # All training sets in one frame table and one window list.
    frame_off = np.cumsum([0] + [len(w.frames) for w in trains])
    win_off = np.cumsum([0] + [len(w.y) for w in trains])
    frames = torch.from_numpy(np.concatenate([w.frames for w in trains])).to(device)
    index = torch.from_numpy(np.concatenate([w.index + o for w, o in zip(trains, frame_off)])).to(device)
    ys = [targets(w, cfg.transition) for w in trains]
    y = torch.from_numpy(np.concatenate(ys)).to(device)
    weights = torch.from_numpy(np.stack([class_weights(t, power=cfg.class_weight_power) for t in ys])).to(device)

    b = cfg.batch
    sizes = [len(w.y) for w in trains]
    total = [int(np.ceil(e * m / b)) for e, m in zip(epochs, sizes)]
    steps = max(total)
    gen = torch.Generator(device=device).manual_seed(seed)
    schedule = []                                               # (steps, n, B) rows of `index`
    for m, size in enumerate(sizes):
        reps = int(np.ceil(steps * b / size))
        order = torch.cat([torch.randperm(size, device=device, generator=gen) for _ in range(reps)])
        schedule.append(order[:steps * b].view(steps, b) + int(win_off[m]))
    schedule = torch.stack(schedule, dim=1)

    # Step after which model m finishes epoch e (1-based).
    ends: dict[int, list[tuple[int, int]]] = {}
    for m, (e_max, size) in enumerate(zip(epochs, sizes)):
        for e in range(1, e_max + 1):
            ends.setdefault(int(np.ceil(e * size / b)) - 1, []).append((m, e))

    models: list[SealCNN | None] = [None] * n
    curves: list[list[float]] = [[] for _ in range(n)]
    cols = torch.arange(n, device=device)[None, :]
    stack.train()
    for s in range(steps):
        rows = schedule[s]                                      # (n, B)
        x = frames[index[rows]]                                 # (n, B, K, D)
        x = x.permute(1, 0, 3, 2).reshape(b, n * x.shape[3], x.shape[2])
        t = y[rows].T                                           # (B, n)
        logp = torch.log_softmax(stack(x), dim=2)
        valid = t != IGNORE_INDEX
        t0 = torch.where(valid, t, 0)
        nll = -logp.gather(2, t0[..., None])[..., 0]
        w = weights[cols, t0] * valid                           # CrossEntropyLoss(weight, ignore_index)
        loss = ((w * nll).sum(0) / w.sum(0).clamp_min(1e-12)).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        for m, e in ends.get(s, []):
            single = stack.extract(m)
            if vals[m] is not None:
                pred = predict_windows(single.to(device), vals[m], device).argmax(1)
                curves[m].append(macro_f1(vals[m].y, pred, vals[m].ignore))
            if e == epochs[m]:
                models[m] = single.cpu()
    return models, curves


# ---------------------------------------------------------------- real time

class CNNStream:
    """Real-time use: frames go in one at a time, (n_classes,) probabilities come out.

    Every frame must go in, with or without hands, because training windows contain the
    no-hand frames too (all-zero features): predict_proba() for frames to classify, push()
    for the rest (e.g. no hand, where the caller answers no_seal without the model).
    t_ms must not go backwards; call reset() when the stream restarts (new person, new take).
    The result equals the window build_windows() makes for the same frames.
    """

    def __init__(self, model: nn.Module, window_ms: int, hz: int = DEFAULT_HZ, info: dict | None = None):
        self.model = model.to("cpu").eval()
        self.window_ms, self.hz = window_ms, hz
        self.info = info or {}          # the model file's "extra" (persons, landmarks_dir, ...)
        self.offsets = window_offsets(window_ms, hz)
        self.reset()

    def reset(self) -> None:
        self._t: list[int] = []
        self._x: list[np.ndarray] = []

    def push(self, x: np.ndarray, t_ms: int) -> None:
        """Add one frame's features (FEATURE_DIM,) without predicting."""
        if self._t and t_ms < self._t[-1]:
            raise ValueError(f"t_ms went backwards ({self._t[-1]} -> {t_ms}); call reset() first")
        self._t.append(int(t_ms))
        self._x.append(np.asarray(x, dtype=np.float32))
        # Keep only what the oldest sample time can still use: frames after it, plus the
        # latest frame at or before it.
        oldest = sample_index(self._t, t_ms + self.offsets[0])
        if oldest > 0:
            del self._t[:oldest], self._x[:oldest]

    @torch.no_grad()
    def predict_proba(self, x: np.ndarray, t_ms: int) -> np.ndarray:
        """Add one frame and return (n_classes,) probabilities for it."""
        self.push(x, t_ms)
        idx = sample_index(self._t, t_ms + self.offsets)
        frames = np.stack(self._x + [np.zeros_like(self._x[0])])
        window = frames[np.where(idx >= 0, idx, len(self._x))]                  # (K, FEATURE_DIM)
        logits = self.model(torch.from_numpy(window.T[None].copy()))
        return torch.softmax(logits, dim=1)[0].numpy()


def save_model(path: Path, model: nn.Module, cfg: TrainConfig, extra: dict | None = None) -> None:
    """Weights + training config + FEATURE_VERSION + class list, in one file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), "classes": CLASSES,
                "feature_version": FEATURE_VERSION, "extra": extra or {}}, path)


def load_stream(path: Path) -> CNNStream:
    """CNNStream from a file written by save_model(). Refuses files made with other features."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["feature_version"] != FEATURE_VERSION:
        raise ValueError(f"{path} was trained with FEATURE_VERSION {saved['feature_version']}, "
                         f"features.py is now {FEATURE_VERSION}: retrain the model")
    if saved["classes"] != CLASSES:
        raise ValueError(f"{path} was trained with classes {saved['classes']}, config has {CLASSES}")
    cfg = TrainConfig(**saved["config"])
    model = make_model(cfg)
    model.load_state_dict(saved["state_dict"])
    return CNNStream(model, cfg.window_ms, cfg.hz, info=saved.get("extra", {}))


# ---------------------------------------------------------------- leave-one-person-out

def _chosen(seqs: list[Sequence], persons: list[str], cfg: TrainConfig, augmented: bool,
            angles: tuple[str, ...] | None = None) -> list[Sequence]:
    """Takes of `persons` at `angles` (default cfg.angles). augmented=True: training takes
    (augmented copies, side_lone_ignore, lone-hand negatives); False: recorded takes only."""
    angles = angles or cfg.angle_list()
    chosen = [s for s in seqs if s.person in persons and (augmented or s.copy == 0)
              and s.copy != EVAL_ONLY and take_angle(s.stem) in angles]
    if augmented and cfg.side_lone_ignore:
        chosen = [side_lone_ignored(s, cfg.two_hand_list()) for s in chosen]
    if augmented and cfg.negatives:
        chosen += lone_hand_negatives(chosen, cfg.negatives, np.random.default_rng(cfg.seed), cfg.modes(),
                                      cfg.lone_list())
    return chosen


def _windows(seqs: list[Sequence], persons: list[str], cfg: TrainConfig, augmented: bool,
             angles: tuple[str, ...] | None = None) -> Windows:
    """Training windows (augmented=True) or evaluation windows (recorded data only)."""
    return build_windows(_chosen(seqs, persons, cfg, augmented, angles), cfg.window_ms, cfg.hz)


EVAL_ONLY = -2      # copy number of impute's scoring-only one-hand-only takes


def _load(cfg: TrainConfig, persons: list[str] | None, landmarks_dir: Path = LANDMARKS_DIR) -> list[Sequence]:
    """Recorded + augmented takes (the same as dataset.load_sequences for the same seed),
    hands filled in if cfg.impute, plus one-hand-only takes (cfg.lone_whole for training,
    one per seal take for scoring). landmarks_dir: e.g. data/landmarks_wilor for WiLoR landmarks."""
    imp = dict(max_age_ms=cfg.impute_max_age_ms, near=cfg.impute_near) if cfg.impute else None
    return load_sequences_imputed(landmarks_dir=landmarks_dir, persons=persons, augment_copies=cfg.augment_copies, seed=cfg.seed,
                                  drop_hand_prob=cfg.drop_hand_prob, impute=imp, flag=bool(cfg.impute_flag),
                                  lone_whole=cfg.lone_whole)


ONE_HAND_REPORT = ["tiger", "ram", "snake", "monkey", "boar"]


def one_hand_whole_fp(model: nn.Module, seqs: list[Sequence], cfg: TrainConfig, device: str) -> dict:
    """Share of the held frames of one-hand-only takes (EVAL_ONLY) predicted as a seal / ya /
    good: all seals, each of ONE_HAND_REPORT, and the other seals together."""
    negs = [s for s in seqs if s.copy == EVAL_ONLY]
    if not negs:
        return {}
    w = build_windows(negs, cfg.window_ms, cfg.hz)
    seal = np.isin(predict_windows(model, w, device).argmax(1), SEAL_LIKE)
    item = np.array([take_item(negs[k].stem) for k in w.take])
    out = {"all": float(seal.mean())}
    for name in ONE_HAND_REPORT:
        if (item == name).any():
            out[name] = float(seal[item == name].mean())
    rest = ~np.isin(item, ONE_HAND_REPORT)
    if rest.any():
        out["others"] = float(seal[rest].mean())
    return out


def lone_hand_fp(model: nn.Module, seqs: list[Sequence], cfg: TrainConfig, device: str) -> dict:
    """For each negative mode: share of the changed held frames predicted as a seal / ya / good."""
    rng = np.random.default_rng(12345)
    recorded = [s for s in seqs if s.copy == 0]
    donors = swap_donors(recorded)
    out = {}
    for mode in NEGATIVE_MODES:
        negs = [lone_hand_version(s, mode, rng, donors) for s in recorded
                if take_item(s.stem) in LONE_HAND_SOURCES]
        w = build_windows(negs, cfg.window_ms, cfg.hz)
        if not len(w.y):
            continue
        pred = predict_windows(model, w, device).argmax(1)
        out[mode] = float(np.isin(pred, SEAL_LIKE).mean())
    return out


def confusion_share(y: np.ndarray, pred: np.ndarray, ignore: np.ndarray, true: str, as_: str) -> float:
    """Share of the scored frames of class `true` predicted as `as_` (NaN if there are none)."""
    m = ~ignore & (y == CLASSES.index(true))
    return float((pred[m] == CLASSES.index(as_)).mean()) if m.any() else float("nan")


def evaluate(model: nn.Module, seqs: list[Sequence], persons: list[str], cfg: TrainConfig,
             device: str) -> tuple[dict, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Scores of a trained model on the recorded takes of `persons` (every angle): macro-F1
    (all, front, side), false seals on transition frames, lone-hand / one-hand-only false seals,
    tiger <-> ram mix-ups. Also returns (y, pred, ignore) of the scored windows."""
    model = model.to(device)
    recorded = _chosen(seqs, persons, cfg, False, ANGLES)
    tw = build_windows(recorded, cfg.window_ms, cfg.hz)
    front = np.array([take_angle(recorded[k].stem) == "front" for k in tw.take])
    pred = predict_windows(model, tw, device).argmax(1)
    mine = [s for s in seqs if s.person in persons]
    mine_front = [s for s in mine if take_angle(s.stem) == "front"]

    def f1(m):
        return macro_f1(tw.y[m], pred[m], tw.ignore[m]) if m.any() else float("nan")

    scores = {
        "macro_f1": macro_f1(tw.y, pred, tw.ignore),
        "macro_f1_16": macro_f1(tw.y, pred, tw.ignore, merged=False),
        "macro_f1_front": f1(front),
        "macro_f1_side": f1(~front),
        "seal_fp_on_transition": seal_fp_on_transition(tw.y, pred, tw.ignore),
        "seal_fp_on_transition_front": seal_fp_on_transition(tw.y[front], pred[front], tw.ignore[front]),
        "lone_hand_fp": lone_hand_fp(model, mine, cfg, device),
        "lone_hand_fp_front": lone_hand_fp(model, mine_front, cfg, device),
        "one_hand_whole_fp": one_hand_whole_fp(model, mine, cfg, device),
        "one_hand_whole_fp_front": one_hand_whole_fp(model, mine_front, cfg, device),
        "tiger_as_ram": confusion_share(tw.y, pred, tw.ignore, "tiger", "ram"),
        "ram_as_tiger": confusion_share(tw.y, pred, tw.ignore, "ram", "tiger"),
    }
    if len(persons) > 1:                      # several persons: each one on its own too
        scores["per_person"] = {}
        for p in persons:
            m = tw.person == p
            scores["per_person"][p] = {
                "macro_f1": f1(m), "macro_f1_front": f1(m & front), "macro_f1_side": f1(m & ~front),
                "seal_fp_on_transition_front": seal_fp_on_transition(tw.y[m & front], pred[m & front],
                                                                     tw.ignore[m & front]),
            }
    return scores, (tw.y, pred, tw.ignore)


def cpu_latency_ms(model: nn.Module, k: int, runs: int = 500) -> float:
    """Median time of one forward pass of a single window on the CPU, in ms."""
    model = model.to("cpu").eval()
    x = torch.zeros(1, FEATURE_DIM, k)
    times = []
    with torch.no_grad():
        for _ in range(50):
            model(x)
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def lopo(cfg: TrainConfig, device: str, persons: list[str] | None = None, log=print,
         landmarks_dir: Path = LANDMARKS_DIR) -> dict:
    """Leave-one-person-out evaluation (see module docstring). Returns a JSON-able dict."""
    seqs = _load(cfg, persons, landmarks_dir)
    persons = sorted({s.person for s in seqs})
    # Every (test, validation) pair at once, then every test person's final model at once.
    pairs = [(test, val) for test in persons for val in persons if val != test]
    _, inner = fit_many([_windows(seqs, [p for p in persons if p not in (t, v)], cfg, True) for t, v in pairs],
                        cfg, cfg.epochs, device, vals=[_windows(seqs, [v], cfg, False) for _, v in pairs],
                        seed=cfg.seed)
    curves = {test: [c for (t, _), c in zip(pairs, inner) if t == test] for test in persons}
    for (t, v), c in zip(pairs, inner):
        log(f"  test {t} val {v}: best val F1 {max(c):.3f} at epoch {int(np.argmax(c)) + 1}")
    best = {test: int(np.argmax(np.mean(curves[test], axis=0))) + 1 for test in persons}
    finals, _ = fit_many([_windows(seqs, [p for p in persons if p != test], cfg, True) for test in persons],
                         cfg, [best[test] for test in persons], device, seed=cfg.seed)

    folds, all_y, all_pred, all_ign = [], [], [], []
    for test, model in zip(persons, finals):
        scores, (y_t, pred_t, ign_t) = evaluate(model, seqs, [test], cfg, device)
        mean_curve = np.mean(curves[test], axis=0)
        log(f"test {test}: {best[test]} epochs, macro-F1 {scores['macro_f1']:.3f}, seal FP on transition "
            f"{scores['seal_fp_on_transition']:.3f}, lone-hand FP "
            + " ".join(f"{k} {v:.2f}" for k, v in scores["lone_hand_fp"].items()))
        folds.append({"test": test, "epochs": best[test], **scores,
                      "val_f1": float(mean_curve.max()),
                      "val_curves": [list(map(float, c)) for c in curves[test]]})
        all_y.append(y_t)
        all_pred.append(pred_t)
        all_ign.append(ign_t)

    y, pred, ign = np.concatenate(all_y), np.concatenate(all_pred), np.concatenate(all_ign)
    keep = ~ign
    labels = list(range(len(CLASSES)))
    from sklearn.metrics import confusion_matrix, f1_score
    per_class = f1_score(y[keep], pred[keep], labels=labels, average=None, zero_division=0)
    k = len(window_offsets(cfg.window_ms, cfg.hz))
    return {
        "config": asdict(cfg),
        "feature_version": FEATURE_VERSION,
        "k": k,
        "params": sum(p.numel() for p in model.parameters()),
        "cpu_latency_ms": cpu_latency_ms(model, k),
        "folds": folds,
        # Choose settings by this one: it never looks at the test person.
        "inner_val_f1": float(np.mean([f["val_f1"] for f in folds])),
        "mean_macro_f1": float(np.mean([f["macro_f1"] for f in folds])),       # 15 classes
        "pooled_macro_f1": macro_f1(y, pred, ign),
        "mean_macro_f1_16": float(np.mean([f["macro_f1_16"] for f in folds])),
        "mean_macro_f1_front": float(np.mean([f["macro_f1_front"] for f in folds])),
        "mean_macro_f1_side": float(np.mean([f["macro_f1_side"] for f in folds])),
        "seal_fp_on_transition": seal_fp_on_transition(y, pred, ign),
        "seal_fp_on_transition_front": float(np.mean([f["seal_fp_on_transition_front"] for f in folds])),
        "lone_hand_fp": {m: float(np.mean([f["lone_hand_fp"][m] for f in folds if m in f["lone_hand_fp"]]))
                         for m in NEGATIVE_MODES},
        "lone_hand_fp_front": {m: float(np.mean([f["lone_hand_fp_front"][m] for f in folds
                                                 if m in f["lone_hand_fp_front"]])) for m in NEGATIVE_MODES},
        "one_hand_whole_fp": {k: float(np.mean([f["one_hand_whole_fp"][k] for f in folds if k in f["one_hand_whole_fp"]]))
                              for k in ["all", *ONE_HAND_REPORT, "others"]},
        "one_hand_whole_fp_front": {k: float(np.mean([f["one_hand_whole_fp_front"][k] for f in folds
                                                      if k in f["one_hand_whole_fp_front"]]))
                                    for k in ["all", *ONE_HAND_REPORT, "others"]},
        "per_class_f1": dict(zip(CLASSES, map(float, per_class))),
        "confusion": confusion_matrix(y[keep], pred[keep], labels=labels).tolist(),
        "scored_frames": int(keep.sum()),
        "ignored_frames": int(ign.sum()),
    }


def train_final(cfg: TrainConfig, device: str, persons: list[str] | None = None,
                log=print, landmarks_dir: Path = LANDMARKS_DIR) -> tuple[SealCNN, dict]:
    """Model for real-time use, trained on every person.

    The epoch count is chosen the same way as inside lopo(): every person is the validation
    person once (trained on the others), the curves are averaged.
    """
    seqs = _load(cfg, persons, landmarks_dir)
    persons = sorted({s.person for s in seqs})
    _, curves = fit_many([_windows(seqs, [p for p in persons if p != val], cfg, True) for val in persons],
                         cfg, cfg.epochs, device, vals=[_windows(seqs, [val], cfg, False) for val in persons],
                         seed=cfg.seed)
    for val, curve in zip(persons, curves):
        log(f"  val {val}: best val F1 {max(curve):.3f} at epoch {int(np.argmax(curve)) + 1}")
    mean_curve = np.mean(curves, axis=0)
    epochs = int(np.argmax(mean_curve)) + 1
    (model,), _ = fit_many([_windows(seqs, persons, cfg, True)], cfg, epochs, device, seed=cfg.seed)
    info = {"persons": persons, "epochs": epochs, "val_f1": float(mean_curve.max()),
            "landmarks_dir": Path(landmarks_dir).name, "landmarks": landmark_source(landmarks_dir)}
    log(f"final model: {epochs} epochs on {persons}, mean val F1 {info['val_f1']:.3f}")
    return model.cpu(), info


def main():
    ap = argparse.ArgumentParser(description="Leave-one-person-out evaluation of the 1D-CNN, "
                                             "or (--final) training the model for real-time use.")
    for name, value in asdict(TrainConfig()).items():
        ap.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    ap.add_argument("--window", dest="window_ms", type=int, default=argparse.SUPPRESS, help="same as --window-ms")
    ap.add_argument("--out", type=Path, default=None, help="result JSON (default: RESULTS_DIR/w<W>_hz<Hz>_s<seed>.json)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--persons", default=None, help="comma-separated persons to use (default: everyone)")
    ap.add_argument("--landmarks-dir", type=Path, default=LANDMARKS_DIR,
                    help="landmark files to train on (default data/landmarks; data/landmarks_wilor for WiLoR)")
    ap.add_argument("--final", type=Path, default=None,
                    help="train on every person (or --persons) and save the model here, e.g. models/cnn_w500.pt")
    args = vars(ap.parse_args())
    out, final, device = args.pop("out"), args.pop("final"), args.pop("device")
    persons = args.pop("persons")
    landmarks_dir = args.pop("landmarks_dir")
    persons = persons.split(",") if persons else None
    cfg = TrainConfig(**args)
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available (laptop in power-saving mode?). Use --device cpu to train on the CPU.")
    print(f"device {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}), persons {persons or 'all'}, config {asdict(cfg)}")

    if final is not None:
        model, info = train_final(cfg, device, persons, landmarks_dir=landmarks_dir)
        save_model(final, model, cfg, extra=info)
        print(f"saved {final}")
        return

    t0 = time.time()
    result = lopo(cfg, device, persons, landmarks_dir=landmarks_dir)
    result["landmarks_dir"] = Path(landmarks_dir).name
    result["landmarks"] = landmark_source(landmarks_dir)
    result["seconds"] = round(time.time() - t0, 1)
    out = out or RESULTS_DIR / (f"w{cfg.window_ms}_hz{cfg.hz}_{cfg.transition}"
                                f"_drop{cfg.drop_hand_prob:g}_neg{cfg.negatives}{'_swap' if 'swap' in cfg.modes() else ''}"
                                f"_cw{cfg.class_weight_power:g}"
                                f"{'' if cfg.angle_list() == ANGLES else '_' + '-'.join(cfg.angle_list())}"
                                f"{'_sidelone' if cfg.side_lone_ignore else ''}"
                                f"{'' if Path(landmarks_dir).name == LANDMARKS_DIR.name else '_' + Path(landmarks_dir).name}"
                                f"_{'-'.join(persons) if persons else 'all'}_s{cfg.seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"inner val F1 {result['inner_val_f1']:.3f} | test: mean macro-F1 {result['mean_macro_f1']:.3f} "
          f"(16-class {result['mean_macro_f1_16']:.3f}; front {result['mean_macro_f1_front']:.3f}, "
          f"side {result['mean_macro_f1_side']:.3f}), seal FP on transition {result['seal_fp_on_transition']:.3f}, "
          f"lone-hand FP " + " ".join(f"{k} {v:.2f}" for k, v in result["lone_hand_fp"].items()) + ", "
          f"{result['params']} params, CPU {result['cpu_latency_ms']:.2f} ms/window, {result['seconds']} s")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
