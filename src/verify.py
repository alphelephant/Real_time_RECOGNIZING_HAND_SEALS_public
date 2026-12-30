# Seal verifier: per-seal rules ("these conditions must hold"), chosen from the data.
"""
A classifier only learns what tells its classes apart, so near misses (hands apart, wrong
hand on top, thumb not out) still come out as the seal. The verifier checks the conditions a
seal needs, and the failed condition is also the coaching hint.

Same procedure for every class; only the chosen conditions differ:
1. Interpretable features of every frame (FEATURES: finger bend, thumb, palm direction,
   distance and position of the hands, fingertip contact, number of hands).
2. For each class, a feature becomes a condition if
   - consistent: each training person's held frames fall inside the range taken from the
     other training persons (>= COVERAGE_MIN), so it carries over to a new person, and
   - useful: it rejects near misses made from the class's own frames (near_misses():
     hands far apart, upside down, a hand swapped, rotated, mirrored, one finger changed,
     one hand left, one fingertip lifted off the other hand) and other classes' frames.
   Conditions are added greedily while every person keeps >= RETENTION_MIN of its frames,
   up to MAX_RULES. A range is widened by MARGIN times its IQR, but at least MIN_WIDTH times
   the feature's IQR over every class, so a feature that happens to be nearly the same for
   every training person does not get a range too narrow for a new one.
3. check(): a frame passes when every condition holds (a condition on a feature that cannot
   be measured, e.g. "hands touch" with one hand seen, does not fail it); the condition
   furthest out of its range is the hint.

Leave-one-person-out evaluation, alone and on top of an SVM (results: document/驗證器結果/):
    python src/verify.py --angles front
Rules for the live demo, one file per landmark source (config/app.yaml picks it by --tracker):
    python src/verify.py --angles front,left,right --margin 2 --save models/seal_rules.yaml
    python src/verify.py --angles front,left,right --margin 2 --landmarks-dir data/landmarks_wilor \
        --save models/seal_rules_wilor.yaml
The rules file's meta records the landmark source, so app.py turns the verifier off for the
other tracker.
"""
import argparse
import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

import labels as lb
from config import CLASSES, GESTURES, LABELS_DIR, LANDMARKS_DIR, NO_SEAL, ROOT, SEALS, TRANSITION, landmark_source
from dataset import IGNORE_MARGIN_MS, class_index, ignore_mask

RESULTS_DIR = ROOT / "document" / "驗證器結果"
TARGETS = SEALS + GESTURES                     # classes that get rules
_TR, _NS = CLASSES.index(TRANSITION), CLASSES.index(NO_SEAL)

WRIST = 0
FINGERS = {"thumb": [1, 2, 3, 4], "index": [5, 6, 7, 8], "middle": [9, 10, 11, 12],
           "ring": [13, 14, 15, 16], "pinky": [17, 18, 19, 20]}
TIPS = [4, 8, 12, 16, 20]
PALM = [0, 5, 9, 13, 17]
SIDES = ("L", "R")                             # tracker's "Left" / "Right" = slot 0 / 1 of a take
SIDE_EN = {"L": "left ", "R": "right "}         # camera not mirrored: the tracker's label is the real hand


# ---------------------------------------------------------------- features

def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 1e-9, n, np.nan)


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in degrees between vectors along the last axis."""
    return np.degrees(np.arccos(np.clip((_unit(a) * _unit(b)).sum(-1), -1, 1)))


def hand_features(h: np.ndarray) -> dict[str, np.ndarray]:
    """(N, 21, 3) one hand in pixels (NaN = missing) -> per-frame features of that hand."""
    palm = np.linalg.norm(h[:, 9] - h[:, WRIST], axis=1)
    palm = np.where(palm > 1e-6, palm, np.nan)
    out = {}
    for name, pts in FINGERS.items():
        chain = h[:, [WRIST] + pts]                       # (N, 5, 3)
        seg = np.diff(chain, axis=1)                      # (N, 4, 3)
        bends = _angle(seg[:, :-1], seg[:, 1:])           # bend at each joint
        out[f"curl_{name}"] = bends[:, 1:].sum(1) if name == "thumb" else bends.sum(1)
        out[f"ext_{name}"] = np.linalg.norm(h[:, pts[-1]] - h[:, WRIST], axis=1) / palm
    out["thumb_out"] = np.linalg.norm(h[:, 4] - h[:, 5], axis=1) / palm
    dirs = {n: h[:, p[-1]] - h[:, p[0]] for n, p in FINGERS.items()}
    for a, b in [("thumb", "index"), ("index", "middle"), ("middle", "ring"), ("ring", "pinky")]:
        out[f"spread_{a}_{b}"] = _angle(dirs[a], dirs[b])
    d = _unit(h[:, 9, :2] - h[:, WRIST, :2])
    out["dir_x"], out["dir_y"] = d[:, 0], d[:, 1]
    nrm = _unit(np.cross(h[:, 5] - h[:, WRIST], h[:, 17] - h[:, WRIST]))
    out["normal_x"], out["normal_y"], out["normal_z"] = nrm[:, 0], nrm[:, 1], nrm[:, 2]
    return out


def pair_features(left: np.ndarray, right: np.ndarray) -> dict[str, np.ndarray]:
    """(N, 21, 3) both hands in pixels -> features of the two together (NaN unless both)."""
    pl = np.linalg.norm(left[:, 9] - left[:, WRIST], axis=1)
    pr = np.linalg.norm(right[:, 9] - right[:, WRIST], axis=1)
    unit = (pl + pr) / 2
    unit = np.where(unit > 1e-6, unit, np.nan)
    off = (right[:, WRIST, :2] - left[:, WRIST, :2]) / unit[:, None]    # image y grows downward
    out = {"wrist_dist": np.linalg.norm(off, axis=1), "dx": off[:, 0], "dy": off[:, 1],
           "abs_dx": np.abs(off[:, 0]), "abs_dy": np.abs(off[:, 1])}
    nl = _unit(np.cross(left[:, 5] - left[:, WRIST], left[:, 17] - left[:, WRIST]))
    nr = _unit(np.cross(right[:, 5] - right[:, WRIST], right[:, 17] - right[:, WRIST]))
    out["normals_dot"] = (nl * nr).sum(1)
    dl, dr = _unit(left[:, 9, :2] - left[:, WRIST, :2]), _unit(right[:, 9, :2] - right[:, WRIST, :2])
    out["dirs_dot"] = (dl * dr).sum(1)
    dist = np.linalg.norm(left[:, :, None, :2] - right[:, None, :, :2], axis=3) / unit[:, None, None]  # (N, 21, 21)
    out["min_contact"] = dist.min(axis=(1, 2))
    for name, tip in zip(FINGERS, TIPS):
        out[f"tip_L_{name}"] = dist[:, tip, :].min(1)     # left fingertip -> nearest right-hand point
        out[f"tip_R_{name}"] = dist[:, :, tip].min(1)
    cl, cr = left[:, PALM, :2].mean(1), right[:, PALM, :2].mean(1)
    out["center_dist"] = np.linalg.norm(cr - cl, axis=1) / unit
    return out


def frame_features(hands: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """(N, 2, 21, 3) hands in pixels (slot 0 = Left, 1 = Right, NaN = missing) ->
    (N, F) features, NaN where a feature cannot be measured, and the feature names."""
    with np.errstate(all="ignore"):
        return _frame_features(hands)


def _frame_features(hands: np.ndarray) -> tuple[np.ndarray, list[str]]:
    left, right = hands[:, 0], hands[:, 1]
    present = ~np.isnan(hands[:, :, WRIST, 0])
    cols = {"n_hands": present.sum(1).astype(np.float64)}
    per = {s: hand_features(h) for s, h in zip(SIDES, (left, right))}
    for s in SIDES:
        for k, v in per[s].items():
            cols[f"{s}_{k}"] = v
    for k in per["L"]:                                   # either hand: for one-hand gestures
        both = np.stack([per["L"][k], per["R"][k]], axis=1)
        any_seen = ~np.isnan(both).all(1)
        cols[f"min_{k}"] = np.where(any_seen, np.where(np.isnan(both), np.inf, both).min(1), np.nan)
        cols[f"max_{k}"] = np.where(any_seen, np.where(np.isnan(both), -np.inf, both).max(1), np.nan)
    cols.update(pair_features(left, right))
    names = list(cols)
    return np.column_stack([cols[n] for n in names]).astype(np.float64), names


def feature_names() -> list[str]:
    return frame_features(np.full((1, 2, 21, 3), np.nan))[1]


def hint(name: str, too_high: bool) -> str:
    """Coaching hint (English, so cv2 can draw it) for feature `name` above (too_high) or below its range."""
    if name == "n_hands":
        return "Show both hands" if not too_high else "Use one hand only"
    side, _, rest = name.partition("_")
    if side in SIDE_EN or side in ("min", "max"):
        who = SIDE_EN.get(side, "")
        kind, _, part = rest.partition("_")
        if kind == "curl":
            return f"Straighten {who}{part}" if too_high else f"Bend {who}{part}"
        if kind == "ext":
            return f"Bend {who}{part}" if too_high else f"Straighten {who}{part}"
        if kind == "thumb":
            return f"Tuck {who}thumb in" if too_high else f"Stick {who}thumb out"
        if kind == "spread":
            a, b = part.split("_")
            return f"Close {who}{a} and {b}" if too_high else f"Spread {who}{a} and {b}"
        if kind == "dir":
            return f"Turn {who or 'the '}hand (direction)"
        if kind == "normal":
            return f"Turn {who or 'the '}palm (facing)"
    if name.startswith("tip_"):
        _, s, f = name.split("_")
        mine, other = SIDE_EN[s], SIDE_EN["R" if s == "L" else "L"]
        # The range may or may not include touching: say which way to move, not "should touch".
        return f"Move {mine}{f} closer to {other}hand" if too_high else f"Move {mine}{f} away from {other}hand"
    return {
        "wrist_dist": ("Hands closer", "Hands further apart"),
        "dx": ("Left / right position of the hands", "Left / right position of the hands"),
        "dy": ("Right hand higher (or left lower)", "Right hand lower (or left higher)"),
        "abs_dx": ("Hands closer side to side", "Hands further apart side to side"),
        "abs_dy": ("Hands at the same height", "One hand above the other"),
        "normals_dot": ("Angle between the palms", "Angle between the palms"),
        "dirs_dot": ("Direction of the hands", "Direction of the hands"),
        "min_contact": ("Hands should touch", "Hands overlap too much"),
        "center_dist": ("Hands closer", "Hands further apart"),
    }.get(name, (f"{name} too high", f"{name} too low"))[0 if too_high else 1]


# ---------------------------------------------------------------- data

class Take(NamedTuple):
    stem: str
    person: str
    angle: str
    item: str
    t_ms: np.ndarray
    hands: np.ndarray     # (N, 2, 21, 3) pixels (x * w, y * h, z * w), NaN = missing
    size: tuple[int, int]
    y: np.ndarray         # (N,) index into CLASSES, -1 = no label
    ignore: np.ndarray    # (N,) dataset.ignore_mask


def load_takes(persons: list[str] | None = None, landmarks_dir: Path = LANDMARKS_DIR,
               labels_dir: Path = LABELS_DIR) -> list[Take]:
    out = []
    for path in sorted(Path(landmarks_dir).glob("*.npz")):
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            if persons is not None and meta["person"] not in persons:
                continue
            t, left, right = z["t_ms"].astype(np.int64), z["left"], z["right"]
        segments = lb.load_labels(Path(labels_dir) / f"{path.stem}.csv")
        names = [lb.label_at(segments, ms) for ms in t]
        y = np.array([-1 if s is None else class_index(s) for s in names], dtype=np.int64)
        size = (meta["image_w"], meta["image_h"])
        unit = np.array([size[0], size[1], size[0]], dtype=np.float64)
        hands = np.stack([left, right], axis=1).astype(np.float64) * unit
        _, item, angle, _ = path.stem.split("_")
        out.append(Take(path.stem, meta["person"], angle, item, t, hands, size, y,
                        ignore_mask(t, segments, IGNORE_MARGIN_MS)))
    return out


def held(take: Take) -> np.ndarray:
    """Frames of the take's own seal / gesture (not ignored, at least one hand)."""
    if take.item not in TARGETS:
        return np.zeros(len(take.y), bool)
    return (take.y == CLASSES.index(take.item)) & ~take.ignore & ~np.isnan(take.hands[:, :, WRIST, 0]).all(1)


# ---------------------------------------------------------------- near misses

NEAR_MISS_MODES = ("far", "flip", "swap", "rotate", "mirror", "finger", "one_hand", "lift")
LIFT_TOUCH = 0.5            # lift: fingertips this close to the other hand (palm lengths, take median) count as touching
LIFT_DIST = (0.8, 1.5)      # lift: the chosen fingertip is moved this far away from the other hand (palm lengths)


def _palm_len(h: np.ndarray) -> np.ndarray:
    return np.linalg.norm(h[..., 9, :2] - h[..., WRIST, :2], axis=-1)


def _set_finger(h: np.ndarray, finger: str, straight: bool) -> np.ndarray:
    """One hand (N, 21, 3): put `finger` straight out, or folded into the palm."""
    h = h.copy()
    pts = FINGERS[finger]
    if straight:
        # Continue the line wrist -> MCP (thumb: CMC -> MCP), keeping every segment's length.
        if finger == "thumb":
            u, base, rest = _unit(h[:, 2] - h[:, 1]), 2, [3, 4]
        else:
            u, base, rest = _unit(h[:, pts[0]] - h[:, WRIST]), pts[0], pts[1:]
        seg = {p: np.linalg.norm(h[:, p] - h[:, p - 1], axis=1, keepdims=True) for p in rest}
        prev = h[:, base]
        for p in rest:
            prev = prev + u * seg[p]
            h[:, p] = prev
    else:
        if finger == "thumb":
            target, start, rest = h[:, 9], h[:, 2], [(3, 0.5), (4, 0.85)]
        else:
            target, start, rest = h[:, PALM].mean(1), h[:, pts[0]], list(zip(pts[1:], (0.35, 0.55, 0.7)))
        for p, a in rest:
            h[:, p] = start + a * (target - start)
    return h


def near_misses(take: Take, mode: str, rng: np.random.Generator, donors: list[np.ndarray]) -> np.ndarray:
    """Hands of the held frames changed into a near miss, (M, 2, 21, 3); M may be 0.

    One random choice per take (which hand, how far, which finger...), so the frames of a
    take stay alike. donors: (n, 21, 3) hands of other classes' held frames, per side.
    """
    h = take.hands[held(take)].copy()
    both = ~np.isnan(h[:, :, WRIST, 0]).any(1)
    side = int(rng.integers(2))
    if mode == "far":
        h = h[both]
        unit = _palm_len(h).mean(1)
        a, d = rng.uniform(0, 2 * np.pi), rng.uniform(3.5, 6.0)
        target = h[:, 0, WRIST, :2] + (d * unit)[:, None] * np.array([np.cos(a), np.sin(a)])
        h[:, 1, :, :2] += (target - h[:, 1, WRIST, :2])[:, None]
    elif mode == "flip":
        h = h[both]
        unit = _palm_len(h).mean(1)
        dy = h[:, 1, WRIST, 1] - h[:, 0, WRIST, 1]
        h = h[np.abs(dy) >= 0.5 * unit]
        dy = h[:, 1, WRIST, 1] - h[:, 0, WRIST, 1]
        h[:, 1, :, 1] -= 2 * dy[:, None]                 # the other hand on the other side, same shape
    elif mode == "swap":
        h = h[both]
        pool = donors[side]
        if len(h) and len(pool):
            d = pool[(np.arange(len(h)) + rng.integers(len(pool))) % len(pool)]
            scale = (_palm_len(h[:, side]) / _palm_len(d))[:, None, None]
            h[:, side] = h[:, side, WRIST][:, None] + (d - d[:, WRIST][:, None]) * scale
    elif mode in ("rotate", "mirror"):
        seen = ~np.isnan(h[:, side, WRIST, 0])
        h = h[seen]
        rel = h[:, side] - h[:, side, WRIST][:, None]
        if mode == "rotate":
            a = np.deg2rad(rng.choice([90, 180, 270]))
            x, y = rel[..., 0], rel[..., 1]
            rel[..., 0], rel[..., 1] = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
        else:
            rel[..., 0] *= -1
        h[:, side] = h[:, side, WRIST][:, None] + rel
    elif mode == "finger":
        seen = ~np.isnan(h[:, side, WRIST, 0])
        h = h[seen]
        if len(h):
            finger = list(FINGERS)[rng.integers(5)]
            ext = hand_features(h[:, side])[f"ext_{finger}"]
            straight = np.nanmedian(ext) < (1.2 if finger == "thumb" else 1.6)   # bent now -> straighten
            h[:, side] = _set_finger(h[:, side], finger, straight)
    elif mode == "one_hand":
        h = h[both]
        h[:, side] = np.nan
    elif mode == "lift":
        # One fingertip that touches the other hand in this take moves LIFT_DIST palm lengths away
        # from it; the finger's joints follow part of the way, so the finger stays in one piece.
        # Takes with no touching fingertip on that side give no near misses.
        h = h[both]
        if len(h):
            other = 1 - side
            unit = _palm_len(h[:, side])                                            # (M,)
            gap = np.linalg.norm(h[:, side, TIPS, None, :2] - h[:, other, None, :, :2], axis=3)   # (M, 5, 21)
            nearest = gap.argmin(2)                                                 # (M, 5)
            touching = np.flatnonzero(np.nanmedian(gap.min(2) / unit[:, None], axis=0) < LIFT_TOUCH)
            if not len(touching):
                return h[:0]
            k = int(touching[rng.integers(len(touching))])
            joints = FINGERS[list(FINGERS)[k]][1:]                                  # all but the base
            away = _unit(h[:, side, TIPS[k], :2] - h[np.arange(len(h)), other, nearest[:, k], :2])
            away = np.where(np.isnan(away), np.array([0.0, -1.0]), away)              # tip on the other hand: lift up
            shift = (rng.uniform(*LIFT_DIST) * unit)[:, None] * away                 # (M, 2)
            for a, p in zip(np.linspace(0, 1, len(joints) + 1)[1:], joints):
                h[:, side, p, :2] += a * shift
    else:
        raise ValueError(f"mode must be one of {NEAR_MISS_MODES}, not {mode!r}")
    return h


def donor_pool(takes: list[Take], exclude: str) -> list[np.ndarray]:
    """Per side, (n, 21, 3) hands from held two-hand frames of every class except `exclude`."""
    out = [[], []]
    for t in takes:
        if t.item == exclude or t.item not in TARGETS:
            continue
        h = t.hands[held(t)]
        h = h[~np.isnan(h[:, :, WRIST, 0]).any(1)]
        for s in (0, 1):
            out[s].append(h[:, s])
    return [np.concatenate(o) if o else np.zeros((0, 21, 3)) for o in out]


# ---------------------------------------------------------------- choosing the rules

COVERAGE_MIN = 0.90     # each person's frames inside the range taken from the others
RETENTION_MIN = 0.90    # each person keeps this share of its frames under all rules together
MARGIN = 0.25           # range widened by this many IQRs on both sides
QUANTILES = (0.025, 0.975)
MIN_GAIN = 0.01
MAX_RULES = 12          # was 8; with "lift" there are more useful fingertip rules to choose
MIN_WIDTH = 0.1         # the widening (margin * IQR) uses at least this share of the feature's IQR over all classes

PER_SEAL_PATH = ROOT / "config" / "verify_rules.yaml"
PER_SEAL_KEYS = {"require", "exclude", "margin", "max_rules", "coverage_min", "retention_min", "min_gain"}


def load_per_seal(path: Path | str = PER_SEAL_PATH) -> dict[str, dict]:
    """Per-seal settings for choosing the rules (config/verify_rules.yaml): seal -> {require: [...],
    exclude: [...], margin / max_rules / coverage_min / retention_min / min_gain}. Checks every name."""
    import yaml
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    known = set(feature_names())
    for cls, opts in doc.items():
        if cls not in TARGETS:
            raise ValueError(f"{path}: {cls!r} is not a seal or gesture ({', '.join(TARGETS)})")
        opts = opts or {}
        doc[cls] = opts
        bad = set(opts) - PER_SEAL_KEYS
        if bad:
            raise ValueError(f"{path}: {cls}: unknown settings {sorted(bad)} (known: {sorted(PER_SEAL_KEYS)})")
        for key in ("require", "exclude"):
            names = opts.get(key) or []
            if not isinstance(names, list):
                raise ValueError(f"{path}: {cls}: {key} must be a list of feature names")
            unknown = [n for n in names if n not in known]
            if unknown:
                raise ValueError(f"{path}: {cls}: unknown features in {key}: {unknown} "
                                 f"(python src/verify.py --list-features)")
        if set(opts.get("require") or []) & set(opts.get("exclude") or []):
            raise ValueError(f"{path}: {cls}: a feature cannot be both required and excluded")
    return doc


def seal_settings(cls: str, settings: dict, per_seal: dict[str, dict] | None) -> dict:
    """fit_spec() keyword arguments for one class: the common settings, then that class's own."""
    own = (per_seal or {}).get(cls) or {}
    out = {**settings, **{k: v for k, v in own.items() if k not in ("require", "exclude")}}
    out["require"] = list(own.get("require") or [])
    out["exclude"] = list(own.get("exclude") or [])
    return out


@dataclass
class Rule:
    feature: str
    lo: float
    hi: float
    scale: float          # IQR, to measure how far out of range a value is

    def outside(self, v: np.ndarray) -> np.ndarray:
        """How far out of range, in IQRs (0 inside or unmeasurable)."""
        with np.errstate(invalid="ignore"):
            d = np.maximum(self.lo - v, v - self.hi) / max(self.scale, 1e-6)
        return np.where(np.isnan(v), 0.0, np.maximum(d, 0.0))


@dataclass
class Spec:
    cls: str
    rules: list[Rule] = field(default_factory=list)


def _wquantile(v: np.ndarray, w: np.ndarray, qs) -> np.ndarray:
    keep = ~np.isnan(v)
    v, w = v[keep], w[keep]
    if not len(v):
        return np.full(len(qs), np.nan)
    o = np.argsort(v)
    v, cw = v[o], np.cumsum(w[o])
    return np.interp(np.asarray(qs) * cw[-1], cw, v)


def _range(v: np.ndarray, who: np.ndarray, margin: float = MARGIN, floor: float = 0.0) -> tuple[float, float, float]:
    """Person-balanced range of v (every person counts the same): lo, hi, IQR.
    floor: smallest IQR used for the widening (and returned), e.g. MIN_WIDTH * the IQR over all classes."""
    w = np.zeros(len(v))
    for p in np.unique(who):
        m = (who == p) & ~np.isnan(v)
        w[m] = 1 / max(m.sum(), 1)
    lo, hi = _wquantile(v, w, QUANTILES)
    q1, q3 = _wquantile(v, w, (0.25, 0.75))
    iqr = max(q3 - q1, floor, 1e-6) if not np.isnan(q1) else 1.0
    return lo - margin * iqr, hi + margin * iqr, iqr


def _inside(v: np.ndarray, lo: float, hi: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.isnan(v) | ((v >= lo) & (v <= hi))


def fit_spec(cls: str, pos: np.ndarray, who: np.ndarray, neg_groups: list[np.ndarray], names: list[str],
             coverage_min: float = COVERAGE_MIN, retention_min: float = RETENTION_MIN, margin: float = MARGIN,
             max_rules: int = MAX_RULES, min_gain: float = MIN_GAIN,
             floor: np.ndarray | None = None, require: list[str] = (), exclude: list[str] = ()
             ) -> tuple[Spec, list[dict]]:
    """Choose the rules of one class. pos (N, F) its held frames, who (N,) their persons,
    neg_groups: list of (M_g, F) near misses / other frames, each group counts the same.
    floor: (F,) smallest IQR per feature for the widening (see _range); None = no floor.
    require: features that always become rules, first and in this order, with their range from
    the data like any other (even if not consistent or useful enough; the log says how they do).
    The other rules are then chosen as usual, with retention counted on the frames the required
    rules keep, so a required rule that costs some frames does not stop the rest.
    exclude: features never used. Returns the spec and a log of every rule (gain, retention)."""
    persons = np.unique(who)
    col = {n: j for j, n in enumerate(names)}
    unknown = [n for n in [*require, *exclude] if n not in col]
    if unknown:
        raise ValueError(f"{cls}: unknown features {unknown}")
    cand, forced = [], {}
    for j, name in enumerate(names):
        v = pos[:, j]
        if name in exclude or (name not in require and np.isnan(v).mean() > 0.5) or np.isnan(v).all():
            continue
        fl = 0.0 if floor is None or np.isnan(floor[j]) else float(floor[j])
        inner = {}
        for p in persons:
            rest = who != p
            if np.isnan(v[rest]).all():
                break
            lo, hi, _ = _range(v[rest], who[rest], margin, fl)
            inner[p] = _inside(v[who == p], lo, hi)
        lo, hi, iqr = _range(v, who, margin, fl)
        rule = Rule(name, float(lo), float(hi), float(iqr))
        if name in require:              # a person it cannot be checked on (no data in the others) keeps all frames
            forced[name] = (j, rule, {p: inner.get(p, np.ones((who == p).sum(), bool)) for p in persons})
        elif len(inner) == len(persons) and min(m.mean() for m in inner.values()) >= coverage_min:
            cand.append((j, rule, inner))

    spec, log = Spec(cls), []
    keep_pos = {p: np.ones((who == p).sum(), bool) for p in persons}
    keep_neg = [np.ones(len(g), bool) for g in neg_groups]

    def rejected(j, rule):
        rej = [(~(k & _inside(g[:, j], rule.lo, rule.hi))).mean() for k, g in zip(keep_neg, neg_groups) if len(g)]
        return float(np.mean(rej)) if rej else 0.0

    def add(j, rule, inner, score, ret, required):
        nonlocal keep_pos, keep_neg
        spec.rules.append(rule)
        keep_pos = {p: keep_pos[p] & inner[p] for p in persons}
        keep_neg = [k & _inside(g[:, j], rule.lo, rule.hi) for k, g in zip(keep_neg, neg_groups)]
        log.append({"feature": rule.feature, "lo": rule.lo, "hi": rule.hi, "rejected": score,
                    "retention_min": float(ret), "required": required,
                    "coverage_min": float(min(m.mean() for m in inner.values())),
                    "hint_high": hint(rule.feature, True), "hint_low": hint(rule.feature, False)})

    for name in require:
        if name in forced:
            j, rule, inner = forced[name]
            add(j, rule, inner, rejected(j, rule), min((keep_pos[p] & inner[p]).mean() for p in persons), True)
    base = {p: max(int(keep_pos[p].sum()), 1) for p in persons}     # frames left after the required rules
    for _ in range(max_rules - len(spec.rules)):
        best = None
        for j, rule, inner in cand:
            if any(r.feature == rule.feature for r in spec.rules):
                continue
            ret = min((keep_pos[p] & inner[p]).sum() / base[p] for p in persons)
            if ret < retention_min:
                continue
            score = rejected(j, rule)
            if best is None or score > best[0]:
                best = (score, j, rule, inner, ret)
        before = float(np.mean([(~k).mean() for k, g in zip(keep_neg, neg_groups) if len(g)]))
        if best is None or best[0] - before < min_gain:
            break
        score, j, rule, inner, ret = best
        add(j, rule, inner, score, ret, False)
    return spec, log


def check(spec: Spec, feats: np.ndarray, names: list[str]) -> tuple[np.ndarray, list[str | None]]:
    """(N, F) features -> pass (N,) bool, and per frame the hint of the rule furthest out (None = pass)."""
    if not spec.rules:
        return np.ones(len(feats), bool), [None] * len(feats)
    col = {n: i for i, n in enumerate(names)}
    out = np.stack([r.outside(feats[:, col[r.feature]]) for r in spec.rules], axis=1)   # (N, R)
    ok = (out == 0).all(1)
    worst = out.argmax(1)
    hints = []
    for i in range(len(feats)):
        if ok[i]:
            hints.append(None)
            continue
        r = spec.rules[worst[i]]
        v = feats[i, col[r.feature]]
        hints.append(hint(r.feature, bool(v > r.hi)))
    return ok, hints


RULES_PATH = ROOT / "models" / "seal_rules.yaml"


def save_specs(path: Path, specs: dict[str, Spec], meta: dict) -> None:
    """Rules as YAML, readable and editable by hand (delete a rule, widen a range...)."""
    import yaml
    doc = {"meta": meta, "rules": {c: [{"feature": r.feature, "lo": round(r.lo, 4), "hi": round(r.hi, 4),
                                        "scale": float(f"{r.scale:.4g}"), "hint_high": hint(r.feature, True),
                                        "hint_low": hint(r.feature, False)} for r in s.rules]
                                   for c, s in specs.items()}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")


def load_specs(path: Path = RULES_PATH) -> dict[str, Spec]:
    import yaml
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    known = set(feature_names())
    specs = {}
    for c, rules in doc["rules"].items():
        bad = [r["feature"] for r in rules if r["feature"] not in known]
        if bad:
            raise ValueError(f"{path}: unknown features for {c}: {bad}")
        specs[c] = Spec(c, [Rule(r["feature"], float(r["lo"]), float(r["hi"]), float(r["scale"])) for r in rules])
    return specs


class LiveVerifier:
    """Real-time use: push every frame's hands, then verify the class the model picked on the
    median features of the last `window_ms` (one odd frame does not flip the verdict)."""

    def __init__(self, specs: dict[str, Spec], window_ms: int = 400):
        self.specs, self.window_ms = specs, window_ms
        self.names = feature_names()
        self._col = {n: i for i, n in enumerate(self.names)}
        self.reset()

    def reset(self) -> None:
        self._t: list[int] = []
        self._f: list[np.ndarray] = []

    def push(self, hands_px: np.ndarray, t_ms: int) -> None:
        """hands_px (2, 21, 3) in pixels (slot 0 = Left, 1 = Right, NaN = missing)."""
        self._t.append(int(t_ms))
        self._f.append(frame_features(hands_px[None])[0][0])
        while self._t and self._t[0] < t_ms - self.window_ms:
            del self._t[0], self._f[0]

    def verify(self, cls: str) -> tuple[bool | None, list[tuple[Rule, float, bool]]]:
        """(passed, [(rule, how far out in IQRs, value above range)]); passed None = cls has no rules."""
        spec = self.specs.get(cls)
        if spec is None or not spec.rules or not self._f:
            return None, []
        f = self._median()
        out = []
        for r in spec.rules:
            v = f[self._col[r.feature]]
            out.append((r, float(r.outside(np.array([v]))[0]), bool(v > r.hi)))
        return all(d == 0 for _, d, _ in out), out


    def _median(self) -> np.ndarray:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # a feature never measured: NaN
            return np.nanmedian(np.stack(self._f), axis=0)

    def values(self, cls: str) -> list[float]:
        """The measured value behind each rule of verify(cls) (NaN = not measurable)."""
        spec = self.specs.get(cls)
        if spec is None or not self._f:
            return []
        f = self._median()
        return [float(f[self._col[r.feature]]) for r in spec.rules]


# ---------------------------------------------------------------- building the sets

class ClassData(NamedTuple):
    pos: np.ndarray                     # (N, F)
    who: np.ndarray                     # (N,) person
    near: dict[str, np.ndarray]         # mode -> (M, F)
    near_hands: dict[str, np.ndarray]   # mode -> (M, 2, 21, 3), for the classifier


def class_data(takes: list[Take], cls: str, angles: tuple[str, ...], rng: np.random.Generator) -> ClassData:
    names = feature_names()
    mine = [t for t in takes if t.item == cls and t.angle in angles]
    donors = donor_pool(takes, cls)
    pos, who = [], []
    near = {m: [] for m in NEAR_MISS_MODES}
    for t in mine:
        f, _ = frame_features(t.hands[held(t)])
        pos.append(f)
        who.append(np.full(len(f), t.person))
        for m in NEAR_MISS_MODES:
            near[m].append(near_misses(t, m, rng, donors))
    empty = np.zeros((0, len(names)))
    pos = np.concatenate(pos) if pos else empty
    who = np.concatenate(who) if who else np.zeros(0, str)
    near_hands = {m: np.concatenate(v) if v else np.zeros((0, 2, 21, 3)) for m, v in near.items()}
    near_f = {m: frame_features(h)[0] if len(h) else empty for m, h in near_hands.items()}
    return ClassData(pos, who, near_f, near_hands)


def other_frames(takes: list[Take], cls: str, angles: tuple[str, ...]) -> np.ndarray:
    """Features of held frames of the other classes and of scored transition frames."""
    chunks = []
    for t in takes:
        if t.angle not in angles:
            continue
        m = (held(t) & (t.item != cls)) | ((t.y == _TR) & ~t.ignore & ~np.isnan(t.hands[:, :, WRIST, 0]).all(1))
        if m.any():
            chunks.append(t.hands[m])
    return frame_features(np.concatenate(chunks))[0]


def fit_specs(takes: list[Take], angles: tuple[str, ...], seed: int = 0, log=print,
              modes: tuple[str, ...] = NEAR_MISS_MODES, min_width: float = MIN_WIDTH,
              per_seal: dict[str, dict] | None = None, **settings) -> tuple[dict[str, Spec], dict]:
    """Rules of every class in TARGETS from `takes` at `angles`. settings: see fit_spec().
    modes: the near misses the rules are chosen to reject (all of them are made either way,
    so the random draws do not depend on it). min_width: see MIN_WIDTH (0 = no floor).
    per_seal: each class's own settings (load_per_seal()); None = the same settings for all."""
    names = feature_names()
    rng = np.random.default_rng(seed)
    data = {cls: class_data(takes, cls, angles, rng) for cls in TARGETS}
    every = np.concatenate([d.pos for d in data.values() if len(d.pos)])
    with np.errstate(all="ignore"):
        floor = min_width * (np.nanpercentile(every, 75, axis=0) - np.nanpercentile(every, 25, axis=0))
    specs, info = {}, {}
    for cls, d in data.items():
        if not len(d.pos):
            continue
        groups = [d.near[m] for m in modes] + [other_frames(takes, cls, angles)]
        own = seal_settings(cls, settings, per_seal)
        spec, steps = fit_spec(cls, d.pos, d.who, groups, names, floor=floor, **own)
        specs[cls], info[cls] = spec, steps
        log(f"  {cls:<7} {len(spec.rules)} rules: " + ", ".join(
            r.feature + ("*" if st["required"] else "") for r, st in zip(spec.rules, steps)))
        for st in steps:
            if st["required"] and st["coverage_min"] < own.get("coverage_min", COVERAGE_MIN):
                log(f"    warning: required {st['feature']} keeps only {st['coverage_min']:.0%} of some "
                    f"person's {cls} frames (others' range); real seals may fail it")
    return specs, info


# ---------------------------------------------------------------- evaluation

def _svm(takes: list[Take]):
    """Frame SVM on the 125 normalize features (like the frame models of the team)."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    X, y = [], []
    for t in takes:
        keep = (t.y >= 0) & ~t.ignore & ~np.isnan(t.hands[:, :, WRIST, 0]).all(1)
        X.append(_norm(t.hands[keep], t.size))
        y.append(t.y[keep])
    X, y = np.concatenate(X), np.concatenate(y)
    scaler = StandardScaler().fit(X)
    model = SVC(C=10, gamma="scale", class_weight="balanced").fit(scaler.transform(X), y)
    return lambda h, size: model.predict(scaler.transform(_norm(h, size)))


def _norm(h: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    import features as ft
    unit = np.array([size[0], size[1], size[0]])
    return ft.normalize_batch(h[:, 0] / unit, h[:, 1] / unit, size)


def lopo(angles: tuple[str, ...], persons: list[str], seed: int = 0, log=print,
         landmarks_dir: Path = LANDMARKS_DIR, **settings) -> dict:
    """Leave-one-person-out: rules from 3 persons, scored on the 4th (front and side frames),
    alone and on top of an SVM trained on the same 3 persons (all angles)."""
    names = feature_names()
    takes = load_takes(persons, landmarks_dir)
    seal_like = [CLASSES.index(c) for c in TARGETS]
    folds = []
    for test in persons:
        train = [t for t in takes if t.person != test]
        tst = [t for t in takes if t.person == test]
        log(f"test {test}: fitting rules")
        specs, _ = fit_specs(train, angles, seed, log=lambda *_: None, **settings)
        predict = _svm(train)
        rng = np.random.default_rng(seed + 100)
        res = {"test": test, "classes": {}}
        for cls, spec in specs.items():
            r = {}
            for tag, angs in (("front", ("front",)), ("side", ("left", "right"))):
                d = class_data(tst, cls, angs, rng)
                if not len(d.pos):
                    continue
                ok, _ = check(spec, d.pos, names)
                ts = [t for t in tst if t.item == cls and t.angle in angs]
                h = np.concatenate([t.hands[held(t)] for t in ts])
                pred = predict(h, ts[0].size)
                c = CLASSES.index(cls)
                r[f"{tag}_keep_verifier"] = float(ok.mean())
                r[f"{tag}_keep_svm"] = float((pred == c).mean())
                r[f"{tag}_keep_both"] = float(((pred == c) & ok).mean())
                if tag != "front":
                    continue
                for m in NEAR_MISS_MODES:
                    if not len(d.near[m]):
                        continue
                    okm, _ = check(spec, d.near[m], names)
                    pm = predict(d.near_hands[m], ts[0].size)
                    # accepted by the system: the SVM names a seal / gesture and that one's rules pass
                    acc = np.zeros(len(pm), bool)
                    for k in np.unique(pm):
                        if k in seal_like:
                            sel = pm == k
                            acc[sel] = check(specs[CLASSES[k]], d.near[m][sel], names)[0] if CLASSES[k] in specs else True
                    r[f"near_{m}_pass_verifier"] = float(okm.mean())
                    r[f"near_{m}_svm_seal"] = float(np.isin(pm, seal_like).mean())
                    r[f"near_{m}_accepted_both"] = float(acc.mean())
                    r[f"near_{m}_n"] = int(len(pm))
            res["classes"][cls] = r
        # transition frames (front): false seals of the SVM alone vs SVM + rules
        trs = [t for t in tst if t.angle == "front"]
        h = np.concatenate([t.hands[(t.y == _TR) & ~t.ignore & ~np.isnan(t.hands[:, :, WRIST, 0]).all(1)] for t in trs])
        pm = predict(h, trs[0].size)
        f, _ = frame_features(h)
        acc = np.zeros(len(pm), bool)
        for k in np.unique(pm):
            if k in seal_like:
                sel = pm == k
                acc[sel] = check(specs[CLASSES[k]], f[sel], names)[0] if CLASSES[k] in specs else True
        res["transition_front_svm_seal"] = float(np.isin(pm, seal_like).mean())
        res["transition_front_accepted_both"] = float(acc.mean())
        log(f"test {test}: transition FP svm {res['transition_front_svm_seal']:.2f} -> with rules "
            f"{res['transition_front_accepted_both']:.2f}")
        folds.append(res)
    return {"angles": list(angles), "persons": persons, "seed": seed, "folds": folds,
            "settings": {"coverage_min": COVERAGE_MIN, "retention_min": RETENTION_MIN, "margin": MARGIN,
                         "quantiles": QUANTILES, "min_gain": MIN_GAIN, "max_rules": MAX_RULES,
                         "min_width": MIN_WIDTH, "modes": list(NEAR_MISS_MODES), **settings}}


def main():
    ap = argparse.ArgumentParser(description="Choose per-seal rules and evaluate them leave-one-person-out.")
    ap.add_argument("--angles", default="front", help="takes the rules are chosen from (comma-separated)")
    ap.add_argument("--persons", default="p01,p02,p03,p04")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--margin", type=float, default=MARGIN)
    ap.add_argument("--coverage-min", type=float, default=COVERAGE_MIN)
    ap.add_argument("--retention-min", type=float, default=RETENTION_MIN)
    ap.add_argument("--max-rules", type=int, default=MAX_RULES)
    ap.add_argument("--min-gain", type=float, default=MIN_GAIN)
    ap.add_argument("--min-width", type=float, default=MIN_WIDTH,
                    help="smallest widening, as a share of the feature's IQR over all classes (0 = off)")
    ap.add_argument("--landmarks-dir", type=Path, default=LANDMARKS_DIR,
                    help="landmark files (default data/landmarks = MediaPipe; data/landmarks_wilor for WiLoR)")
    ap.add_argument("--per-seal", default=str(PER_SEAL_PATH),
                    help="per-seal settings (default config/verify_rules.yaml; '' = the same settings for every seal)")
    ap.add_argument("--list-features", action="store_true", help="print every feature name and its hints, then exit")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--save", type=Path, default=None,
                    help="only choose the rules from every person and write them here (e.g. models/seal_rules.yaml)")
    args = ap.parse_args()
    if args.list_features:
        for name in feature_names():
            print(f"{name:26s} too high: {hint(name, True):45s} too low: {hint(name, False)}")
        return
    angles, persons = tuple(args.angles.split(",")), args.persons.split(",")
    per_seal = load_per_seal(args.per_seal) if args.per_seal else {}
    settings = dict(margin=args.margin, coverage_min=args.coverage_min, retention_min=args.retention_min,
                    max_rules=args.max_rules, min_gain=args.min_gain, min_width=args.min_width, per_seal=per_seal)
    source = landmark_source(args.landmarks_dir)
    takes = load_takes(persons, args.landmarks_dir)
    if args.save:
        specs, _ = fit_specs(takes, angles, args.seed, **settings)
        save_specs(args.save, specs, {"persons": persons, "angles": list(angles), "seed": args.seed,
                                      "created": time.strftime("%Y-%m-%d %H:%M"),
                                      "landmarks_dir": Path(args.landmarks_dir).name, "landmarks": source,
                                      "near_misses": list(NEAR_MISS_MODES), **settings})
        print(f"saved {args.save}")
        return
    t0 = time.time()
    result = lopo(angles, persons, args.seed, landmarks_dir=args.landmarks_dir, **settings)
    specs, info = fit_specs(takes, angles, args.seed, **settings)       # rules from everyone
    result["rules_all_persons"] = info
    result["landmarks"] = source
    result["seconds"] = round(time.time() - t0, 1)
    out = args.out or RESULTS_DIR / (f"verify_{'-'.join(angles)}_m{args.margin:g}_c{args.coverage_min:g}"
                                     f"_r{args.retention_min:g}_k{args.max_rules}_s{args.seed}"
                                     f"{'' if source == 'mediapipe' else '_' + str(source)}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out} ({result['seconds']} s)")


if __name__ == "__main__":
    main()
