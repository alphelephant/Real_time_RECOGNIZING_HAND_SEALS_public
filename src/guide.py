# The correct hand shape of a seal, drawn on the user's hands so they can move onto it.
"""
models/seal_reference.npz holds, per seal and camera angle, one real held frame from the
training takes: the most typical one (medoid) with both hands, from data/landmarks_wilor
(WiLoR sees both hands where MediaPipe often sees one; the two label left / right the same
way, so the shapes work with either tracker). Each point has x, y and WiLoR's depth z (in x
units), so the hands can be drawn and moved in 3D. To remake it after new recordings:

    python src/guide.py --build

At run time the shape is scaled to the user's palm size and pinned to one of their wrists:
whichever wrist and camera angle leaves the least to move. The other hand then shows where
it should go. With no hands in view it is drawn in the middle, as a preview.

GuideMotion plays it as a short loop, so it is clear that these are hands and how they get
there: two open hands apart, palms to the camera; they come together, turn and close into the
seal; the seal is held; fade; again. It repeats as long as the guide is shown (app.py hides it
once the seal scores well enough).

draw_guide draws it like a spatial sketch: see-through, so the user's own hands show, with
volume from a light coming from the upper left (a lit and a shaded, hatched side on each
finger, a soft shadow under the hands), cross-section ellipses at the finger joints (the near
half drawn, the far half dotted), outlines that are thicker for the nearer parts, and the parts
drawn far to near, so a finger in front covers the one behind a little.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import verify
from config import ROOT, SEALS
from schema import HandPose

REFERENCE_PATH = ROOT / "models" / "seal_reference.npz"
ANGLES = ("front", "left", "right")
WRIST, MIDDLE_BASE = 0, 9
FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))   # thumb .. little
PALM = (0, 1, 5, 9, 13, 17)
SWITCH = 0.85                # change wrist / angle only when clearly better (no flicker)
# Fingers that are straight in the seal but hidden inside the other hand, where WiLoR guesses them
# curled (in every recording): (seal, slot (0 = left), finger). Rat: the left index and middle
# finger point up, and the right hand closes round them.
STRAIGHT = (("rat", 0, "index"), ("rat", 0, "middle"))
FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")
DASH = 0.85                  # those hidden fingers: a dashed outline drawn over the hand that hides them


def hidden(seal: str) -> list[tuple[int, int]]:
    """(slot, finger index) of the fingers that are inside the other hand in this seal (STRAIGHT):
    draw_guide's `through`, so they show through the hand round them."""
    return [(slot, FINGER_NAMES.index(f)) for s, slot, f in STRAIGHT if s == seal]

# ---------------------------------------------------------------- look (draw_guide)
COLORS = ((255, 224, 186), (186, 220, 255))   # BGR ink: left a pale blue, right a pale amber
DARK = (40, 34, 30)          # BGR of shadows, hatching and the line under each outline
# half widths of each finger's segments (from its base), in palm lengths (wrist to middle finger base)
RADII = ((0.135, 0.12, 0.105), (0.115, 0.10, 0.09), (0.12, 0.105, 0.095), (0.11, 0.095, 0.085), (0.10, 0.085, 0.075))
PALM_EDGE = 0.12             # room round the palm (palm lengths)
WRIST_STUB = 0.35            # the palm goes on past the wrist this far (palm lengths), fading out
TO_LIGHT = np.array([-0.45, -0.75, -0.5]) / np.linalg.norm([-0.45, -0.75, -0.5])   # x right, y down, z away
FILL = 0.22                  # the hand's paper-white over the picture (the rest is the user's hands)
SHADE = 0.30                 # the shaded side: up to this much dark ...
HATCH = 0.25                 # ... plus this much in hatching lines
HIGHLIGHT = 0.35             # the lit stripe along each finger
LINE = (1.2, 2.8)            # outline width in pixels, farthest .. nearest part
ELLIPSE = (0.55, 0.22)       # cross-section ellipses: near half, far half (dotted)
SHADOW = 0.22                # the soft shadow under the hands
SS = 2                       # drawn at this many times the size, then shrunk: smooth edges
BACK_MIN = 0.15              # |cross product of palm edges| / size^2 below this: hand edge-on, no nails

# ---------------------------------------------------------------- motion (GuideMotion), milliseconds
FADE_IN, OPEN_HOLD, MOVE, SEAL_HOLD, FADE_OUT = 300, 700, 1900, 1300, 300
CYCLE = FADE_IN + OPEN_HOLD + MOVE + SEAL_HOLD + FADE_OUT
RESTART_GAP = 600            # hidden longer than this: the loop starts again from the open hands
SPREAD = (11, 1, -9, -19)    # open hand: degrees each finger (index .. little) leans to the thumb side
CURL = (5, 10, 8)            # ... and each bone bends towards the palm, more each joint (relaxed, not stiff)
OPEN_YAW, OPEN_ROLL = 25, 10   # ... the palms turn this much towards each other; fingers lean outwards
OPEN_APART = 1.4             # ... wrists this many palm lengths from the middle between the hands
OPEN_LOWER = 0.35            # ... and this much lower


def _palms(hands: np.ndarray) -> np.ndarray:
    """Palm length in the picture (x, y only): the scale used to place the shapes."""
    return np.linalg.norm(hands[..., MIDDLE_BASE, :2] - hands[..., WRIST, :2], axis=-1)


def _medoid(shapes: np.ndarray) -> np.ndarray:
    """The member of (n, 2, 21, d) closest to all others in the picture (x, y)."""
    if len(shapes) > 200:                                 # enough to find the typical one
        shapes = shapes[np.linspace(0, len(shapes) - 1, 200).astype(int)]
    flat = shapes[..., :2].reshape(len(shapes), -1)
    return shapes[np.argmin(np.linalg.norm(flat[:, None] - flat[None], axis=2).sum(1))]


def build(takes: list) -> dict[str, np.ndarray]:
    """{"seal/angle": (2, 21, 3) in palm lengths, centred between the wrists} from
    verify.load_takes(); every person counts once (medoid of their medoids)."""
    out = {}
    for seal in SEALS:
        for angle in ANGLES:
            per_person: dict[str, list] = {}
            for t in takes:
                if t.item != seal or t.angle != angle:
                    continue
                h = t.hands[verify.held(t)]
                h = h[~np.isnan(h[:, :, WRIST, 0]).any(1)]
                if len(h):
                    centre = h[:, :, WRIST].mean(1)[:, None, None]
                    scale = _palms(h).mean(1)[:, None, None, None]
                    per_person.setdefault(t.person, []).extend((h - centre) / scale)
            if per_person:
                out[f"{seal}/{angle}"] = _straighten(seal, _medoid(np.stack([_medoid(np.stack(v)) for v in per_person.values()])))
    return out


def _straighten(seal: str, shape: np.ndarray) -> np.ndarray:
    """The shape with STRAIGHT's fingers of this seal put straight (each bone keeps its length)."""
    shape = shape.copy()
    for s, slot, finger in STRAIGHT:
        if s == seal:
            shape[slot] = verify._set_finger(shape[slot][None], finger, straight=True)[0]
    return shape


class Guide:
    """Places a seal's reference shape on the user's hands, frame by frame."""

    def __init__(self, path: Path = REFERENCE_PATH):
        with np.load(path) as z:
            self.shapes: dict[str, dict[str, np.ndarray]] = {}
            for key in z.files:
                seal, angle = key.split("/")
                shape = z[key].astype(np.float64)
                if shape.shape[-1] == 2:                      # an older file without depth
                    shape = np.concatenate([shape, np.zeros(shape.shape[:-1] + (1,))], axis=-1)
                self.shapes.setdefault(seal, {})[angle] = shape
        self.reset()

    def reset(self) -> None:
        self._seal, self._choice, self._scale = None, None, None

    def place(self, seal: str, pose: HandPose, size: tuple[int, int]) -> np.ndarray | None:
        """(2, 21, 3) reference hands in camera pixels (slot 0 = left; z = depth, smaller = nearer,
        relative); None = no shape."""
        shapes = self.shapes.get(seal)
        if not shapes:
            return None
        if seal != self._seal:
            self._seal, self._choice = seal, None
        wh = np.array(size, dtype=np.float64)
        user = [None if lm is None else lm[:, :2] * wh for lm in (pose.left, pose.right)]
        seen = [s for s in (0, 1) if user[s] is not None]
        if not seen:
            angle = "front" if "front" in shapes else next(iter(shapes))
            return shapes[angle] * (0.14 * size[1]) + (wh[0] * 0.5, wh[1] * 0.65, 0.0)
        # the larger palm: a hand turned away from the camera looks shorter than it is
        scale = max(float(_palms(user[s])) for s in seen)
        self._scale = scale if self._scale is None else 0.8 * self._scale + 0.2 * scale
        options = {}
        for angle, shape in shapes.items():
            for s in seen:
                shift = np.append(user[s][WRIST] - shape[s, WRIST, :2] * self._scale, 0.0)
                placed = shape * self._scale + shift
                error = np.mean([np.linalg.norm(placed[k, :, :2] - user[k], axis=1).mean() for k in seen])
                options[angle, s] = (error, placed)
        best = min(options, key=lambda k: options[k][0])
        kept = self._choice if self._choice in options else None
        if kept is None or options[best][0] < SWITCH * options[kept][0]:
            self._choice = best
        return options[self._choice][1]


# ---------------------------------------------------------------- motion

def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _axes(hand: np.ndarray) -> np.ndarray:
    """The palm's axes as rows: up (wrist to middle finger base), across, normal (index x little)."""
    u = _unit(hand[MIDDLE_BASE] - hand[WRIST])
    n = np.cross(hand[5] - hand[WRIST], hand[17] - hand[WRIST])
    n = _unit(n - u * (n @ u))
    return np.stack([u, np.cross(n, u), n])


def _slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Unit vector t of the way from a to b along the great circle."""
    w = float(np.arccos(np.clip(a @ b, -1.0, 1.0)))
    if w < 1e-4 or w > np.pi - 1e-3:                      # same, or opposite (any way round will do)
        return _unit((1 - t) * a + t * b + (1e-3 * np.array([0.0, 0.0, 1.0]) if w > 1 else 0))
    return (np.sin((1 - t) * w) * a + np.sin(t * w) * b) / np.sin(w)


def _ease(k: float) -> float:
    """0..1 -> 0..1, starting and stopping gently (smootherstep)."""
    k = min(max(k, 0.0), 1.0)
    return k * k * k * (k * (6 * k - 15) + 10)


def _open_start(final: np.ndarray) -> list[dict]:
    """Per hand, where the loop starts: the wrist, the turn from the seal's palm to the open palm,
    and each bone's direction in the seal hand's own frame. Open: palm to the camera, fingers up and
    a little apart, the hands side by side (the left one on the camera's right, as in the picture)."""
    middle = final[:, WRIST].mean(0)
    out = []
    for slot, hand in enumerate(final):
        side = 1.0 if slot == 0 else -1.0
        palm = float(np.linalg.norm(hand[MIDDLE_BASE] - hand[WRIST]))
        axes = _axes(hand)
        yaw, roll = np.radians(OPEN_YAW), np.radians(OPEN_ROLL)
        up = np.array([side * np.sin(roll), -np.cos(roll), 0.0])
        palm_side = np.array([-side * np.sin(yaw), 0.0, -np.cos(yaw)])       # towards the camera, a little inwards
        normal = -palm_side if slot == 0 else palm_side    # _axes' normal is the back of a left hand, the palm of a right one
        normal = _unit(normal - up * (normal @ up))
        across = np.cross(normal, up)
        turn = np.stack([up, across, normal]).T @ axes     # seal frame -> open frame
        thumb = 1.0 if (hand[2] - hand[MIDDLE_BASE]) @ axes[1] > 0 else -1.0
        thumb_dir = thumb * across
        dirs = []
        for f, chain in enumerate(FINGERS):
            bones = []
            for j in range(3):
                if f == 0:                                 # thumb: out to the side, then up
                    w = ((0.45, 0.85, 0.25), (0.6, 0.75, 0.15), (0.75, 0.6, 0.1))[j]
                    d = _unit(w[0] * up + w[1] * thumb_dir + w[2] * palm_side)
                else:
                    a = np.radians(SPREAD[f - 1])
                    base = np.cos(a) * up + np.sin(a) * thumb_dir
                    c = np.radians(sum(CURL[:j + 1]))
                    d = _unit(np.cos(c) * base + np.sin(c) * palm_side)
                bones.append(turn.T @ d)                   # in the seal hand's frame
            dirs.append(bones)
        wrist = np.array([middle[0] + side * OPEN_APART * palm, middle[1] + OPEN_LOWER * palm, middle[2]])
        out.append({"wrist": wrist, "rvec": cv2.Rodrigues(turn)[0].ravel(), "dirs": dirs})
    return out


def pose_at(final: np.ndarray, k: float) -> np.ndarray:
    """(2, 21, 3): the hands k of the way (0..1) from the open start to the seal `final`. The palm
    moves and turns first, the fingers close a little later (index first, thumb last); every bone
    keeps its length, so the hands do not shrink or stretch on the way."""
    start = _open_start(final)
    out = np.empty_like(final)
    for slot, (hand, s) in enumerate(zip(final, start)):
        tr = _ease(k / 0.75)
        rot = cv2.Rodrigues(s["rvec"] * (1 - tr))[0]
        wrist = (1 - tr) * s["wrist"] + tr * hand[WRIST]
        out[slot, WRIST] = wrist
        for p in PALM[1:]:
            out[slot, p] = wrist + rot @ (hand[p] - hand[WRIST])
        for f, chain in enumerate(FINGERS):
            order = 4 if f == 0 else f - 1
            delay = 0.22 + 0.05 * order
            tf = _ease((k - delay) / (1 - delay))
            for j, (a, b) in enumerate(zip(chain, chain[1:])):
                bone = hand[b] - hand[a]
                length = float(np.linalg.norm(bone))
                d = _slerp(s["dirs"][f][j], bone / max(length, 1e-9), tf)
                out[slot, b] = out[slot, a] + rot @ (d * length)
    return out


class GuideMotion:
    """The guide as a loop: open hands, closing into the seal, held, fade, again.

        motion = GuideMotion()
        hands, alpha = motion.frame(shape, t_ms, seal)   # every frame the guide is shown
        draw_guide(view, hands, alpha=alpha)

    It starts again from the open hands when the seal changes or the guide was hidden for more
    than RESTART_GAP ms (not when it only flickers off for a moment)."""

    def __init__(self):
        self.start, self.last, self.key = None, None, None
        self.k = 0.0                       # where the last frame() was: 0 open .. 1 seal

    def phase(self, t_ms: int) -> tuple[float, float]:
        """(k, alpha) at t_ms: k = 0 open .. 1 seal (pose_at), alpha = 0..1 for the fades."""
        p = (t_ms - self.start) % CYCLE
        if p < FADE_IN:
            return 0.0, p / FADE_IN
        p -= FADE_IN
        if p < OPEN_HOLD:
            return 0.0, 1.0
        p -= OPEN_HOLD
        if p < MOVE:
            return p / MOVE, 1.0
        p -= MOVE
        if p < SEAL_HOLD:
            return 1.0, 1.0
        return 1.0, max(0.0, 1 - (p - SEAL_HOLD) / FADE_OUT)

    def frame(self, final: np.ndarray, t_ms: int, key=None) -> tuple[np.ndarray, float]:
        if self.start is None or key != self.key or t_ms - self.last > RESTART_GAP:
            self.start, self.key = t_ms, key
        self.last = t_ms
        k, alpha = self.phase(t_ms)
        self.k = k
        return (final.copy() if k >= 1 else pose_at(final, k)), alpha


# ---------------------------------------------------------------- drawing

def _hand_size(pts: np.ndarray) -> float:
    """The palm length in pixels, which turning the hand does not shrink: the 3D one, or, without
    depth, the largest of several 2D lengths (each scaled to a palm length)."""
    d = lambda a, b, n=3: float(np.linalg.norm(pts[a, :n] - pts[b, :n]))
    return max(d(WRIST, MIDDLE_BASE), d(5, 17, 2) / 0.8, d(WRIST, 12, 2) / 1.85, 12.0)


def _back_to_camera(hand: np.ndarray, slot: int, size: float) -> bool:
    """True when the back of this hand (slot 0 = left, 1 = right; unmirrored camera pixels) faces the
    camera, so its nails show. Checked on recordings: the left hand's palm edges (wrist to index base,
    wrist to little finger base) turn one way for the back and the right hand's the other way."""
    a, b = hand[5, :2] - hand[WRIST, :2], hand[17, :2] - hand[WRIST, :2]
    cross = float(a[0] * b[1] - a[1] * b[0])
    return abs(cross) > BACK_MIN * size * size and (cross < 0) == (slot == 0)


_LIGHT_2D = _unit(TO_LIGHT[:2])


def _ellipse(centre: np.ndarray, axis: np.ndarray, r: float, n: int = 28) -> tuple[np.ndarray, np.ndarray]:
    """A finger's cross-section (a circle of radius r round `axis` at `centre`, both 3D) as seen by the
    camera: (points (n, 2), near (n,) bool = on the camera's side)."""
    d = _unit(axis)
    e1 = np.array([-d[1], d[0], 0.0])
    e1 = _unit(e1) if np.linalg.norm(e1) > 1e-6 else np.array([1.0, 0.0, 0.0])
    e2 = np.cross(d, e1)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p = centre + r * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
    return p[:, :2], p[:, 2] <= centre[2]


class _Canvas:
    """A float picture of a region of the view that parts are painted onto, then written back."""

    def __init__(self, view: np.ndarray, box: tuple[int, int, int, int], alpha: float):
        self.view, self.box, self.alpha = view, box, alpha
        x0, y0, x1, y1 = box
        self.img = view[y0:y1, x0:x1].astype(np.float32)
        gy, gx = np.ogrid[0:y1 - y0, 0:x1 - x0]
        self.hatch = (((gx + gy + x0 + y0) % 5) < 1).astype(np.float32)   # 45 degree lines, fixed to the view

    def paint(self, layer: np.ndarray, color, strength: float, at: tuple[int, int]) -> None:
        """Blend `color` in where `layer` (0..1, in this region's pixels, top left at `at`) is."""
        x, y = at
        h, w = layer.shape
        a = layer * (strength * self.alpha)
        np.clip(a, 0, 1, out=a)
        a = a[..., None]
        sub = self.img[y:y + h, x:x + w]
        sub -= a * (sub - np.asarray(color, np.float32))

    def done(self) -> None:
        x0, y0, x1, y1 = self.box
        self.view[y0:y1, x0:x1] = np.clip(self.img, 0, 255).astype(np.uint8)


def _chaikin(poly: np.ndarray, rounds: int = 3) -> np.ndarray:
    """A closed polygon (n, 2) with its corners rounded off (Chaikin's corner cutting)."""
    for _ in range(rounds):
        q = np.roll(poly, -1, axis=0)
        poly = np.stack([0.75 * poly + 0.25 * q, 0.25 * poly + 0.75 * q], axis=1).reshape(-1, 2)
    return poly


def _palm_outline(pts: np.ndarray, size: float) -> np.ndarray:
    """The palm as a soft closed outline (n, 2): round the knuckles and the thumb's base, narrowing
    into the wrist and a short stub of arm (which draw_guide fades out)."""
    u, v = _axes(pts)[:2]
    w = pts[WRIST]
    arm = w - u * WRIST_STUB * size
    extra = np.array([w + v * 0.30 * size, w - v * 0.30 * size, arm + v * 0.33 * size, arm - v * 0.33 * size])
    flat = np.vstack([pts[list(PALM), :2], extra[:, :2]])
    hull = cv2.convexHull(flat.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    return _chaikin(hull)


def _parts(pts: np.ndarray, size: float, back: bool, slot: int = 0) -> list[dict]:
    """One hand as parts to draw: the palm and the five fingers, each with its depth (mean z)."""
    parts = [{"kind": "palm", "pts": pts, "depth": float(pts[list(PALM), 2].mean()), "size": size, "slot": slot}]
    for f, (chain, radii) in enumerate(zip(FINGERS, RADII)):
        parts.append({"kind": "finger", "pts": pts, "chain": chain, "radii": [r * size for r in radii],
                      "depth": float(pts[list(chain), 2].mean()), "size": size, "nail": back,
                      "slot": slot, "finger": f})
    return parts


def _draw_part(canvas: _Canvas, part: dict, color, near: float) -> None:
    """Paint one part (see draw_guide) onto the canvas; `near` = 0 farthest .. 1 nearest part."""
    pts, size = part["pts"], part["size"]
    x0, y0, x1, y1 = canvas.box
    if part["kind"] == "palm":
        outline = _palm_outline(pts, size)
        idx = list(PALM)
        pad = PALM_EDGE * size + 8
        lo, hi = np.minimum(pts[idx, :2].min(0), outline.min(0)), np.maximum(pts[idx, :2].max(0), outline.max(0))
    else:
        idx = list(part["chain"])
        pad = max(part["radii"]) + 8

        lo, hi = pts[idx, :2].min(0), pts[idx, :2].max(0)
    bx0, by0 = int(max(lo[0] - pad, x0)), int(max(lo[1] - pad, y0))
    bx1, by1 = int(min(hi[0] + pad, x1)), int(min(hi[1] + pad, y1))
    if bx1 - bx0 < 2 or by1 - by0 < 2:
        return
    shape = ((by1 - by0) * SS, (bx1 - bx0) * SS)
    p = (pts[:, :2] - (bx0, by0)) * SS                       # this part's region, SS times larger
    ipt = lambda q: tuple(int(v) for v in np.round(q))
    mask = np.zeros(shape, np.uint8)
    dark = np.zeros(shape, np.uint8)
    lit = np.zeros(shape, np.uint8)
    lines = []                                               # (points, closed, dotted) of the cross-sections
    if part["kind"] == "palm":
        poly = np.round((outline - (bx0, by0)) * SS).astype(np.int32)
        cv2.fillPoly(mask, [poly], 255, cv2.LINE_AA)
        axes = _axes(pts)
        normal = axes[2] if axes[2][2] < 0 else -axes[2]     # the face the camera sees
        shade = 1 - max(0.0, float(normal @ TO_LIGHT))
        dark[:] = int(255 * (0.1 + 0.55 * shade))
    else:
        chain, radii = part["chain"], part["radii"]
        for (a, b), r in zip(zip(chain, chain[1:]), radii):
            rs = max(1, int(r * SS))
            cv2.line(mask, ipt(p[a]), ipt(p[b]), 255, 2 * rs, cv2.LINE_AA)
            cv2.circle(mask, ipt(p[a]), rs, 255, -1, cv2.LINE_AA)
            cv2.circle(mask, ipt(p[b]), rs, 255, -1, cv2.LINE_AA)
            d2 = p[b] - p[a]
            if np.linalg.norm(d2) > 1e-6:
                side = _unit(np.array([-d2[1], d2[0]]))
                away = side if side @ _LIGHT_2D < 0 else -side   # the side away from the light
                o = away * 0.55 * r * SS
                cv2.line(dark, ipt(p[a] + o), ipt(p[b] + o), 255, max(1, int(1.6 * r * SS)), cv2.LINE_AA)
                h = -away * 0.45 * r * SS
                cv2.line(lit, ipt(p[a] + h), ipt(p[b] + h), 255, max(1, int(0.25 * r * SS)), cv2.LINE_AA)
            # the cross-section where this bone starts (the joint), and at the tip of the last one
            ring, front = _ellipse(pts[a], pts[b] - pts[a], 0.92 * r)
            lines.append(((ring - (bx0, by0)) * SS, front))
        if part.get("nail"):
            a, b = chain[-2], chain[-1]
            seg = p[b] - p[a]
            length = float(np.linalg.norm(seg))
            if length > 1e-6:
                c = p[b] - seg / length * min(0.13 * size * SS, 0.4 * length)
                ax = (int(max(2, min(0.12 * size * SS, 0.3 * length))), int(max(2, radii[-1] * SS * 0.6)))
                cv2.ellipse(lit, ipt(c), ax, float(np.degrees(np.arctan2(seg[1], seg[0]))), 0, 360, 255, SS, cv2.LINE_AA)
    inside = mask > 127
    solid = inside.astype(np.uint8) * 255
    contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    width = LINE[0] + (LINE[1] - LINE[0]) * near
    edge, edge2, under = (np.zeros(shape, np.uint8) for _ in range(3))
    cv2.drawContours(edge, contours, -1, 255, max(1, int(round(width * SS))), cv2.LINE_8)   # SS smooths it
    cv2.drawContours(edge2, contours, -1, 255, SS, cv2.LINE_8, offset=(-SS, SS))   # a second, looser pencil stroke
    cv2.drawContours(under, contours, -1, 255, max(1, int(round((width + 1.6) * SS))), cv2.LINE_8)
    if part["kind"] == "finger":                             # the finger's base is inside the palm: no line there
        hull = cv2.convexHull(np.round(p[list(PALM)]).astype(np.int32))
        palm = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(palm, hull, 255)
        base = np.zeros(shape, np.uint8)
        cv2.circle(base, ipt(p[part["chain"][0]]), int(1.3 * part["radii"][0] * SS), 255, -1)
        cut = (palm > 0) & (base > 0)
        edge[cut], edge2[cut], under[cut] = 0, 0, 0
    near_ring, far_ring = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    for ring, front in lines:
        seg = np.stack([ring, np.roll(ring, -1, axis=0)], axis=1).round().astype(np.int32)
        both_near = front & np.roll(front, -1)
        both_far = ~front & ~np.roll(front, -1) & (np.arange(len(ring)) % 2 == 0)   # dotted
        if both_near.any():
            cv2.polylines(near_ring, list(seg[both_near]), False, 255, SS, cv2.LINE_AA)
        if both_far.any():
            cv2.polylines(far_ring, list(seg[both_far]), False, 255, SS, cv2.LINE_AA)
    ink = np.maximum.reduce([(edge * 0.95), edge2 * 0.3, near_ring * (inside * ELLIPSE[0]),
                             far_ring * (inside * ELLIPSE[1])]).astype(np.float32) / 255

    size1 = (bx1 - bx0, by1 - by0)
    small = lambda m: cv2.resize(m.astype(np.float32) / (255.0 if m.dtype == np.uint8 else 1.0), size1,
                                 interpolation=cv2.INTER_AREA)
    solid1, under1, lit1, ink1 = small(solid), small(under), small(lit), small(ink)
    dark1 = cv2.GaussianBlur(small(dark), (0, 0), max(0.5, 0.08 * size)) * solid1
    if part["kind"] == "palm":                               # open towards the arm: fade out past the wrist
        arm = pts[WRIST, :2] - (bx0, by0)
        d = -_axes(pts)[0][:2] * WRIST_STUB * size
        if float(d @ d) > 1:
            gy, gx = np.ogrid[0:size1[1], 0:size1[0]]
            fade = np.clip(1 - ((gx - arm[0]) * d[0] + (gy - arm[1]) * d[1]) / float(d @ d), 0, 1).astype(np.float32)
            solid1, under1, dark1, ink1 = solid1 * fade, under1 * fade, dark1 * fade, ink1 * fade
    at = (bx0 - x0, by0 - y0)
    hatch = canvas.hatch[at[1]:at[1] + size1[1], at[0]:at[0] + size1[0]]
    light = tuple(0.35 * c + 0.65 * 255 for c in color)
    strength = 0.7 + 0.3 * near                              # farther parts a little fainter
    # three coats, each one colour: the dark (line under the outline, shaded side, hatching), the
    # paper-white (fill, lit stripe, nails), the ink (outline, cross-sections)
    canvas.paint(1 - (1 - under1 * 0.35 * strength) * (1 - dark1 * (SHADE + HATCH * hatch)), DARK, 1.0, at)
    canvas.paint(1 - (1 - solid1 * FILL) * (1 - lit1 * HIGHLIGHT), light, 1.0, at)
    canvas.paint(ink1, color, strength, at)


def draw_guide(view: np.ndarray, hands: np.ndarray, mirrored: bool = True, alpha: float = 1.0,
               through: list[tuple[int, int]] = (), through_alpha: float = 1.0) -> None:
    """Draw Guide.place() / GuideMotion output ((2, 21, 3); (2, 21, 2) = flat) on the (mirrored)
    camera view as a see-through spatial sketch (see the module's doc). alpha 0..1 fades it.
    through: (slot, finger) of fingers inside the other hand (hidden()), drawn again on top as a
    dashed outline (through_alpha 0..1), the way a drawing shows a hidden edge."""
    if alpha <= 0:
        return
    h, w = view.shape[:2]
    hands = np.asarray(hands, np.float64)
    if hands.shape[-1] == 2:
        hands = np.concatenate([hands, np.zeros(hands.shape[:-1] + (1,))], axis=-1)
    parts, colors = [], []
    for slot, (hand, color) in enumerate(zip(hands, COLORS)):
        size = _hand_size(hand)
        back = _back_to_camera(hand, slot, size)
        pts = hand.copy()
        if mirrored:
            pts[:, 0] = w - pts[:, 0]
        for part in _parts(pts, size, back, slot):
            parts.append(part)
            colors.append(color)
    allpts = np.concatenate([p["pts"] for p in parts[::6]])
    size = max(p["size"] for p in parts)
    pad = int(0.5 * size) + 10
    box = (max(int(allpts[:, 0].min()) - pad, 0), max(int(allpts[:, 1].min()) - pad, 0),
           min(int(allpts[:, 0].max()) + pad, w), min(int(allpts[:, 1].max()) + pad, h))
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        return                                               # completely outside the picture
    canvas = _Canvas(view, box, alpha)

    # a soft shadow under the hands, as if they were held a little in front of the picture
    bw, bh = box[2] - box[0], box[3] - box[1]
    under = np.zeros((bh, bw), np.uint8)
    for part in parts:
        q = part["pts"][:, :2] - box[:2] + (0.10 * size, 0.16 * size)
        if part["kind"] == "palm":
            cv2.fillConvexPoly(under, cv2.convexHull(np.round(q[list(PALM)]).astype(np.int32)), 255)
        else:
            for (a, b), r in zip(zip(part["chain"], part["chain"][1:]), part["radii"]):
                cv2.line(under, tuple(np.round(q[a]).astype(int)), tuple(np.round(q[b]).astype(int)), 255,
                         max(1, int(2 * r)))
    half = cv2.resize(under, (max(1, bw // 2), max(1, bh // 2)), interpolation=cv2.INTER_AREA)
    half = cv2.GaussianBlur(half, (0, 0), max(1.0, 0.06 * size))
    under = cv2.resize(half, (bw, bh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    canvas.paint(under, DARK, SHADOW, (0, 0))

    depths = np.array([p["depth"] for p in parts])
    lo, hi = depths.min(), depths.max()
    for i in np.argsort(-depths):                            # far to near
        near = 1.0 if hi - lo < 1e-6 else float((hi - depths[i]) / (hi - lo))
        _draw_part(canvas, parts[i], colors[i], near)
    if through and through_alpha > 0:
        for part, color in zip(parts, colors):
            if part["kind"] == "finger" and (part["slot"], part["finger"]) in through:
                _draw_dashed(canvas, part, color, DASH * through_alpha)
    canvas.done()


def _draw_dashed(canvas: _Canvas, part: dict, color, strength: float) -> None:
    """A finger's outline as a dashed line (dark under, ink over), on top of everything."""
    pts, chain, radii = part["pts"], part["chain"], part["radii"]
    x0, y0, x1, y1 = canvas.box
    pad = max(radii) + 6
    lo, hi = pts[list(chain), :2].min(0), pts[list(chain), :2].max(0)
    bx0, by0 = int(max(lo[0] - pad, x0)), int(max(lo[1] - pad, y0))
    bx1, by1 = int(min(hi[0] + pad, x1)), int(min(hi[1] + pad, y1))
    if bx1 - bx0 < 2 or by1 - by0 < 2:
        return
    shape = ((by1 - by0) * SS, (bx1 - bx0) * SS)
    p = (pts[:, :2] - (bx0, by0)) * SS
    mask = np.zeros(shape, np.uint8)
    for (a, b), r in zip(zip(chain, chain[1:]), radii):
        rs = max(1, int(r * SS))
        q = [tuple(int(v) for v in np.round(p[k])) for k in (a, b)]
        cv2.line(mask, q[0], q[1], 255, 2 * rs)
        cv2.circle(mask, q[0], rs, 255, -1)
        cv2.circle(mask, q[1], rs, 255, -1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ink, under = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    dash = 5 * SS
    for c in contours:
        c = c.reshape(-1, 2)
        for i in range(0, len(c), 2 * dash):
            run = c[i:i + dash + 1].astype(np.int32)
            if len(run) > 1:
                cv2.polylines(under, [run], False, 255, 3 * SS)
                cv2.polylines(ink, [run], False, 255, int(1.5 * SS))
    size1 = (bx1 - bx0, by1 - by0)
    small = lambda m: cv2.resize(m.astype(np.float32) / 255, size1, interpolation=cv2.INTER_AREA)
    at = (bx0 - x0, by0 - y0)
    canvas.paint(small(under), DARK, 0.4 * strength, at)
    canvas.paint(small(ink), color, strength, at)


def main():
    ap = argparse.ArgumentParser(description="Make the reference hand shapes shown by the coaching guide")
    ap.add_argument("--build", action="store_true", required=True)
    ap.add_argument("--landmarks-dir", type=Path, default=ROOT / "data" / "landmarks_wilor")
    args = ap.parse_args()
    shapes = build(verify.load_takes(None, args.landmarks_dir))
    np.savez_compressed(REFERENCE_PATH, **shapes)
    missing = [s for s in SEALS if not any(k.startswith(s + "/") for k in shapes)]
    print(f"saved {REFERENCE_PATH}: {len(shapes)} shapes; no shape for: {', '.join(missing) or 'none'}")


if __name__ == "__main__":
    main()
