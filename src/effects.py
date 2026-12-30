# Jutsu effects over the camera view: one style per element, a variant per jutsu, drawn from the hands.
"""
JutsuEffect.start(name, now, anchor) picks the style from the jutsu name (style_for:
a keyword such as 豪火球 picks the variant, else the first character picks the element), and
draw(view, now, anchor, bottom) draws one frame onto the mirrored camera view, in place, until
the effect ends by itself (DURATION s). view should be the part of the camera that is shown (app.py
draws it after cropping the view to the window), so effects along the bottom stay in sight; if its
size changes while playing, the look is rebuilt at the new size (same time, origin scaled).

anchor: centre of the hands in view pixels (None when no hand is seen). The effect starts from
where the hands were at start(); 千鳥, 雷球 and 水牢 follow the hands while they play.

Each frame: darken + colour grade, the element's own drawing, a shake, the jutsu name as a
caption at the bottom (in the element's colours, its lower edge at bottom), and a flash at the start.

| element | variants (jutsu) |
|-|-|
| fire | ball 豪火球, stream 龍火 (at the camera), dragons 火龍炎彈, ash 灰積燒, spears 豪火滅矢 |
| water | wave 水亂波, prison 水牢, wall 水陣壁, fall 大瀑布 |
| wind | blades 鐮鼬, gust 突破, dust 風塵, bullet 真空波 (3-5 rings of air), bullets 真空連波 (8-10) |
| earth | fang 追牙, wall 土流壁, swamp 黃泉沼, dragon 土龍彈 (a head that fires earth bullets) |
| lightning | chidori 千鳥, orb 雷球, ground 雷葬雷之宴 |

The looks follow the descriptions in zh.wikipedia 火影忍者術列表 (fire from the hands instead
of the mouth: there is no face tracking). A jutsu with no keyword here gets its element's
default variant; a name whose first character is not an element gets fire.

Everything is numpy / OpenCV at the view's size. Particles are splatted on a grid 1/2 or 1/4
of the view and blurred (the glow is free and the cost does not depend on particle size);
distortions are an offset field at 1/4 size fed to cv2.remap. Times are wall-clock seconds, so
a slow frame rate (WiLoR ~12 FPS) skips frames instead of slowing the effect down.

Fonts and text sprites (Pillow) are here too; app.py uses them for the panel.
"""
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TAU = 2 * math.pi

# ---------------------------------------------------------------- Chinese text (Pillow)

FONT_CANDIDATES = {
    True: ["C:/Windows/Fonts/msjhbd.ttc", "C:/Windows/Fonts/msjh.ttc",
           "/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
           "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"],
    False: ["C:/Windows/Fonts/msjh.ttc", "/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"],
}
_font_override: str | None = None


def set_font(path: str | None) -> None:
    """Use this font file for all text (None: FONT_CANDIDATES)."""
    global _font_override
    _font_override = path
    load_font.cache_clear()
    text_sprite.cache_clear()


@lru_cache(maxsize=32)
def load_font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    paths = [_font_override] if _font_override else FONT_CANDIDATES[bold]
    for p in paths:
        if p and Path(p).exists():
            return ImageFont.truetype(p, size)
    raise SystemExit(f"No CJK font found (tried {paths}); pass one with --font")


@lru_cache(maxsize=256)
def text_sprite(text: str, size: int, color: tuple, bold: bool = True,
                stroke: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Text with a black outline: (h, w, 3) BGR uint8 and (h, w) alpha float32 0..1. Cached."""
    font = load_font(size, bold)
    l, t, r, b = font.getbbox(text, stroke_width=stroke)
    img = Image.new("RGBA", (max(r - l, 1), max(b - t, 1)), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((-l, -t), text, font=font, fill=(*color[::-1], 255),
                             stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
    a = np.asarray(img)
    return np.ascontiguousarray(a[:, :, 2::-1]), a[:, :, 3].astype(np.float32) / 255


def blit(dst: np.ndarray, bgr: np.ndarray, alpha: np.ndarray | None, x: int, y: int,
         opacity: float = 1.0) -> None:
    """Draw a uint8 sprite with its top-left corner at (x, y), clipped to dst.
    alpha=None: additive (bgr is premultiplied, e.g. a glow), saturating at 255."""
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    if x0 >= x1 or y0 >= y1 or opacity <= 0:
        return
    src = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
    roi = dst[y0:y1, x0:x1]
    if alpha is None:
        roi[:] = cv2.add(roi, cv2.convertScaleAbs(bgr[src], alpha=opacity))
    else:
        a = alpha[src] * np.float32(opacity)
        roi[:] = cv2.blendLinear(roi, np.ascontiguousarray(bgr[src]), 1 - a, a)


# ---------------------------------------------------------------- small helpers

def clamp01(x: float) -> float:
    return min(max(x, 0.0), 1.0)


def ease_out(x: float) -> float:
    return 1 - (1 - clamp01(x)) ** 3


def ease_in(x: float) -> float:
    return clamp01(x) ** 2


def ramp(e: float, t0: float, t1: float) -> float:
    """0 before t0, 1 after t1, linear between."""
    return clamp01((e - t0) / (t1 - t0))


def add_layer(view: np.ndarray, layer: np.ndarray, opacity: float = 1.0) -> None:
    """view += layer * opacity, saturating (layer: uint8 or float, same size)."""
    if opacity > 0:
        view[:] = cv2.add(view, cv2.convertScaleAbs(layer, alpha=opacity))


def cover(view: np.ndarray, alpha: np.ndarray, color, strength: float = 1.0) -> None:
    """view = view * (1 - a) + color * a, a = alpha (h, w) 0..1 * strength.
    color: BGR, or a uint8 image the size of view."""
    if strength <= 0:
        return
    a = np.ascontiguousarray(alpha, np.float32) * np.float32(strength)
    src = color if isinstance(color, np.ndarray) and color.ndim == 3 else np.full_like(view, color)
    view[:] = cv2.blendLinear(view, src, 1 - a, a)


def add_small(view: np.ndarray, small: np.ndarray, color, opacity: float = 1.0) -> None:
    """Add a light map given on a small grid ((gh, gw) 0..1), coloured, scaled up to the view."""
    if opacity <= 0:
        return
    layer = np.clip(small[..., None] * (np.float32(color) * opacity), 0, 255).astype(np.uint8)
    view[:] = cv2.add(view, cv2.resize(layer, (view.shape[1], view.shape[0])))


def caustics(sx: np.ndarray, sy: np.ndarray, e: float, scale: float = 1.0) -> np.ndarray:
    """A moving net of thin bright lines (light through water), 0..1 on the small grid."""
    v = (np.sin(sx * 0.045 * scale + 1.8 * np.sin(sy * 0.031 * scale + e * 1.1))
         + np.sin(sy * 0.052 * scale + 1.8 * np.sin(sx * 0.027 * scale - e * 1.4)))
    return np.clip(1 - np.abs(v) * 2.5, 0, 1) ** 2


def flash(view: np.ndarray, color, k: float) -> None:
    """Blend the whole view toward color by k (0..1)."""
    if k > 0:
        view[:] = cv2.addWeighted(view, 1 - k, np.full_like(view, color), k, 0)


def disc(rng: np.random.Generator, n: int, center, radius: float) -> np.ndarray:
    """n points uniform in a disc."""
    r = radius * np.sqrt(rng.uniform(0, 1, n))
    a = rng.uniform(0, TAU, n)
    return np.column_stack([center[0] + r * np.cos(a), center[1] + r * np.sin(a)])


def polar(angle, speed) -> np.ndarray:
    angle, speed = np.broadcast_arrays(angle, speed)
    return np.column_stack([np.cos(angle) * speed, np.sin(angle) * speed])


def upscale(small: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.resize(small.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def soft_below(top: np.ndarray, sy: np.ndarray, soft: float) -> np.ndarray:
    """Mask (small grid) of the part below the curve top (one y per small column), soft edge."""
    return np.clip((sy - top[None, :]) / soft, 0, 1).astype(np.float32)


def edge_band(m: np.ndarray) -> np.ndarray:
    """Bright band along the soft edge of a mask (peaks where m = 0.5)."""
    return np.clip(m * (1 - m) * 4, 0, 1)


def ring_offsets(sx, sy, c, radius: float, width: float, amp: float):
    """Offsets (dx, dy) of a shock-wave ring: pixels near the ring are pushed along the radius."""
    dx, dy = sx - c[0], sy - c[1]
    r = np.sqrt(dx * dx + dy * dy) + 1e-3
    d = (r - radius) / width
    k = amp * d * np.exp(-d * d)
    return dx / r * k, dy / r * k


class Warp:
    """Moves pixels by an offset field given on a grid 1/S of the view (cv2.remap)."""

    S = 4

    def __init__(self):
        self.size = None

    def grid(self, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        """(sx, sy): the small grid's positions in view pixels, shape (ceil(h/S), ceil(w/S))."""
        if self.size != (w, h):
            self.size = (w, h)
            self.gx, self.gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            s = self.S
            self.sx, self.sy = np.meshgrid(np.arange(0, w, s, dtype=np.float32),
                                           np.arange(0, h, s, dtype=np.float32))
        return self.sx, self.sy

    def apply(self, view: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> None:
        h, w = view.shape[:2]
        self.grid(w, h)
        mx = self.gx + upscale(dx, w, h)
        my = self.gy + upscale(dy, w, h)
        view[:] = cv2.remap(view, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


class Particles:
    """Point particles splatted on a grid 1/scale of the view and blurred by sigma (grid pixels).
    mode 'add': light (fire, sparks, spray) added to the view; 'alpha': matter (smoke, dust,
    mist) covering it. Colour goes from c0 to c1 and the weight fades to 0 over each life."""

    MAX = 8000
    # columns: x, y, vx, vy, age, life, weight, c0 (3), c1 (3)

    def __init__(self, rng: np.random.Generator, scale: int = 4, sigma: float = 1.5, mode: str = "add"):
        self.rng, self.scale, self.sigma, self.mode = rng, scale, sigma, mode
        self.p = np.zeros((0, 13), np.float32)

    def __len__(self) -> int:
        return len(self.p)

    def emit(self, pos, vel, life, c0, c1, w=1.0, pre: float = 0.0) -> None:
        """Add particles. vel, life, w: per particle or one value; c0, c1: BGR, one or per particle.
        pre: spread their birth over the last pre seconds (the frame's dt), so particles emitted
        in one frame do not move as one clump at a low frame rate."""
        pos = np.asarray(pos, np.float32).reshape(-1, 2)
        n = len(pos)
        if n == 0:
            return
        q = np.empty((n, 13), np.float32)
        q[:, 2:4] = np.broadcast_to(np.asarray(vel, np.float32), (n, 2))
        q[:, 5] = np.broadcast_to(np.asarray(life, np.float32), (n,))
        q[:, 6] = np.broadcast_to(np.asarray(w, np.float32), (n,))
        q[:, 7:10] = np.broadcast_to(np.asarray(c0, np.float32), (n, 3))
        q[:, 10:13] = np.broadcast_to(np.asarray(c1, np.float32), (n, 3))
        born = self.rng.uniform(0, pre, n).astype(np.float32) if pre > 0 else np.zeros(n, np.float32)
        q[:, 0:2] = pos + q[:, 2:4] * born[:, None]
        q[:, 4] = born
        self.p = np.vstack([self.p, q])[-self.MAX:]

    def step(self, dt: float, gravity: float = 0.0, drag: float = 0.0, jitter: float = 0.0) -> None:
        p = self.p
        if not len(p) or dt <= 0:
            return
        if jitter:
            p[:, 2:4] += self.rng.normal(0, jitter * dt, (len(p), 2)).astype(np.float32)
        p[:, 3] += gravity * dt
        if drag:
            p[:, 2:4] *= max(0.0, 1 - drag * dt)
        p[:, 0:2] += p[:, 2:4] * dt
        p[:, 4] += dt
        self.p = p[p[:, 4] < p[:, 5]]

    def fade_out(self, within: float) -> None:
        """Make every particle end within the given seconds."""
        self.p[:, 5] = np.minimum(self.p[:, 5], self.p[:, 4] + within)

    def render(self, view: np.ndarray, opacity: float = 1.0) -> None:
        p = self.p
        if not len(p) or opacity <= 0:
            return
        h, w = view.shape[:2]
        s = self.scale
        gh, gw = (h + s - 1) // s, (w + s - 1) // s
        ix = (p[:, 0] / s).astype(np.int32)
        iy = (p[:, 1] / s).astype(np.int32)
        ok = (ix >= 0) & (ix < gw) & (iy >= 0) & (iy < gh)
        if not ok.any():
            return
        p, idx = p[ok], iy[ok] * gw + ix[ok]
        k = (p[:, 4] / p[:, 5])[:, None]
        col = p[:, 7:10] * (1 - k) + p[:, 10:13] * k
        wt = p[:, 6] * (1 - k[:, 0])
        acc = np.stack([np.bincount(idx, col[:, c] * wt, gh * gw) for c in range(3)], -1)
        if self.mode == "add":
            layer = cv2.GaussianBlur(acc.reshape(gh, gw, 3).astype(np.float32), (0, 0), self.sigma)
            add_layer(view, cv2.resize(layer, (w, h)), opacity)
            return
        dens = np.bincount(idx, wt, gh * gw)
        small = np.concatenate([acc, dens[:, None]], 1).reshape(gh, gw, 4).astype(np.float32)
        small = cv2.GaussianBlur(small, (0, 0), self.sigma)
        colour = np.clip(small[..., :3] / np.maximum(small[..., 3:], 1e-6), 0, 255).astype(np.uint8)
        alpha = (1 - np.exp(-small[..., 3])).astype(np.float32)
        cover(view, cv2.resize(alpha, (w, h)), cv2.resize(colour, (w, h)), opacity)


class Streaks:
    """Short lines along their velocity (wind)."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.pos = np.zeros((0, 2), np.float32)
        self.vel = np.zeros((0, 2), np.float32)
        self.age = np.zeros(0, np.float32)
        self.life = np.zeros(0, np.float32)

    def emit(self, pos, vel, life) -> None:
        pos = np.asarray(pos, np.float32).reshape(-1, 2)
        n = len(pos)
        self.pos = np.vstack([self.pos, pos])[-600:]
        self.vel = np.vstack([self.vel, np.broadcast_to(np.asarray(vel, np.float32), (n, 2))])[-600:]
        self.age = np.concatenate([self.age, np.zeros(n, np.float32)])[-600:]
        self.life = np.concatenate([self.life, np.broadcast_to(np.float32(life), (n,))
                                    if np.ndim(life) == 0 else np.asarray(life, np.float32)])[-600:]

    def step_draw(self, view: np.ndarray, dt: float, color, opacity: float, tail: float = 0.05) -> None:
        self.pos += self.vel * dt
        self.age += dt
        keep = self.age < self.life
        self.pos, self.vel, self.age, self.life = self.pos[keep], self.vel[keep], self.age[keep], self.life[keep]
        if not len(self.pos) or opacity <= 0:
            return
        layer = np.zeros_like(view)
        k = 1 - self.age / self.life
        for (x, y), (vx, vy), kk in zip(self.pos, self.vel, k):
            c = tuple(int(v * kk) for v in color)
            cv2.line(layer, (int(x), int(y)), (int(x - vx * tail), int(y - vy * tail)), c, 2, cv2.LINE_AA)
        add_layer(view, layer, opacity)


def make_bolt(rng: np.random.Generator, p0, p1, rough: float = 0.22, depth: int = 5) -> np.ndarray:
    """A lightning bolt from p0 to p1 by midpoint displacement: (2**depth + 1, 2) points."""
    pts = np.array([p0, p1], np.float32)
    for _ in range(depth):
        a, b = pts[:-1], pts[1:]
        d = b - a
        ln = np.linalg.norm(d, axis=1, keepdims=True)
        perp = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(ln, 1e-6)
        mid = (a + b) / 2 + perp * rng.normal(0, rough, (len(a), 1)) * ln
        out = np.empty((len(pts) + len(mid), 2), np.float32)
        out[0::2], out[1::2] = pts, mid
        pts = out
    return pts


def bolt_tree(rng: np.random.Generator, p0, p1, rough: float = 0.22, branches: int = 2) -> list[np.ndarray]:
    """A bolt and a few shorter branches off it."""
    main = make_bolt(rng, p0, p1, rough)
    out = [main]
    d = np.asarray(p1, np.float32) - np.asarray(p0, np.float32)
    ln, ang = float(np.hypot(*d)), math.atan2(d[1], d[0])
    for _ in range(branches):
        s = main[rng.integers(len(main) // 5, max(len(main) * 4 // 5, len(main) // 5 + 1))]
        a = ang + rng.choice([-1, 1]) * rng.uniform(0.4, 1.0)
        e = s + polar(a, ln * rng.uniform(0.2, 0.45))[0]
        out.append(make_bolt(rng, s, e, rough, 4))
    return out


def draw_bolts(view: np.ndarray, bolts: list[np.ndarray], glow, opacity: float = 1.0,
               core=(255, 255, 255), width: int = 2) -> None:
    """Bolts with a wide soft glow and a thin white core, added to the view."""
    if not bolts or opacity <= 0:
        return
    h, w = view.shape[:2]
    small = np.zeros(((h + 1) // 2, (w + 1) // 2, 3), np.uint8)
    cv2.polylines(small, [np.round(b / 2).astype(np.int32) for b in bolts], False, glow, 3, cv2.LINE_AA)
    wide = cv2.GaussianBlur(small, (0, 0), 6)
    near = cv2.GaussianBlur(small, (0, 0), 1.5)
    layer = cv2.resize(cv2.add(cv2.convertScaleAbs(wide, alpha=3), near), (w, h))
    cv2.polylines(layer, [np.round(b).astype(np.int32) for b in bolts], False, core, width, cv2.LINE_AA)
    add_layer(view, layer, opacity)


def glow_dot(view: np.ndarray, center, radius: float, color, opacity: float = 1.0, core: float = 0.4) -> None:
    """A soft glowing ball (additive) with a white centre."""
    if radius < 1 or opacity <= 0:
        return
    h, w = view.shape[:2]
    small = np.zeros(((h + 3) // 4, (w + 3) // 4, 3), np.uint8)
    c = (int(center[0] / 4), int(center[1] / 4))
    cv2.circle(small, c, max(int(radius / 4), 1), color, -1, cv2.LINE_AA)
    cv2.circle(small, c, max(int(radius * core / 4), 1), (255, 255, 255), -1, cv2.LINE_AA)
    small = cv2.GaussianBlur(small, (0, 0), max(radius / 8, 1.0))
    add_layer(view, cv2.resize(small, (w, h)), opacity * 1.6)


def focus_lines(view: np.ndarray, rng: np.random.Generator, center, n: int = 60, color=(255, 255, 255),
                opacity: float = 0.5, inner=(0.35, 0.65)) -> None:
    """Manga speed lines: thin wedges from outside the view pointing at center (new every frame)."""
    if opacity <= 0:
        return
    h, w = view.shape[:2]
    cx, cy = float(center[0]), float(center[1])
    big_r = math.hypot(max(cx, w - cx), max(cy, h - cy)) + 20
    ang = rng.uniform(0, TAU, n)
    half = rng.uniform(0.004, 0.014, n)
    rin = rng.uniform(*inner, n) * big_r
    polys = []
    for a, hw, r in zip(ang, half, rin):
        polys.append(np.int32([[cx + big_r * math.cos(a - hw), cy + big_r * math.sin(a - hw)],
                               [cx + big_r * math.cos(a + hw), cy + big_r * math.sin(a + hw)],
                               [cx + r * math.cos(a), cy + r * math.sin(a)]]))
    layer = np.zeros_like(view)
    cv2.fillPoly(layer, polys, color, cv2.LINE_AA)
    add_layer(view, layer, opacity)


def zoom_blur(view: np.ndarray, center, strength: float) -> None:
    """Radial blur away from center (something rushing at the camera)."""
    if strength <= 0.002:
        return
    h, w = view.shape[:2]
    acc = view.copy()
    for k in (1, 2, 3):
        m = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), 0, 1 + strength * k / 3)
        acc = cv2.addWeighted(acc, 0.62, cv2.warpAffine(view, m, (w, h), borderMode=cv2.BORDER_REFLECT), 0.38, 0)
    view[:] = acc


def rock_texture(rng: np.random.Generator, w: int, h: int, base=(60, 95, 130)) -> np.ndarray:
    """Brown rock with strata, (h, w, 3) uint8."""
    noise = np.zeros((h, w), np.float32)
    for cell, amp in ((64, 0.5), (16, 0.3), (4, 0.2)):
        small = rng.uniform(-1, 1, (h // cell + 2, w // cell + 2)).astype(np.float32)
        noise += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    y = np.arange(h, dtype=np.float32)[:, None]
    strata = 0.5 + 0.5 * np.sin(y * 0.045 + noise * 7)
    shade = 0.8 + 0.4 * noise - 0.3 * (strata > 0.96)
    return np.clip(np.asarray(base, np.float32) * shade[..., None], 0, 255).astype(np.uint8)


def rock_poly(rng: np.random.Generator, n: int = 7) -> np.ndarray:
    """Unit rock outline (n, 2) around the origin."""
    a = np.sort(rng.uniform(0, TAU, n))
    r = rng.uniform(0.7, 1.0, n)
    return np.column_stack([np.cos(a) * r, np.sin(a) * r]).astype(np.float32)


def draw_rock(view: np.ndarray, shape: np.ndarray, center, size: float, rot: float,
              base=(55, 85, 120)) -> None:
    c, s = math.cos(rot), math.sin(rot)
    pts = shape @ np.float32([[c, s], [-s, c]]) * size + np.float32(center)
    lit = (shape * 0.55 + np.float32([-0.2, -0.25])) @ np.float32([[c, s], [-s, c]]) * size + np.float32(center)
    cv2.fillPoly(view, [pts.astype(np.int32)], base, cv2.LINE_AA)
    cv2.fillPoly(view, [lit.astype(np.int32)], tuple(min(int(v * 1.5), 255) for v in base), cv2.LINE_AA)
    cv2.polylines(view, [pts.astype(np.int32)], True, tuple(int(v * 0.45) for v in base), 2, cv2.LINE_AA)


# ---------------------------------------------------------------- styles

@dataclass
class Ctx:
    """One frame of an effect: elapsed e, frame time dt, overall opacity a (fade in / out),
    origin o (hands at start), live anchor q (hands now), view size."""
    e: float
    dt: float
    a: float
    o: np.ndarray
    q: np.ndarray
    w: int
    h: int


class Style:
    """Base: the element's colours and shake; draw() calls the variant's method _<variant>, and
    __init__ calls _init_<variant> when there is one."""

    TITLE = ((170, 250, 255), (0, 120, 255), (10, 20, 120), (0, 90, 255))   # top, bottom, outline, glow (BGR)
    FLASH = (255, 255, 255)
    GRADE = (1.0, 1.0, 1.0)         # BGR gain at full strength
    DARK = 1.0                      # how much of the vignette darkening
    SHAKE = (12.0, 0.5)             # amplitude px, seconds
    VARIANTS: tuple[str, ...] = ()

    def __init__(self, variant: str, rng: np.random.Generator, w: int, h: int, origin: np.ndarray):
        self.variant, self.rng, self.w, self.h = variant, rng, w, h
        self.o = np.asarray(origin, np.float32)
        self.warp = Warp()
        init = getattr(self, f"_init_{variant}", None)
        if init is not None:
            init()

    def draw(self, view: np.ndarray, c: Ctx) -> None:
        getattr(self, f"_{self.variant}")(view, c)

    def shake(self, e: float) -> float:
        amp, dur = self.SHAKE
        return amp * (1 - e / dur) if e < dur else 0.0

    def cols(self) -> np.ndarray:
        """x of the small grid's columns (view pixels)."""
        return self.warp.grid(self.w, self.h)[0][0]


FIRE0, FIRE1 = (170, 235, 255), (0, 25, 150)          # young (pale yellow) -> old (dark red) flame, BGR


class Fire(Style):
    GRADE = (0.85, 0.95, 1.12)
    VARIANTS = ("ball", "stream", "dragons", "ash", "spears")

    def __init__(self, *a):
        rng = a[1]
        self.fire = Particles(rng, 4, 2.0)
        self.sparks = Particles(rng, 2, 0.6)
        self.smoke = Particles(rng, 4, 2.5, "alpha")
        super().__init__(*a)

    def _finish(self, view: np.ndarray, c: Ctx, haze: float = 5.0, drag: float = 0.6, jitter: float = 90) -> None:
        r = self.rng
        if c.e < 2.3:                                      # embers rising from the bottom
            n = int(r.poisson(120 * c.dt))
            pos = np.column_stack([r.uniform(0, c.w, n), r.uniform(c.h * 0.8, c.h + 10, n)])
            self.sparks.emit(pos, np.column_stack([r.normal(0, 25, n), -r.uniform(90, 260, n)]),
                             r.uniform(0.7, 1.6, n), (60, 200, 255), (0, 60, 255), 2.0, c.dt)
        self.fire.step(c.dt, gravity=-150, drag=drag, jitter=jitter)
        self.sparks.step(c.dt, jitter=60)
        self.smoke.step(c.dt, gravity=-30, drag=1.6, jitter=40)
        if haze > 0:
            sx, sy = self.warp.grid(c.w, c.h)
            amp = haze * c.a
            self.warp.apply(view, amp * 0.5 * np.sin(sy * 0.04 + c.e * 7),
                            amp * np.sin(sx * 0.03 + sy * 0.05 - c.e * 11))
        self.smoke.render(view, c.a)
        self.fire.render(view, c.a)
        self.sparks.render(view, c.a)

    def _sparks_from(self, c: Ctx, where, n_per_s: float, speed=(150, 450)) -> None:
        r = self.rng
        n = int(r.poisson(n_per_s * c.dt))
        self.sparks.emit(np.broadcast_to(np.float32(where), (n, 2)) + r.normal(0, 8, (n, 2)),
                         polar(r.uniform(0, TAU, n), r.uniform(*speed, n)) + np.float32([0, -100]),
                         r.uniform(0.3, 0.8, n), (200, 250, 255), (0, 80, 255), 2.5, c.dt)

    # 豪火球: a big fireball from the hands, growing as it comes at the camera.
    def _ball(self, view: np.ndarray, c: Ctx) -> None:
        r = self.rng
        if c.e < 2.0:
            rad = c.h * (0.05 + 0.27 * ease_out(c.e / 0.9) + 0.35 * ease_in(ramp(c.e, 1.3, 2.0)))
            n = int((600 + 30000 * (rad / c.h) ** 2) * c.dt)
            pos = disc(r, n, c.o, rad)
            vel = (pos - c.o) * 0.9 + np.float32([0, -40]) + r.normal(0, 40, (n, 2))
            self.fire.emit(pos, vel, r.uniform(0.25, 0.5, n), FIRE0, FIRE1, r.uniform(4, 8, n), c.dt)
            glow_dot(view, c.o, rad * 0.9, (0, 110, 255), 0.9 * c.a, 0.35)
            m = n // 3                                     # white-hot core
            self.fire.emit(disc(r, m, c.o, rad * 0.45), r.normal(0, 30, (m, 2)), r.uniform(0.15, 0.3, m),
                           (240, 255, 255), (60, 200, 255), 5.0, c.dt)
            self._sparks_from(c, c.o, 60, (200, 600))
        self._finish(view, c, haze=6, drag=1.5)

    # 龍火: a column of flame shot straight at the camera. Seen end-on it is a tunnel of fire:
    # a white-hot disc growing in the hands, flames rushing out from it faster and faster
    # (moving away from the centre = coming closer), and the view blurred away from the centre.
    def _init_stream(self) -> None:
        self.jet = Particles(self.rng, 4, 2.4)

    def _stream(self, view: np.ndarray, c: Ctx) -> None:
        r = self.rng
        on = ramp(c.e, 0.05, 0.3) * (1 - ramp(c.e, 2.0, 2.5))
        rad = c.h * (0.04 + 0.16 * ease_out(ramp(c.e, 0.05, 1.2))) * (1 + 0.06 * math.sin(c.e * 23))
        zoom_blur(view, c.o, 0.1 * on)
        if on > 0:
            n = int(3800 * c.dt * on)
            d = polar(r.uniform(0, TAU, n), 1.0)
            self.jet.emit(c.o + d * r.uniform(rad * 0.5, rad * 1.1, (n, 1)), d * r.uniform(80, 260, (n, 1)),
                          r.uniform(0.5, 0.9, n), FIRE0, FIRE1, r.uniform(2, 4, n), c.dt)
            self._sparks_from(c, c.o, 120, (300, 900))
        p = self.jet.p                                     # perspective: speed grows with the distance
        if len(p):
            p[:, 2:4] += (p[:, 0:2] - c.o) * (3.2 * c.dt)
        self.jet.step(c.dt, jitter=120)
        self._finish(view, c, haze=7, drag=0.3, jitter=140)
        self.jet.render(view, c.a)
        glow_dot(view, c.o, rad * 0.7 * on, (40, 170, 255), 0.7, 0.45)

    # 火龍炎彈: three flame dragons (front, left, right) writhing out of the hands.
    def _init_dragons(self) -> None:
        self.phase = self.rng.uniform(0, TAU, 3)

    def _dragons(self, view: np.ndarray, c: Ctx) -> None:
        r = self.rng
        if 0.08 < c.e < 2.2:
            for base, ph in zip((-math.pi / 2, -math.pi / 2 - 0.75, -math.pi / 2 + 0.75), self.phase):
                n = int(1300 * c.dt)
                ang = base + 0.4 * math.sin(c.e * 6 + ph) + r.normal(0, 0.05, n)
                self.fire.emit(c.o + r.normal(0, 5, (n, 2)), polar(ang, r.uniform(600, 850, n)),
                               r.uniform(0.5, 0.85, n), FIRE0, FIRE1, r.uniform(3, 5, n), c.dt)
            self._sparks_from(c, c.o, 80)
        glow_dot(view, c.o, 50 * c.a * (1 - ramp(c.e, 2.1, 2.5)), (0, 140, 255), 0.9)
        self._finish(view, c, haze=6, drag=0.3, jitter=120)

    # 灰積燒: a cloud of hot ash spreads out, then ignites all at once.
    def _ash(self, view: np.ndarray, c: Ctx) -> None:
        r = self.rng
        if c.e < 1.1:
            n = int(2200 * c.dt)
            ang = r.uniform(-math.pi * 1.1, math.pi * 0.1, n)
            self.smoke.emit(c.o + r.normal(0, 10, (n, 2)), polar(ang, r.uniform(150, 520, n)),
                            r.uniform(2.0, 2.8, n), (160, 158, 155), (95, 95, 98), r.uniform(6.0, 9.0, n), c.dt)
        if c.e >= 1.3 and not getattr(self, "lit", False):
            self.lit = True
            pos = self.smoke.p[:, :2]
            n = len(pos)
            self.fire.emit(pos + r.normal(0, 6, (n, 2)), self.smoke.p[:, 2:4] * 0.3 + np.float32([0, -60]),
                           r.uniform(0.4, 0.9, n), FIRE0, FIRE1, r.uniform(4, 7, n))
            self.smoke.fade_out(0.4)
            pos = pos[r.integers(0, n, min(n, 300))] if n else pos
            self.sparks.emit(pos, r.normal(0, 200, (len(pos), 2)), r.uniform(0.4, 1.0, len(pos)),
                             (200, 250, 255), (0, 80, 255), 3.0)
        self._finish(view, c, haze=6 if c.e > 1.3 else 2, drag=1.2)
        if c.e >= 1.3:
            flash(view, (80, 190, 255), 0.6 * (1 - ramp(c.e, 1.3, 1.55)))

    # 豪火滅矢: volleys of fire spears, then a sea of fire along the bottom.
    def _init_spears(self) -> None:
        self.volley = [(0.08 + 0.09 * i, -math.pi / 2 + self.rng.uniform(-1.15, 1.15)) for i in range(9)]

    def _spears(self, view: np.ndarray, c: Ctx) -> None:
        r = self.rng
        for t0, ang in self.volley:
            if t0 < c.e < t0 + 0.3:
                n = int(1400 * c.dt)
                self.fire.emit(c.o + r.normal(0, 3, (n, 2)), polar(ang + r.normal(0, 0.02, n), r.uniform(1100, 1500, n)),
                               r.uniform(0.35, 0.6, n), (230, 255, 255), FIRE1, r.uniform(3, 5, n), c.dt)
        sea = ramp(c.e, 0.9, 1.4) * (1 - ramp(c.e, 2.2, 2.6))
        if sea > 0:
            n = int(3500 * c.dt * sea)
            self.fire.emit(np.column_stack([r.uniform(-20, c.w + 20, n), r.uniform(c.h - 10, c.h + 15, n)]),
                           np.column_stack([r.normal(0, 30, n), -r.uniform(150, 420, n)]),
                           r.uniform(0.4, 0.9, n), FIRE0, FIRE1, r.uniform(3, 5, n), c.dt)
        self._sparks_from(c, c.o, 60 if c.e < 1 else 0)
        self._finish(view, c, haze=6, drag=0.4)


WATER = (255, 170, 70)                                    # BGR


class Water(Style):
    TITLE = ((255, 250, 225), (255, 150, 30), (90, 30, 0), (255, 120, 0))
    FLASH = (255, 235, 210)
    GRADE = (1.15, 0.97, 0.82)
    SHAKE = (8.0, 0.4)
    VARIANTS = ("wave", "prison", "wall", "fall")

    def __init__(self, *a):
        rng = a[1]
        self.spray = Particles(rng, 2, 0.8)
        self.mist = Particles(rng, 4, 3.0, "alpha")
        super().__init__(*a)

    def _sheet(self, view: np.ndarray, c: Ctx, m_s: np.ndarray, alpha: float = 0.45,
               flow: tuple[float, float] = (0.0, -1.0), refr: float = 7.0, extra=None) -> None:
        """A body of water where the small mask m_s is 1: refraction moving along flow, blue,
        caustic highlights, a bright rim along its edge."""
        sx, sy = self.warp.grid(c.w, c.h)
        e = c.e
        dx = refr * m_s * np.sin(sy * 0.045 + flow[1] * e * 9 + sx * 0.01)
        dy = refr * m_s * np.sin(sx * 0.035 + flow[0] * e * 9 + sy * 0.02 + flow[1] * e * 4)
        if extra is not None:
            dx, dy = dx + extra[0], dy + extra[1]
        self.warp.apply(view, dx, dy)
        cover(view, upscale(m_s, c.w, c.h), WATER, alpha * c.a)
        light = np.maximum(caustics(sx, sy - flow[1] * e * 60, e) * 0.3 * m_s, edge_band(m_s))
        add_small(view, light, (255, 245, 225), 0.8 * c.a)

    def _streaks(self, sy: np.ndarray, e: float, speed: float) -> np.ndarray:
        """Vertical streaks of moving water on the small grid: each column its own phase, length
        and brightness, so no regular pattern shows. speed > 0: up, < 0: down."""
        gw = sy.shape[1]
        if getattr(self, "_col", None) is None or len(self._col[0]) != gw:
            r = self.rng
            self._col = (r.uniform(0, TAU, gw).astype(np.float32), r.uniform(0.03, 0.08, gw).astype(np.float32),
                         (r.uniform(0, 1, gw) < 0.35) * r.uniform(0.4, 1.0, gw).astype(np.float32))
        phase, freq, bright = self._col
        return np.clip(np.sin(sy * freq + e * speed + phase) - 0.6, 0, 1) * 2.5 * bright

    def _spray_along(self, c: Ctx, xs: np.ndarray, top: np.ndarray, n_per_s: float, up=(100, 350)) -> None:
        r = self.rng
        n = int(r.poisson(n_per_s * c.dt))
        i = r.integers(0, len(xs), n)
        self.spray.emit(np.column_stack([xs[i] + r.uniform(-4, 4, n), top[i]]),
                        np.column_stack([r.normal(0, 70, n), -r.uniform(*up, n)]),
                        r.uniform(0.5, 0.9, n), (255, 250, 240), (230, 150, 60), 2.5, c.dt)

    def _finish(self, view: np.ndarray, c: Ctx, gravity: float = 800) -> None:
        self.spray.step(c.dt, gravity=gravity, drag=0.3)
        self.mist.step(c.dt, gravity=-20, drag=1.0, jitter=30)
        self.mist.render(view, c.a)
        self.spray.render(view, c.a)

    # 水亂波: a burst of water from the hands, then a wave surges up and rolls across.
    def _wave(self, view: np.ndarray, c: Ctx) -> None:
        r = self.rng
        if not getattr(self, "burst", False):
            self.burst = True
            n = 400
            self.spray.emit(disc(r, n, c.o, 10), polar(r.uniform(0, TAU, n), r.uniform(200, 650, n)),
                            r.uniform(0.4, 0.9, n), (255, 250, 240), (230, 150, 60), 3.0)
        sx, sy = self.warp.grid(c.w, c.h)
        xs = sx[0]
        rise = ease_out(ramp(c.e, 0.2, 0.9)) * (1 - ease_in(ramp(c.e, 2.2, 2.9)))
        top = (c.h - c.h * 0.6 * rise * (0.75 + 0.25 * np.sin(xs * 0.012 - c.e * 5))
               - 16 * rise * np.sin(xs * 0.05 + c.e * 9))
        ring = None
        if c.e < 1.2:
            ring = ring_offsets(sx, sy, c.o, 900 * c.e, 40, 14 * (1 - c.e / 1.2))
        self._sheet(view, c, soft_below(top, sy, 2.5), 0.5, (1.0, -0.4), 7, ring)
        self._spray_along(c, xs, top, 700 * rise)
        self._finish(view, c)

    # 水牢: a sphere of water around the hands (it follows them, as the user keeps it up).
    def _prison(self, view: np.ndarray, c: Ctx) -> None:
        r = self.rng
        rad = c.h * 0.3 * ease_out(ramp(c.e, 0.0, 0.5)) * (1 + 0.03 * math.sin(c.e * 7))
        if rad < 3:
            return
        sx, sy = self.warp.grid(c.w, c.h)
        dx, dy = sx - c.q[0], sy - c.q[1]
        dist = np.sqrt(dx * dx + dy * dy)
        inside = np.clip((rad - dist) / 10, 0, 1).astype(np.float32)
        k2 = np.clip(dist / rad, 0, 1) ** 2
        wob = 4 * np.sin(sy * 0.06 + c.e * 6)
        self._sheet(view, c, inside, 0.35, (0.4, -0.6), 4,
                    (inside * (-dx * 0.35 * (1 - k2) + wob), inside * (-dy * 0.35 * (1 - k2))))
        layer = np.zeros_like(view)
        q = (int(c.q[0]), int(c.q[1]))
        cv2.circle(layer, q, int(rad), (255, 220, 170), 5, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), 4)
        cv2.circle(layer, q, int(rad), (255, 240, 220), 2, cv2.LINE_AA)
        cv2.ellipse(layer, q, (int(rad * 0.8), int(rad * 0.8)), 0, 200, 250, (255, 255, 255), 4, cv2.LINE_AA)
        add_layer(view, layer, c.a)
        n = int(r.poisson(40 * c.dt))                      # bubbles rising inside
        self.spray.emit(disc(r, n, c.q + np.float32([0, rad * 0.4]), rad * 0.5),
                        np.column_stack([r.normal(0, 10, n), -r.uniform(40, 120, n)]),
                        r.uniform(0.8, 1.5, n), (255, 250, 240), (255, 200, 120), 3.0, c.dt)
        self._finish(view, c, gravity=0)

    # 水陣壁: a wall of water rising in front of the user.
    def _wall(self, view: np.ndarray, c: Ctx) -> None:
        sx, sy = self.warp.grid(c.w, c.h)
        xs = sx[0]
        rise = ease_out(ramp(c.e, 0.05, 0.6)) * (1 - ease_in(ramp(c.e, 2.3, 2.95)))
        top = c.h - c.h * 0.95 * rise + 14 * np.sin(xs * 0.03 - c.e * 8) + 8 * np.sin(xs * 0.11 + c.e * 13)
        m_s = soft_below(top, sy, 2.5)
        self._sheet(view, c, m_s, 0.32, (0.0, 1.6), 9)
        add_small(view, self._streaks(sy, c.e, 14) * m_s, (255, 240, 220), 0.45 * c.a)
        self._spray_along(c, xs, top, 900 * rise, (150, 400))
        self._finish(view, c)

    # 大瀑布: a waterfall crashing down from the top, splashing at the bottom.
    def _fall(self, view: np.ndarray, c: Ctx) -> None:
        r = self.rng
        sx, sy = self.warp.grid(c.w, c.h)
        xs = sx[0]
        bottom = (c.h + 30) * ease_in(ramp(c.e, 0.1, 0.65)) + 15 * np.sin(xs * 0.04 + c.e * 6)
        fade = 1 - ramp(c.e, 2.3, 2.9)
        m_s = np.clip((bottom[None, :] - sy) / 2.5, 0, 1).astype(np.float32) * fade
        self._sheet(view, c, m_s, 0.38, (0.0, -2.5), 8)
        add_small(view, self._streaks(sy, c.e, -24) * m_s, (255, 245, 230), 0.7 * c.a)
        if c.e > 0.6 and fade > 0:
            n = int(r.poisson(1500 * c.dt * fade))
            self.spray.emit(np.column_stack([r.uniform(0, c.w, n), r.uniform(c.h - 8, c.h, n)]),
                            np.column_stack([r.normal(0, 120, n), -r.uniform(150, 480, n)]),
                            r.uniform(0.4, 0.8, n), (255, 250, 240), (230, 150, 60), 2.5, c.dt)
            m = int(r.poisson(120 * c.dt * fade))
            self.mist.emit(np.column_stack([r.uniform(0, c.w, m), r.uniform(c.h - 30, c.h, m)]),
                           np.column_stack([r.normal(0, 40, m), -r.uniform(30, 90, m)]),
                           r.uniform(1.0, 1.8, m), (250, 245, 240), (240, 235, 230), 2.5, c.dt)
        self._finish(view, c, gravity=900)

    def shake(self, e: float) -> float:
        base = super().shake(e)
        if self.variant == "fall":
            base += 14 * (1 - ramp(e, 0.6, 1.2)) * (e > 0.6)
        return base


WIND = (235, 245, 248)                                    # pale air, BGR


class Wind(Style):
    """Air is drawn translucent: pale white blended over the view, and the view behind smeared."""

    TITLE = ((255, 255, 255), (205, 212, 218), (60, 60, 62), (215, 225, 232))
    FLASH = (245, 248, 250)
    GRADE = (1.0, 1.0, 1.0)
    DARK = 0.8
    SHAKE = (10.0, 0.45)
    VARIANTS = ("blades", "gust", "dust", "bullet", "bullets")

    def __init__(self, *a):
        rng = a[1]
        self.streaks = Streaks(rng)
        self.dust = Particles(rng, 4, 2.2, "alpha")
        super().__init__(*a)

    def _radial_streaks(self, c: Ctx, center, n_per_s: float, speed=(900, 1600)) -> None:
        r = self.rng
        n = int(r.poisson(n_per_s * c.dt))
        ang = r.uniform(0, TAU, n)
        d = polar(ang, 1.0)
        self.streaks.emit(np.float32(center) + d * r.uniform(30, 120, (n, 1)), d * r.uniform(*speed, (n, 1)),
                          r.uniform(0.25, 0.5, n))

    def _shear(self, view: np.ndarray, c: Ctx, amp: float) -> None:
        sx, sy = self.warp.grid(c.w, c.h)
        self.warp.apply(view, amp * c.a * np.sin(sy * 0.05 + c.e * 20), np.zeros_like(sy))

    def _finish(self, view: np.ndarray, c: Ctx, streaks: float = 0.45) -> None:
        self.dust.step(c.dt, drag=1.8, jitter=60)
        self.dust.render(view, c.a)
        self.streaks.step_draw(view, c.dt, WIND, streaks * c.a)

    # 鐮鼬: crescent wind blades flying out of the hands (clear air with a bright edge).
    def _init_blades(self) -> None:
        r = self.rng
        self.blades = [(0.1 + 0.12 * i, -math.pi / 2 + r.uniform(-1.7, 1.7)) for i in range(15)]

    def _blades(self, view: np.ndarray, c: Ctx) -> None:
        self._shear(view, c, 4)
        h, w = view.shape[:2]
        body = np.zeros(((h + 1) // 2, (w + 1) // 2), np.uint8)
        edge = np.zeros((h, w), np.uint8)
        th = np.linspace(-1.72, 1.72, 24)
        for t0, ang in self.blades:
            tt = c.e - t0
            if not 0 < tt < 0.9:
                continue
            d = np.float32([math.cos(ang), math.sin(ang)])
            pos = c.o + d * (950 * tt)
            size = 50 + 280 * tt
            outer = pos + size * np.column_stack([np.cos(ang + th), np.sin(ang + th)])
            inner = pos - d * size * 0.3 + size * np.column_stack([np.cos(ang + th[::-1]), np.sin(ang + th[::-1])])
            k = 1 - tt / 0.9
            cv2.fillPoly(body, [np.round(np.vstack([outer, inner]) / 2).astype(np.int32)], int(255 * k), cv2.LINE_AA)
            cv2.polylines(edge, [np.round(outer).astype(np.int32)], False, int(255 * k), 2, cv2.LINE_AA)
        m = cv2.resize(cv2.GaussianBlur(body, (0, 0), 2), (w, h)).astype(np.float32) / 255
        edge = cv2.GaussianBlur(edge, (0, 0), 1).astype(np.float32) / 255
        cover(view, np.maximum(m * 0.4, edge * 0.85), WIND, c.a)
        if c.e < 2.0:
            self._radial_streaks(c, c.o, 200)
        self._finish(view, c, 0.35)

    # 突破: a blast of wind from the hands at the camera.
    def _gust(self, view: np.ndarray, c: Ctx) -> None:
        on = ramp(c.e, 0.05, 0.25) * (1 - ramp(c.e, 1.6, 2.4))
        zoom_blur(view, c.o, 0.08 * on)
        if on > 0:
            self._radial_streaks(c, c.o, 420 * on)
        focus_lines(view, self.rng, c.o, 70, WIND, opacity=0.25 * on * c.a)
        self._finish(view, c)

    # 風塵: the same blast, carrying a wave of dust.
    def _dust(self, view: np.ndarray, c: Ctx) -> None:
        r = self.rng
        on = ramp(c.e, 0.05, 0.25) * (1 - ramp(c.e, 1.6, 2.4))
        if on > 0:
            n = int(1400 * c.dt * on)
            self.dust.emit(c.o + r.normal(0, 15, (n, 2)), polar(r.uniform(0, TAU, n), r.uniform(150, 500, n)),
                           r.uniform(0.9, 1.6, n), (110, 160, 200), (90, 125, 160), r.uniform(6.0, 9.0, n), c.dt)
        zoom_blur(view, c.o, 0.06 * on)
        if on > 0:
            self._radial_streaks(c, c.o, 300 * on)
        focus_lines(view, self.rng, c.o, 50, WIND, opacity=0.2 * on * c.a)
        self._shear(view, c, 3)
        self._finish(view, c)

    # 真空波 / 真空連波: huge rings of compressed air bursting out of the hands in 3D, seen almost
    # edge-on: each is a flat ellipse in its own direction. It starts as a ring around the hands;
    # as it spreads, its two long sides become bands of air sweeping across the whole view (the
    # curved ends are already outside it): bundles of thin tapered lines over a band where the
    # view behind is blurred.
    def _init_bullet(self) -> None:
        self.rings = self._make_rings(int(self.rng.integers(3, 6)), 0.32)

    def _init_bullets(self) -> None:
        self.rings = self._make_rings(int(self.rng.integers(8, 11)), 0.17)

    def _make_rings(self, n: int, gap: float) -> list[dict]:
        r = self.rng
        out = []
        for i in range(n):
            width = r.uniform(40, 90)
            m = int(r.integers(16, 26))
            sides = r.uniform(0, 1, m) < 0.8               # most lines on the long sides
            start = np.where(sides, r.choice([-1, 1], m) * math.pi / 2 + r.normal(0, 0.35, m),
                             r.uniform(0, TAU, m))
            out.append(dict(t0=0.12 + gap * i + r.uniform(0, 0.04),
                            phi=r.uniform(0, math.pi),            # direction of the long axis
                            ratio=0.45 if i == 0 else r.uniform(0.06, 0.3),   # short / long axis
                            near=r.uniform(0, TAU),              # the side facing the camera
                            b0=self.h * r.uniform(0.12, 0.18),   # short half-axis at the start
                            vb=r.uniform(500, 800),              # ... and how fast it grows (px/s)
                            width=width, glide=r.choice([-1, 1]) * r.uniform(300, 700),
                            off=r.normal(0, width / 4, m), start=start - r.uniform(0.2, 0.8, m),
                            span=r.uniform(0.5, 1.6, m), thick=r.uniform(1.5, 4.5, m),
                            bright=r.uniform(0.45, 1.0, m)))
        return out

    def _bullet(self, view: np.ndarray, c: Ctx) -> None:
        h, w = view.shape[:2]
        lines = np.zeros((h, w), np.uint8)
        haze = np.zeros(((h + 1) // 2, (w + 1) // 2), np.uint8)
        far = math.hypot(w, h)
        u = np.linspace(0, 1, 32)
        taper = np.sin(np.pi * u)                          # pointed ends
        drawn = False
        for g in self.rings:
            tt = c.e - g["t0"]
            if tt <= 0:
                continue
            b = g["b0"] + g["vb"] * tt ** 1.5              # short half-axis: slow, then rushing out
            if b > far:
                continue
            a = b / g["ratio"]                             # long half-axis
            fade = 1 - b / far
            grow = 0.6 + b / 250                           # the bands widen as they spread
            cp, sp = math.cos(g["phi"]), math.sin(g["phi"])
            rot = np.float32([[cp, sp], [-sp, cp]])
            slide = g["glide"] * tt / a                    # lines run along the ring
            for off, st, span, th, br in zip(g["off"], g["start"], g["span"], g["thick"], g["bright"]):
                ang = st + slide + span * u
                cs, sn = np.cos(ang), np.sin(ang)
                nrm = np.column_stack([b * cs, a * sn])    # the ellipse's outward normal
                nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
                base = np.column_stack([a * cs, b * sn]) + nrm * (off * grow)
                t = (th * grow ** 0.5 * (0.6 + 0.5 * (1 + np.sin(ang - g["near"]))) * taper)[:, None]
                poly = np.vstack([base + nrm * t, (base - nrm * t)[::-1]]) @ rot + c.o
                if (poly[:, 0].max() < 0 or poly[:, 0].min() > w or poly[:, 1].max() < 0
                        or poly[:, 1].min() > h):
                    continue
                cv2.fillPoly(lines, [np.round(poly).astype(np.int32)], int(255 * br * fade), cv2.LINE_AA)
                drawn = True
            band = max(int(g["width"] * grow / 2), 1)
            cv2.ellipse(haze, (int(c.o[0] / 2), int(c.o[1] / 2)), (int(min(a, 4 * far) / 2), int(b / 2)),
                        math.degrees(g["phi"]), 0, 360, int(150 * fade), band, cv2.LINE_AA)
        if not drawn:
            self._finish(view, c)
            return
        hz = cv2.resize(cv2.GaussianBlur(haze, (0, 0), 6), (w, h)).astype(np.float32) / 255
        cover(view, hz, cv2.GaussianBlur(view, (0, 0), 4), 1.0)
        cover(view, hz, WIND, 0.3 * c.a)
        cover(view, cv2.GaussianBlur(lines, (0, 0), 1.0).astype(np.float32) / 255, WIND, 0.85 * c.a)
        self._finish(view, c)

    _bullets = _bullet


class Earth(Style):
    TITLE = ((150, 215, 245), (30, 95, 160), (15, 30, 50), (40, 130, 220))
    FLASH = (200, 225, 240)
    GRADE = (0.88, 0.97, 1.08)
    SHAKE = (18.0, 0.9)
    VARIANTS = ("fang", "wall", "swamp", "dragon")

    def __init__(self, *a):
        rng, w, h = a[1], a[2], a[3]
        self.dust = Particles(rng, 4, 2.2, "alpha")
        self.tex = rock_texture(rng, w, h)
        self.rocks: list[list] = []                       # [x, y, vx, vy, rot, spin, size, shape]
        super().__init__(*a)


    def _dust_at(self, c: Ctx, pos, n: int, up=(30, 160), spread: float = 80) -> None:
        r = self.rng
        pos = np.asarray(pos, np.float32).reshape(-1, 2)
        if not len(pos) or n <= 0:
            return
        p = pos[r.integers(0, len(pos), n)] + r.normal(0, 6, (n, 2))
        self.dust.emit(p, np.column_stack([r.normal(0, spread, n), -r.uniform(*up, n)]),
                       r.uniform(0.9, 1.7, n), (120, 150, 180), (95, 115, 135), r.uniform(2.5, 4.0, n), c.dt)

    def _throw_rocks(self, pos, n: int, up=(300, 700)) -> None:
        r = self.rng
        pos = np.asarray(pos, np.float32).reshape(-1, 2)
        for _ in range(n if len(pos) else 0):
            x, y = pos[r.integers(len(pos))]
            self.rocks.append([x, y, r.normal(0, 160), -r.uniform(*up), r.uniform(0, TAU), r.normal(0, 6),
                               r.uniform(5, 14), rock_poly(r)])
        self.rocks = self.rocks[-80:]

    def _finish(self, view: np.ndarray, c: Ctx) -> None:
        for k in self.rocks:
            k[0] += k[2] * c.dt
            k[1] += k[3] * c.dt
            k[3] += 1300 * c.dt
            k[4] += k[5] * c.dt
        self.rocks = [k for k in self.rocks if k[1] < c.h + 40]
        for x, y, _, _, rot, _, size, shape in self.rocks:
            draw_rock(view, shape, (x, y), size, rot)
        self.dust.step(c.dt, gravity=-15, drag=1.3, jitter=40)
        self.dust.render(view, c.a)

    def _crack(self, view: np.ndarray, path: np.ndarray, glow=(60, 150, 240)) -> None:
        if len(path) < 2:
            return
        pts = [np.round(path).astype(np.int32)]
        layer = np.zeros_like(view)
        cv2.polylines(layer, pts, False, glow, 5, cv2.LINE_AA)
        add_layer(view, cv2.GaussianBlur(layer, (0, 0), 5), 1.2)
        cv2.polylines(view, pts, False, (25, 35, 45), 4, cv2.LINE_AA)
        cv2.polylines(view, pts, False, (90, 190, 255), 1, cv2.LINE_AA)

    # 追牙: cracks race through the ground from the hands, then rock fangs burst up where they end.
    def _init_fang(self) -> None:
        r = self.rng
        self.paths = []
        # The cracks end inside the view, a fang's half-width from the sides and above the bottom,
        # so each fang stands whole on the ground instead of rising from below the edge (where the
        # seal strip is).
        mx, bottom = 40, self.h * 0.9
        o = self.o.copy()
        o[0] = np.clip(o[0], mx, self.w - mx)
        o[1] = min(o[1], bottom - 20)
        for base in (math.pi / 2 - 1.1, math.pi / 2 - 0.4, math.pi / 2 + 0.4, math.pi / 2 + 1.1):
            p, a = [o], base
            while mx <= p[-1][0] < self.w - mx and p[-1][1] < bottom and len(p) < 200:
                a += r.normal(0, 0.35)
                a = 0.7 * a + 0.3 * base
                p.append(p[-1] + np.float32([math.cos(a), math.sin(a)]) * 14)
            p = np.array(p, np.float32)
            seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            self.paths.append((p, seg))

    def _fang(self, view: np.ndarray, c: Ctx) -> None:
        prog = ease_out(ramp(c.e, 0.1, 1.0))
        tips = []
        for p, seg in self.paths:
            k = int(np.searchsorted(seg, prog * seg[-1], side="right"))
            self._crack(view, p[:max(k, 1)])
            tips.append(p[max(k - 1, 0)])
        if prog < 1:
            self._dust_at(c, tips, int(260 * c.dt), spread=60)
        up = ease_out(ramp(c.e, 1.0, 1.3)) * (1 - ramp(c.e, 2.4, 2.95))
        if up > 0:
            if not getattr(self, "erupted", False):
                self.erupted = True
                self._throw_rocks(tips, 30)
                self._dust_at(c, tips, 150, up=(100, 300), spread=150)
            for i, (x, y) in enumerate(tips):
                y = min(y, c.h)
                hgt, half = c.h * 0.34 * up * (0.8 + 0.1 * (i % 3)), 34
                spike = np.int32([[x - half, y + 5], [x + half, y + 5], [x + 6, y - hgt]])
                cv2.fillPoly(view, [spike], (55, 90, 125), cv2.LINE_AA)
                cv2.fillPoly(view, [np.int32([[x - half, y + 5], [x - 4, y + 5], [x + 6, y - hgt]])],
                             (85, 125, 165), cv2.LINE_AA)
                cv2.polylines(view, [spike], True, (25, 40, 55), 2, cv2.LINE_AA)
        self._finish(view, c)

    # 土流壁: a wall of earth rises in front of the user, shedding dust and rocks.
    def _init_wall(self) -> None:
        r = self.rng
        n = len(self.cols())
        jag = np.cumsum(r.normal(0, 4, n))
        jag = cv2.GaussianBlur((jag - jag.mean()).astype(np.float32)[None, :], (0, 0), 1.5)[0]
        self.jag = jag + r.uniform(0, 20, n) * (r.uniform(0, 1, n) < 0.15)

    def _wall(self, view: np.ndarray, c: Ctx) -> None:
        sx, sy = self.warp.grid(c.w, c.h)
        rise = ease_out(ramp(c.e, 0.15, 0.75)) * (1 - ease_in(ramp(c.e, 2.4, 2.95)))
        hgt = c.h * 0.72 * rise
        top = c.h - hgt + self.jag * rise
        m_s = soft_below(top, sy, 1.2)
        m = upscale(m_s, c.w, c.h)
        tex = np.roll(self.tex, int(c.h - hgt), axis=0)
        cover(view, m, tex, 0.94)
        add_small(view, edge_band(m_s), (90, 130, 170), 0.8)
        edge = np.column_stack([sx[0], top])
        if 0.15 < c.e < 0.8:
            self._dust_at(c, edge, int(500 * c.dt), spread=60)
            self._throw_rocks(edge, int(self.rng.poisson(40 * c.dt)))
            self._dust_at(c, np.column_stack([sx[0], np.full_like(sx[0], c.h)]), int(400 * c.dt), spread=120)
        self._finish(view, c)

    # 黃泉沼: the ground turns into a bubbling swamp of mud.
    def _init_swamp(self) -> None:
        self.mud = np.clip(self.tex.astype(np.float32) * 0.45 + np.float32([15, 28, 38]), 0, 255).astype(np.uint8)
        self.bubbles: list[list[float]] = []               # x, y, born, life, radius

    def _swamp(self, view: np.ndarray, c: Ctx) -> None:
        r = self.rng
        sx, sy = self.warp.grid(c.w, c.h)
        xs = sx[0]
        level = ease_out(ramp(c.e, 0.1, 0.9)) * (1 - ease_in(ramp(c.e, 2.4, 2.95)))
        top = c.h - c.h * 0.45 * level + 10 * np.sin(xs * 0.02 + c.e * 1.5) + 5 * np.sin(xs * 0.07 - c.e * 2.3)
        m_s = soft_below(top, sy, 3)
        self.warp.apply(view, 7 * m_s * np.sin(sy * 0.04 + c.e * 2), 5 * m_s * np.sin(sx * 0.03 + c.e * 1.7))
        cover(view, upscale(m_s, c.w, c.h), self.mud, 0.85 * c.a)
        gloss = caustics(sx, sy * 2.2, c.e * 0.5, 0.7) * 0.15 * m_s
        add_small(view, np.maximum(gloss, edge_band(m_s) * 0.5), (120, 150, 170), c.a)
        for _ in range(int(r.poisson(22 * c.dt * level))):
            i = r.integers(len(xs))
            y = r.uniform(min(top[i] + 15, c.h - 1), c.h)       # the water line can be below the picture
            self.bubbles.append([xs[i], y, c.e, r.uniform(0.5, 1.1), r.uniform(10, 28)])
        self.bubbles = [b for b in self.bubbles if c.e - b[2] < b[3] + 0.15]
        for x, y, born, life, rad in self.bubbles:
            k = (c.e - born) / life
            if k < 1:                                      # growing dome
                rr = int(rad * k) + 1
                cv2.circle(view, (int(x), int(y)), rr, (35, 55, 70), -1, cv2.LINE_AA)
                cv2.ellipse(view, (int(x - rr * 0.3), int(y - rr * 0.3)), (max(rr // 3, 1), max(rr // 4, 1)),
                            0, 0, 360, (130, 160, 180), -1, cv2.LINE_AA)
            else:                                          # popped: a ring spreading
                cv2.circle(view, (int(x), int(y)), int(rad * (1 + 6 * (k - 1))), (90, 115, 135), 2, cv2.LINE_AA)
        self._finish(view, c)

    # 土龍彈: a dragon's head of rock rises out of the ground, opens its jaws and fires earth
    # bullets at the camera, then sinks back. The head faces the camera (drawn front-on).
    FIRE_AT = (1.0, 1.22, 1.44, 1.66, 1.88)                # bullet launch times

    # Front view in units of the head size, origin at the mouth, y down.
    _HALF = [[-0.56, 0.02], [-0.68, -0.26], [-0.62, -0.52], [-0.92, -0.74], [-1.12, -1.22], [-0.74, -0.92],
             [-0.50, -0.80], [-0.40, -1.02], [-0.28, -0.84], [-0.14, -1.10]]
    SKULL = np.float32(_HALF + [[0.0, -0.90]] + [[-x, y] for x, y in reversed(_HALF)] + [[0.36, 0.06], [-0.36, 0.06]])
    SNOUT = np.float32([[-0.30, -0.42], [0.30, -0.42], [0.38, -0.04], [0.0, 0.02], [-0.38, -0.04]])
    JAW = np.float32([[-0.52, 0.00], [-0.80, 0.16], [-0.50, 0.22], [-0.36, 0.38], [-0.16, 0.46], [0.00, 0.48],
                      [0.16, 0.46], [0.36, 0.38], [0.50, 0.22], [0.80, 0.16], [0.52, 0.00], [0.0, 0.05]])
    NECK = np.float32([[-0.42, 0.0], [0.42, 0.0], [0.55, 3.0], [-0.55, 3.0]])

    def _init_dragon(self) -> None:
        r = self.rng
        self.x0 = float(np.clip(self.o[0], self.w * 0.3, self.w * 0.7))
        self.size = self.h * 0.34
        self.bullets = [dict(t0=t, shape=rock_poly(r, 9), spin=r.normal(0, 4),
                             aim=np.float32([r.uniform(-1, 1) * self.w * 0.45, r.uniform(-0.35, 0.25) * self.h]))
                        for t in self.FIRE_AT]

    def _head_y(self, e: float) -> float:
        """y of the mouth: from below the view up to 60 % of its height, and back down at the end."""
        up = ease_out(ramp(e, 0.1, 0.85)) * (1 - ease_in(ramp(e, 2.35, 2.95)))
        return self.h + self.size * 1.3 - up * (self.h * 0.4 + self.size * 1.3)

    def _textured(self, view: np.ndarray, polys: list[np.ndarray], shade: float = 1.0) -> None:
        """Fill polygons with the rock texture (only inside their bounding box) and outline them."""
        h, w = view.shape[:2]
        pts = [np.round(p).astype(np.int32) for p in polys]
        allp = np.vstack(pts)
        x0, y0 = max(int(allp[:, 0].min()) - 2, 0), max(int(allp[:, 1].min()) - 2, 0)
        x1, y1 = min(int(allp[:, 0].max()) + 3, w), min(int(allp[:, 1].max()) + 3, h)
        if x0 >= x1 or y0 >= y1:
            return
        roi = view[y0:y1, x0:x1]
        mask = np.zeros(roi.shape[:2], np.uint8)
        cv2.fillPoly(mask, [q - np.int32([x0, y0]) for q in pts], 255, cv2.LINE_AA)
        tex = self.tex[y0:y1, x0:x1]
        cover(roi, mask.astype(np.float32) / 255, tex if shade == 1.0 else cv2.convertScaleAbs(tex, alpha=shade))
        cv2.polylines(view, pts, True, (20, 32, 45), 3, cv2.LINE_AA)

    def _dragon(self, view: np.ndarray, c: Ctx) -> None:
        r = self.rng
        s = self.size
        mouth = np.float32([self.x0, self._head_y(c.e)])
        ground = np.float32([[self.x0 + dx, c.h] for dx in np.linspace(-0.5 * s, 0.5 * s, 5)])
        if 0.1 < c.e < 0.9:                                # bursting out of the ground
            self._dust_at(c, ground, int(500 * c.dt), up=(60, 250), spread=160)
            self._throw_rocks(ground, int(r.poisson(30 * c.dt)), (300, 800))
        if c.e > 0.05:
            for k in range(4):
                a = math.pi + k * math.pi / 3 + 0.3
                end = (self.x0 + math.cos(a) * s * 1.3, c.h + math.sin(a) * 30)
                self._crack(view, make_bolt(np.random.default_rng(k), (self.x0, c.h), end, 0.15, 3), (40, 110, 200))
        opened = ease_out(ramp(c.e, 0.8, 1.0)) * (1 - ramp(c.e, 2.2, 2.5))
        jaw_y = opened * 0.32

        self._textured(view, [mouth + self.NECK * s], 0.8)
        self._textured(view, [mouth + (self.JAW + np.float32([0, jaw_y])) * s], 0.9)
        if opened > 0.05:                                  # the open mouth, glowing when it fires
            cv2.ellipse(view, tuple(np.int32(mouth + np.float32([0, (0.06 + jaw_y * 0.5) * s]))),
                        (int(0.36 * s), int((0.04 + jaw_y * 0.55) * s)), 0, 0, 360, (20, 25, 45), -1, cv2.LINE_AA)
            firing = max([1 - (c.e - t) / 0.2 for t in self.FIRE_AT if 0 <= c.e - t < 0.2], default=0.0)
            glow_dot(view, mouth + np.float32([0, 0.1 * s]), 0.3 * s * (0.4 + firing), (30, 110, 220), 0.8 * opened, 0.3)
        self._textured(view, [mouth + self.SKULL * s])
        self._textured(view, [mouth + self.SNOUT * s], 1.25)
        for side in (-1, 1):                               # teeth, nostrils, brows, eyes
            for k in range(3):
                x = side * (0.1 + 0.11 * k)
                up = np.float32([[x - 0.04, 0.05], [x + 0.04, 0.05], [x, 0.16]])
                dn = np.float32([[x - 0.04, 0.05 + jaw_y], [x + 0.04, 0.05 + jaw_y], [x, jaw_y - 0.06]])
                for t in (up, dn):
                    cv2.fillPoly(view, [np.round(mouth + t * s).astype(np.int32)], (200, 215, 225), cv2.LINE_AA)
            cv2.ellipse(view, tuple(np.int32(mouth + np.float32([side * 0.12, -0.22]) * s)),
                        (int(0.05 * s), int(0.03 * s)), 0, 0, 360, (15, 22, 30), -1, cv2.LINE_AA)
            brow = np.float32([[side * 0.10, -0.56], [side * 0.3, -0.68], [side * 0.54, -0.60]])
            cv2.polylines(view, [np.round(mouth + brow * s).astype(np.int32)], False, (20, 32, 45), 4, cv2.LINE_AA)
            glow_dot(view, mouth + np.float32([side * 0.3, -0.52]) * s, 0.09 * s, (0, 150, 255),
                     ramp(c.e, 0.5, 0.8), 0.45)

        for b in self.bullets:                             # earth bullets coming at the camera
            tt = c.e - b["t0"]
            if not 0 <= tt < 0.5:
                continue
            k = tt / 0.5
            z = k ** 2                                     # far -> near
            pos = mouth + np.float32([0, 0.1 * s]) + b["aim"] * z
            rad = 0.06 * s + c.h * 0.32 * z
            if k > 0.15:
                self._dust_at(c, [pos], int(800 * c.dt), up=(0, 40), spread=60)
            rot = b["spin"] * tt
            cs, sn = math.cos(rot), math.sin(rot)
            self._textured(view, [b["shape"] @ np.float32([[cs, sn], [-sn, cs]]) * rad + pos], 1.1)
        self._finish(view, c)

    def shake(self, e: float) -> float:
        base = super().shake(e) + 2.5 * (e < 2.4)          # a rumble the whole time
        if self.variant == "dragon":                       # a jolt as each bullet goes past
            base += 9 * sum(1 for t in self.FIRE_AT if 0.45 < e - t < 0.6)
        return base


BOLT_GLOW = (255, 170, 70)                                # electric blue, BGR


class Lightning(Style):
    TITLE = ((255, 255, 255), (255, 200, 110), (90, 40, 10), (255, 170, 70))
    FLASH = (255, 240, 220)
    GRADE = (1.12, 0.98, 0.85)
    DARK = 1.15
    SHAKE = (10.0, 0.4)
    VARIANTS = ("chidori", "orb", "ground")

    def __init__(self, *a):
        self.sparks = Particles(a[1], 2, 0.6)
        super().__init__(*a)

    def _finish(self, view: np.ndarray, c: Ctx, strobe: float = 0.12, aberr: int = 3) -> None:
        self.sparks.step(c.dt, gravity=300, drag=1.0)
        self.sparks.render(view, c.a)
        if self.rng.random() < strobe * c.a:
            add_layer(view, np.full_like(view, (60, 45, 30)), 1.0)
        if aberr and c.a > 0.3:                            # colour fringes
            view[:, :, 0] = np.roll(view[:, :, 0], -aberr, axis=1)
            view[:, :, 2] = np.roll(view[:, :, 2], aberr, axis=1)

    def _spark(self, c: Ctx, where, n_per_s: float, speed=(200, 650)) -> None:
        r = self.rng
        n = int(r.poisson(n_per_s * c.dt))
        self.sparks.emit(np.broadcast_to(np.float32(where), (n, 2)), polar(r.uniform(0, TAU, n), r.uniform(*speed, n)),
                         r.uniform(0.15, 0.4, n), (255, 255, 255), (255, 150, 40), 3.0, c.dt)

    def _crackle(self, c: Ctx, center, n: int, reach=(40, 150), rough: float = 0.3) -> list[np.ndarray]:
        r = self.rng
        out = []
        for _ in range(n):
            end = np.float32(center) + polar(r.uniform(0, TAU), r.uniform(*reach))[0]
            out.append(make_bolt(r, center, end, rough, 4))
        return out

    # 千鳥: chakra lightning gathered in the hand, crackling and chirping (follows the hands).
    def _chidori(self, view: np.ndarray, c: Ctx) -> None:
        on = ramp(c.e, 0, 0.25) * (1 - ramp(c.e, 2.3, 2.8))
        q = c.q
        glow_dot(view, q, (34 + 6 * math.sin(c.e * 40)) * on, BOLT_GLOW, 1.0, 0.45)
        bolts = self._crackle(c, q, int(10 * on) + 1)
        if on > 0.5:
            r = self.rng
            for _ in range(2):
                end = q + polar(r.uniform(0, TAU), r.uniform(180, 320))[0]
                bolts += bolt_tree(r, q, end, 0.25, 1)
        draw_bolts(view, bolts, BOLT_GLOW, on)
        self._spark(c, q, 300 * on)
        self._finish(view, c, 0.15)

    # 雷球: a ball of lightning grows in the hands, then is thrown at the camera.
    def _orb(self, view: np.ndarray, c: Ctx) -> None:
        q = c.q if c.e < 1.1 else self.held
        if c.e < 1.1:
            self.held = c.q.copy()
            rad = 15 + 55 * ease_out(c.e / 0.8)
            glow_dot(view, q, rad, BOLT_GLOW, 1.0, 0.5)
            draw_bolts(view, self._crackle(c, q, 8, (rad * 0.9, rad * 1.7), 0.35), BOLT_GLOW, 1.0)
            self._spark(c, q, 150)
        elif c.e < 1.6:
            k = ease_in(ramp(c.e, 1.1, 1.6))
            rad = 70 + c.h * 0.9 * k
            glow_dot(view, q, rad, BOLT_GLOW, 1 - 0.6 * k, 0.5)
            r = self.rng
            edges = [(r.uniform(0, c.w), -10), (r.uniform(0, c.w), c.h + 10), (-10, r.uniform(0, c.h)),
                     (c.w + 10, r.uniform(0, c.h))]
            draw_bolts(view, [b for e in edges for b in bolt_tree(r, q, e, 0.22, 1)], BOLT_GLOW, 1.0)
        else:
            if not getattr(self, "boomed", False):
                self.boomed = True
                self.boom = c.e
            flash(view, (255, 245, 230), 0.8 * (1 - ramp(c.e, self.boom, self.boom + 0.3)))
            left = 1 - ramp(c.e, 1.6, 2.6)                 # crackles left in the air
            if self.rng.random() < left:
                p = (self.rng.uniform(0, c.w), self.rng.uniform(0, c.h))
                draw_bolts(view, self._crackle(c, p, 3, (30, 90)), BOLT_GLOW, left)
        self._finish(view, c, 0.1 if c.e < 1.6 else 0.25)

    # 雷葬雷之宴: lightning runs along the ground, and bolts strike down one after another.
    def _init_ground(self) -> None:
        self.strikes = [[0.45 + 0.16 * i, None] for i in range(11)]

    def _ground(self, view: np.ndarray, c: Ctx) -> None:
        r = self.rng
        yg = c.h - 12
        front = ease_out(ramp(c.e, 0.1, 1.2)) * c.w * 0.65
        on = 1 - ramp(c.e, 2.3, 2.8)
        bolts = []
        if c.e > 0.05 and on > 0:
            bolts += bolt_tree(r, c.o, (c.o[0] + r.uniform(-20, 20), yg), 0.18, 1)
            for side in (-1, 1):
                end = (c.o[0] + side * front, yg + r.uniform(-10, 4))
                for _ in range(2):
                    bolts.append(make_bolt(r, (c.o[0], yg), end, 0.08, 6))
                self._spark(c, end, 150, (100, 400))
        strike = 0.0
        for s in self.strikes:
            t0 = s[0]
            if t0 < c.e < t0 + 0.12 and on > 0:
                if s[1] is None:
                    s[1] = float(np.clip(c.o[0] + r.uniform(-1, 1) * max(front, 60), 10, c.w - 10))
                bolts += bolt_tree(r, (s[1] + r.uniform(-60, 60), -10), (s[1], yg), 0.2, 2)
                strike = max(strike, 1 - (c.e - t0) / 0.12)
                self._spark(c, (s[1], yg), 600)
        draw_bolts(view, bolts, BOLT_GLOW, on)
        flash(view, (255, 240, 225), 0.3 * strike)
        self._finish(view, c, 0.1)


STYLES: dict[str, type[Style]] = {"fire": Fire, "water": Water, "wind": Wind, "earth": Earth, "lightning": Lightning}
ELEMENT_OF = {"火": "fire", "水": "water", "風": "wind", "土": "earth", "雷": "lightning"}
KEYWORDS = [                                              # first match in the jutsu name wins
    ("火龍炎彈", "fire", "dragons"), ("豪火球", "fire", "ball"), ("龍火", "fire", "stream"),
    ("灰積燒", "fire", "ash"), ("豪火滅", "fire", "spears"),
    ("水亂波", "water", "wave"), ("水牢", "water", "prison"), ("水陣壁", "water", "wall"), ("大瀑布", "water", "fall"),
    ("鐮鼬", "wind", "blades"), ("真空連波", "wind", "bullets"), ("真空波", "wind", "bullet"),
    ("突破", "wind", "gust"), ("風塵", "wind", "dust"),
    ("追牙", "earth", "fang"), ("土流壁", "earth", "wall"), ("黃泉沼", "earth", "swamp"), ("土龍彈", "earth", "dragon"),
    ("千鳥", "lightning", "chidori"), ("雷球", "lightning", "orb"), ("雷葬", "lightning", "ground"),
]


def style_for(name: str) -> tuple[str, str]:
    """(element, variant) for a jutsu name."""
    for key, element, variant in KEYWORDS:
        if key in name:
            return element, variant
    element = ELEMENT_OF.get(name[:1], "fire")
    return element, STYLES[element].VARIANTS[0]


# ---------------------------------------------------------------- the effect

class JutsuEffect:
    """The jutsu's own effect from the hands, with its name as a caption at the bottom (see the
    module doc)."""

    DURATION = 3.0
    POP_S = 0.25                    # the caption pops in from POP_SCALE over this time
    POP_SCALE = 1.3
    TITLE_PAD = 24

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.t0: float | None = None
        self._vignette: np.ndarray | None = None

    @property
    def active(self) -> bool:
        return self.t0 is not None

    def stop(self) -> None:
        self.t0 = None

    def start(self, name: str, now: float, anchor=None) -> None:
        """Play the effect of jutsu name from now; anchor: centre of the hands (view pixels) or None."""
        self.name = name
        self.element, self.variant = style_for(name)
        self.title = self._render_title(name, STYLES[self.element].TITLE)
        self.t0 = self._last = now
        self._anchor0 = None if anchor is None else np.float32(anchor)
        self.style: Style | None = None                    # built at the first draw (needs the view size)

    @staticmethod
    def _render_title(text: str, colors, size: int = 52, stroke: int = 4, pad: int = TITLE_PAD):
        """Fill (top -> bottom gradient) with a dark outline, plus a blurred glow."""
        top, bottom, edge, glow_c = (np.array(v, np.float32) for v in colors)
        font = load_font(size, True)
        l, t, r, b = font.getbbox(text, stroke_width=stroke)
        w, h = r - l + 2 * pad, b - t + 2 * pad
        masks = []
        for sw in (0, stroke):
            m = Image.new("L", (w, h), 0)
            ImageDraw.Draw(m).text((pad - l, pad - t), text, font=font, fill=255,
                                   stroke_width=sw, stroke_fill=255)
            masks.append(np.asarray(m, dtype=np.float32) / 255)
        fill, outline = masks
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        grad = top * (1 - yy) + bottom * yy
        body = edge * (1 - fill[..., None]) + grad * fill[..., None]
        glow = cv2.GaussianBlur(outline, (0, 0), 9)
        glow = np.clip(glow / max(glow.max(), 1e-6) * 1.4, 0, 1)
        return body.astype(np.uint8), outline, (glow[..., None] * glow_c).astype(np.uint8)

    def _darken(self, view: np.ndarray, a: float) -> None:
        """Darken the view by a * (0.3 in the centre .. 0.85 at the corners)."""
        h, w = view.shape[:2]
        if self._vignette is None or self._vignette.shape[:2] != (h, w):
            y, x = np.mgrid[0:h, 0:w].astype(np.float32)
            r = np.sqrt(((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2) / np.sqrt(2)
            v = 0.3 + 0.55 * np.clip(r * 1.3, 0, 1) ** 1.5
            self._vignette = (np.repeat(v[..., None], 3, axis=2) * 255).astype(np.uint8)
        shade = cv2.convertScaleAbs(self._vignette, alpha=a)           # 255 = fully dark
        view[:] = cv2.multiply(view, cv2.subtract(np.full_like(shade, 255), shade), scale=1 / 255)

    def draw(self, view: np.ndarray, now: float, anchor=None, bottom: int | None = None) -> None:
        """Draw this frame of the effect onto the camera view (in place); ends by itself.
        anchor: centre of the hands in view pixels this frame, or None.
        bottom: y of the caption's lower edge (default: 14 px above the bottom of the view)."""
        if self.t0 is None:
            return
        e = now - self.t0
        if e > self.DURATION:
            self.t0 = None
            return
        h, w = view.shape[:2]
        dt = min(max(now - self._last, 0.0), 0.1)
        self._last = now
        if self.style is None:
            o = self._anchor0 if self._anchor0 is not None else np.float32([w / 2, h * 0.62])
            self.style = STYLES[self.element](self.variant, self.rng, w, h, o)
            self._q = o.copy()
        elif (self.style.w, self.style.h) != (w, h):        # the view changed size (window resized, V)
            k = np.float32([w / self.style.w, h / self.style.h])
            self.style = STYLES[self.element](self.variant, self.rng, w, h, self.style.o * k)
            self._q = self._q * k
        if anchor is not None:                             # smooth the live anchor a little
            self._q = 0.5 * self._q + 0.5 * np.float32(anchor)
        st = self.style
        a = min(1.0, e / 0.2) * min(1.0, (self.DURATION - e) / 0.5)
        c = Ctx(e, dt, a, st.o, self._q, w, h)

        self._darken(view, min(a * st.DARK, 1.15))
        gain = [1 + (g - 1) * a for g in st.GRADE]
        view[:] = cv2.transform(view, np.diag(np.float32(gain)))
        st.draw(view, c)
        amp = st.shake(e)
        if amp > 0:
            dx, dy = self.rng.uniform(-amp, amp, 2)
            view[:] = cv2.warpAffine(view, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h),
                                     borderMode=cv2.BORDER_REFLECT)

        body, outline, glow = self.title                   # caption, centred on its lower edge
        th, tw = outline.shape
        pad = self.TITLE_PAD
        fit = min(1.0, w * 0.95 / max(tw - 2 * pad, 1))    # long names: smaller
        s = fit * (1 + (self.POP_SCALE - 1) * (1 - ease_out(e / self.POP_S)))
        size = (max(int(tw * s), 1), max(int(th * s), 1))
        if s != 1:
            body, outline, glow = (cv2.resize(m, size) for m in (body, outline, glow))
        bottom = h - 14 if bottom is None else bottom
        x, y = (w - size[0]) // 2, int(bottom - (th - pad) * s)
        blit(view, glow, None, x, y, a * (0.85 + 0.15 * math.sin(e * 9)))
        blit(view, body, outline, x, y, a)

        if e < 0.15:                                       # flash
            flash(view, st.FLASH, 0.85 * (1 - e / 0.15))
