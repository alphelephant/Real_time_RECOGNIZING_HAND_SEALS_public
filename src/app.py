# Real-time demo: webcam -> landmarks -> classifier -> tracker -> jutsu matcher -> on-screen output.
"""
Run from the repo root:

    python src/app.py                        # MediaPipe landmarks (works without a GPU)
    python src/app.py --tracker wilor        # WiLoR-mini landmarks (needs a GPU to be live)
    python src/app.py --kind cnn --model models/<file>.pt
    python src/app.py --tracker wilor --check    # load everything, print what was loaded, exit

Left: the camera (mirrored) with the skeleton; when a jutsu completes, its effect plays from the
hands (effects.py: one look per element and jutsu), with its name as a caption at the bottom.
Right: the top class and one bar per class, then the confirmed seals in Chinese (巳－辰－卯).
Seal colours in the sequence: white = part of a jutsu in progress, gray = broke the order,
gold = the jutsu just completed, red = completed but failed (below). The sequence clears
timeout_ms after the last seal is let go; the bar next to it (full layout: with the seconds, compact:
along the strip's top edge) shows the time left for the next seal: full while a seal is held,
draining once it is let go, green / yellow / red.

Jutsu score (normal mode, needs the verifier's rules): a completed jutsu gets the coaching score
of each of its seals, its best 300 ms while held (coach.JutsuJudge), and a speed score from its
time, all its seal times added up; together they make its score (coach.jutsu_score). The
verdict waits until the last seal has been held coach.SETTLE_MS (0.7 s from the start of its hold,
so it is not scored on the hands still coming into it), unless it is let go. At
coach.PASS_SCORE or more, the effect plays. If not yet, the verdict waits while the last seal is
held (up to coach.GRACE_MS after it was recognised), so it can be fixed; still below when it is let go or
the time is up: no effect, but 結印失敗 in the middle for 2 s. Either way the seal sequence (已結印)
shows the result for 5 s: each seal's score under it (compact: after it), and 成功 / 失敗 with the
score next to its label, its time at the right, 速度 2.4s (compact: 成功 88分 速度 2.4s at the
strip's right end) (JutsuResult).

--tracker picks the hand landmarks (mediapipe: perception.HandTracker, wilor:
perception_wilor.WiLoRTracker). --kind picks the classifier (classifier.CLASSIFIERS); the FSM
only sees its probabilities. Without --model, config/app.yaml gives the model for the pair.
The model must have been trained on the tracker's landmarks: a mismatch stops the demo
(--force runs it anyway).

Verifier (verify.py): the rules file for the tracker (config/app.yaml, or --rules; '' = off)
is checked for the top class. Under the top class: OK, or CHECK with the hint of the rule
furthest out of its range. It only shows hints; it does not change which seals the FSM confirms.

WiLoR takes ~70 ms a frame, slower than the camera, so the camera is then read on its own
thread that keeps only the newest frame (frames are skipped instead of piling up as lag).

Jutsu table: config/jutsu.yaml. FSM parameters: config/tracker.yaml.
Chinese text needs a CJK font: Microsoft JhengHei on Windows, a few common ones elsewhere, or --font.

V switches between the full layout (above) and a compact one: the camera view, with the three
most likely classes and the FPS in a small box at the top right, and the seal sequence in a black strip under it (the
verifier is off there). The window can be resized or made full screen without distorting the
picture: the compact layout fills it by cropping the camera view in the middle (at most a third
of it, as video calls do), the full layout gets black bars where the window's shape differs.

Keys: R reset everything, V full / compact layout, F full screen (on macOS use F, not the window's
green button: OpenCV cannot see that one, so the picture would not be fitted to the screen),
t / T (Shift) play the effect of the next / previous jutsu in the table (to look at them without
seals), C coaching mode, Q / ESC quit.

Coaching mode (C; coach.py, guide.py, explained in docs/coaching.md): a menu of the 12 seals;
pick one with 1 2 3 4 5 6 7 8 9 0 - = and get a 0-100 score, up to two things to fix, and,
while the score is below "good", the correct hand shape drawn on your hands as a see-through sketch
that loops from two open hands into the seal (left pale blue, right pale amber). M back to the menu, N / B next / previous seal, G guide on / off, C back to normal.
J in the menu: jutsu lessons (lesson.py; N / B choose, Enter start) - learn the seals in order,
then perform the whole jutsu and pass or fail on coach.py's score.
Jutsu are not matched in coaching mode otherwise. In the normal mode, finishing a jutsu also prints the
score of each of its seals in the terminal (and shows it on screen, see Jutsu score above).
"""
import argparse
import ctypes
import ctypes.util
import sys
import threading
import time
from collections import deque
from functools import lru_cache

import cv2
import numpy as np

import app_config
import coach
import guide
import verify
from classifier import CLASSIFIERS, load_classifier
from collect import GRAY, GREEN, ORANGE, YELLOW, open_camera, put
from config import SEAL_ZH, SEALS
from effects import JutsuEffect, blit, load_font, set_font, text_sprite
from jutsu import JutsuMatcher
from lesson import LEARN_SCORE, Lesson
from perception import draw_pose, make_tracker
from schema import HandPose, SealEvent
from tracker import SealTracker, TrackerConfig

WINDOW = "Seal Coach"
PANEL_W = 280
SEQ_H = 170             # bottom part of the panel: the seal sequence
DASH = "－"
MAX_TRAIL = 8           # seals shown in the sequence (2 lines of 4)
BAR_BG = (55, 55, 55)
BAR = (150, 150, 150)
SEAL_ON = (255, 255, 255)
SEAL_OFF = (120, 120, 120)
SEAL_DONE = (40, 200, 255)          # gold (BGR)
SEAL_FAIL = (70, 70, 255)           # red: a completed jutsu that failed, and failing scores
KEY_ESC = 27
STRIP_H = 36            # compact layout: the black seal strip under the camera view
TOP3_ROW = 22
SEAL_PX = 22            # compact layout: size of the seals in the strip
MAX_CUT = 1 / 4         # compact layout: at most this much of the camera view is cropped away

# ---------------------------------------------------------------- panel

def draw_verdict(canvas: np.ndarray, x0: int, y: int, verdict: tuple | None) -> None:
    """Two lines from LiveVerifier.verify(): OK / CHECK with the rule count, then the hint of
    the rule furthest out of its range. Nothing when there is nothing to check (no hands, or
    a class without rules such as no_seal / transition)."""
    if verdict is None or verdict[0] is None:
        return
    passed, detail = verdict
    n_ok = sum(d == 0 for _, d, _ in detail)
    color = GREEN if passed else ORANGE
    put(canvas, f"{'OK' if passed else 'CHECK'}  rules {n_ok}/{len(detail)}", (x0 + 12, y), 0.5, color, 1)
    worst = max(detail, key=lambda x: x[1])
    if worst[1] > 0:
        rule, _, above = worst
        put(canvas, verify.hint(rule.feature, above), (x0 + 12, y + 17), 0.42, ORANGE)


def draw_coach(canvas: np.ndarray, x0: int, y: int, result: coach.Score | None, target: str,
               best: float | None, hands: bool = False) -> None:
    """Coaching mode, under the top class: the seal practised and the best score so far, then
    the score, grade and what to fix."""
    head = f"練習 {SEAL_ZH[target]}" + (f"　最佳 {best:.0f}" if best is not None else "")
    bgr, a = text_sprite(head, 18, (230, 230, 230), True, 1)
    blit(canvas, bgr, a, x0 + 12, y - 16)
    y += 22
    if result is None:
        text = "hands not clear enough to score" if hands else "show your hands to get a score"
        put(canvas, text, (x0 + 12, y), 0.42, GRAY)
        return
    color = GREEN if result.total >= coach.GRADES[0][0] else ORANGE
    bgr, a = text_sprite(f"{result.total:.0f} 分　{coach.grade(result.total)}", 20, color, True, 1)
    blit(canvas, bgr, a, x0 + 12, y - 14)
    for i, text in enumerate(result.hints):
        put(canvas, text, (x0 + 12, y + 22 + 16 * i), 0.42, ORANGE)


def time_left(t_ms: int, trail: list[SealEvent], last_held_ms: int | None,
              timeout_ms: int) -> tuple[float, float] | None:
    """(share 0..1, seconds) left to make the next seal before the sequence starts over: full while
    the last seal is held, draining once it is let go. The same clock that clears trail and the
    matcher's sequence (timeout_ms after the last seal was let go). None without a sequence."""
    if not trail:
        return None
    held = max(trail[-1].confirm_ms, last_held_ms or 0)
    left = min(max(timeout_ms - (t_ms - held), 0), timeout_ms)
    return left / max(timeout_ms, 1), left / 1000


def countdown_color(share: float) -> tuple:
    return GREEN if share > 0.5 else (YELLOW if share > 0.25 else SEAL_FAIL)


def score_color(v: float | None) -> tuple:
    """Colour of a seal score: green = good, orange = passes, red = below coach.PASS_SCORE, gray = no score."""
    if v is None:
        return GRAY
    return GREEN if v >= coach.GRADES[0][0] else (ORANGE if v >= coach.PASS_SCORE else SEAL_FAIL)


def score_text(v: float | None) -> str:
    return "-" if v is None else str(round(v))


def verdict_text(result: coach.JutsuScore, short: bool = False) -> tuple[str, tuple]:
    """成功 / 失敗 and the jutsu's score (成功 88 分, short: 成功 88分), with its colour."""
    total = "" if result.total is None else (f" {result.total:.0f}分" if short else f" {result.total:.0f} 分")
    return ("成功" if result.passed else "失敗") + total, GREEN if result.passed else SEAL_FAIL


def time_text(result: coach.JutsuScore) -> str:
    """速度 2.4s: the jutsu's time, all its seal times added up. Only the time is shown; how much
    it took off the score (coach.speed_score) is not."""
    return f"速度 {result.seconds:.1f}s"


def draw_panel(canvas: np.ndarray, x0: int, classes: list[str], probs: np.ndarray | None, status: str,
               trail: list[SealEvent], n_active: int, done: bool,
               verdict: tuple | None = None, rules_on: bool = False,
               practice: tuple[str, coach.Score | None, float | None] | None = None,
               failed: bool = False, countdown: tuple[float, float] | None = None,
               result: coach.JutsuScore | None = None) -> None:
    """Right panel: top class (and the verifier's verdict when rules_on), one bar per class, then
    the seal sequence.
    classes: the classifier's classes, in the order of probs.
    n_active: the last n_active seals of trail are a jutsu in progress (white), the rest gray.
    done: trail is a completed jutsu (gold, or red when failed: its score was too low).
    practice: (seal, score, best) in coaching mode, shown instead of the verdict.
    countdown: time_left(), as a bar and seconds next to the sequence's label.
    result: the completed jutsu's score (its seals are trail, with done): each seal's score under
    it, 成功 / 失敗 with the jutsu's score next to the label and its time (速度 2.4s) at the right
    end of that line. The seals are drawn a little smaller then, so a 9-seal jutsu still fits in
    two lines."""
    h = canvas.shape[0]
    top_y = h - SEQ_H
    if probs is None:
        put(canvas, "no hands", (x0 + 12, 30), 0.75, GRAY, 2)
    else:
        top = int(np.argmax(probs))
        bad = rules_on and verdict is not None and verdict[0] is False
        if practice is not None:
            bad = practice[1] is not None and bool(practice[1].hints)
        color = ORANGE if bad else GREEN
        put(canvas, f"{classes[top]} {probs[top]:.0%}", (x0 + 12, 30), 0.75, color, 2)
    if practice is not None:
        draw_coach(canvas, x0, 56, practice[1], practice[0], practice[2], probs is not None)
    elif rules_on:
        draw_verdict(canvas, x0, 52, verdict)

    y_bars = 130 if practice is not None else (78 if rules_on else 44)
    row_h = max(8, min(16, (top_y - y_bars - 6) // len(classes)))
    bar_x0, bar_x1 = x0 + 82, x0 + PANEL_W - 40
    for i, name in enumerate(classes):
        y = y_bars + i * row_h
        p = 0.0 if probs is None else float(probs[i])
        is_top = probs is not None and i == int(np.argmax(probs))
        color = GREEN if is_top else BAR
        put(canvas, name, (x0 + 12, y + row_h - 4), 0.36, (230, 230, 230) if probs is not None else GRAY)
        cv2.rectangle(canvas, (bar_x0, y + 2), (bar_x1, y + row_h - 2), BAR_BG, -1)
        if p > 0:
            cv2.rectangle(canvas, (bar_x0, y + 2), (bar_x0 + int((bar_x1 - bar_x0) * p), y + row_h - 2), color, -1)
        put(canvas, f"{p:4.0%}", (bar_x1 + 4, y + row_h - 4), 0.34, color if is_top else GRAY)

    cv2.line(canvas, (x0 + 8, top_y), (x0 + PANEL_W - 8, top_y), (90, 90, 90), 1)
    lab_bgr, lab_a = text_sprite("已結印", 16, (170, 170, 170), False, 1)
    blit(canvas, lab_bgr, lab_a, x0 + 12, top_y + 8)
    if countdown is not None:                             # time left for the next seal
        share, secs = countdown
        color = countdown_color(share)
        bx0, bx1, yb = x0 + 22 + lab_a.shape[1], x0 + PANEL_W - 44, top_y + 8 + lab_a.shape[0] // 2
        cv2.rectangle(canvas, (bx0, yb - 3), (bx1, yb + 3), BAR_BG, -1)
        cv2.rectangle(canvas, (bx0, yb - 3), (bx0 + int((bx1 - bx0) * share), yb + 3), color, -1)
        put(canvas, f"{secs:.1f}s", (bx1 + 6, yb + 5), 0.4, color)
    scores = None if result is None else result.seals
    if result is not None:                                # 成功 / 失敗 and the score; the time at the right
        text, color = verdict_text(result)
        bgr, a = text_sprite(text, 16, color, True, 1)
        blit(canvas, bgr, a, x0 + 22 + lab_a.shape[1], top_y + 8)
        tb, ta = text_sprite(time_text(result), 14, (200, 200, 200), False, 0)   # no outline: 速 stays clear
        blit(canvas, tb, ta, x0 + PANEL_W - 10 - ta.shape[1], top_y + 8 + a.shape[0] - ta.shape[0])

    # Sequence: tokens "巳", "－辰", ... wrapped greedily (a wrapped token drops its dash).
    # With scores, each score goes under its seal (the seal is the token's last character).
    size, line_h = (26, 46) if scores is not None else (30, 44)
    x_l, x_r, y = x0 + 12, x0 + PANEL_W - 10, top_y + 34
    x = x_l
    first_active = len(trail) - n_active
    for k, ev in enumerate(trail):
        color = (SEAL_FAIL if failed else SEAL_DONE) if done else (SEAL_ON if k >= first_active else SEAL_OFF)
        tok = (DASH if k else "") + SEAL_ZH[ev.seal]
        bgr, a = text_sprite(tok, size, color)
        if x + a.shape[1] > x_r and x > x_l:
            x, y = x_l, y + line_h
            bgr, a = text_sprite(SEAL_ZH[ev.seal], size, color)
        blit(canvas, bgr, a, x, y)
        if scores is not None:
            v = scores[k]
            char_w = text_sprite(SEAL_ZH[ev.seal], size, color)[1].shape[1]
            sb, sa = text_sprite(score_text(v), 14, score_color(v), True, 1)
            blit(canvas, sb, sa, x + a.shape[1] - char_w + (char_w - sa.shape[1]) // 2, y + a.shape[0] + 3)
        x += a.shape[1]

    put(canvas, status, (x0 + 12, h - 10), 0.36, YELLOW)


# ---------------------------------------------------------------- compact layout (V)

def shade_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, dark: float = 0.55) -> None:
    """Darken a rectangle: a translucent box behind overlay text."""
    roi = img[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
    roi[:] = cv2.convertScaleAbs(roi, alpha=1 - dark)


def draw_top3(view: np.ndarray, classes: list[str], probs: np.ndarray | None, status: str = "") -> None:
    """Compact layout: a small translucent box at the top right with the three most likely classes
    (seals by their Chinese name) and, under them, the status line (FPS ...)."""
    w = view.shape[1]
    bw = 180
    if status:
        (tw, _), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        bw = max(bw, tw + 16)
    x0, y0 = w - bw - 8, 8
    rows = 1 if probs is None else 3
    shade_rect(view, x0, y0, x0 + bw, y0 + rows * TOP3_ROW + 8 + (16 if status else 0))
    if probs is None:
        put(view, "no hands", (x0 + 8, y0 + 20), 0.45, GRAY, 1)
    else:
        bar_x0, bar_x1 = x0 + 74, x0 + bw - 40
        for k, i in enumerate(np.argsort(probs)[::-1][:3]):
            y = y0 + 4 + k * TOP3_ROW
            color = GREEN if k == 0 else (225, 225, 225)
            name = SEAL_ZH.get(classes[i])
            if name:
                bgr, a = text_sprite(name, 18, color, True, 2)
                blit(view, bgr, a, x0 + 8, y)
            else:                                         # no_seal, transition, ...
                put(view, classes[i], (x0 + 8, y + 15), 0.38, color, 1)
            p = float(probs[i])
            cv2.rectangle(view, (bar_x0, y + 8), (bar_x1, y + 14), BAR_BG, -1)
            cv2.rectangle(view, (bar_x0, y + 8), (bar_x0 + int((bar_x1 - bar_x0) * p), y + 14), color, -1)
            put(view, f"{p:4.0%}", (bar_x1 + 4, y + 15), 0.35, color, 1)
    if status:
        put(view, status, (x0 + 8, y0 + rows * TOP3_ROW + 18), 0.35, YELLOW, 1)


def draw_strip(strip: np.ndarray, trail: list[SealEvent], n_active: int, done: bool, failed: bool = False,
               countdown: tuple[float, float] | None = None,
               result: coach.JutsuScore | None = None) -> None:
    """Compact layout: the seal sequence (colours as in the panel) in one line on strip, the black
    block under the camera view (STRIP_H high). Seals that do not fit drop off the front.
    countdown (time_left()): a thin bar along the strip's top edge.
    result (as in draw_panel): each seal followed by its score, smaller until all of them fit,
    and 成功 / 失敗 with the jutsu's score and time at the right end."""
    h, w = strip.shape[:2]
    if countdown is not None:
        cv2.rectangle(strip, (0, 0), (int(w * countdown[0]), 2), countdown_color(countdown[0]), -1)
    lab_bgr, lab_a = text_sprite("已結印", 13, (150, 150, 150), False, 1)
    blit(strip, lab_bgr, lab_a, 8, (h - lab_a.shape[0]) // 2)
    x_l = 16 + lab_a.shape[1]
    x_r = w - 10
    if result is not None:
        _strip_result(strip, trail, result, failed, x_l)
    else:
        first_active = len(trail) - n_active
        toks = []
        for k, ev in enumerate(trail):
            color = (SEAL_FAIL if failed else SEAL_DONE) if done else (SEAL_ON if k >= first_active else SEAL_OFF)
            toks.append(((DASH if k else "") + SEAL_ZH[ev.seal], SEAL_ZH[ev.seal], color))
        while toks and x_l + sum(text_sprite(t, SEAL_PX, c)[1].shape[1] for t, _, c in toks) > x_r:
            toks = toks[1:]
        x = x_l
        for j, (tok, bare, color) in enumerate(toks):
            bgr, a = text_sprite(tok if j else bare, SEAL_PX, color)
            blit(strip, bgr, a, x, (h - a.shape[0]) // 2)
            x += a.shape[1]


def _strip_result(strip: np.ndarray, trail: list[SealEvent], result: coach.JutsuScore, failed: bool,
                  x_l: int) -> None:
    """draw_strip's completed jutsu: 巳96 辰81 ... (no dashes, so it fits) from x_l, the score after
    each seal on the same baseline, and 成功 88分 速度 2.4s at the right end. When the seals do not
    fit that way, the time goes under 成功 88分 instead: 9 seals fit in the narrowest view."""
    h, w = strip.shape[:2]
    color = SEAL_FAIL if failed else SEAL_DONE

    def fit(x_r):
        """The seals at the largest size that fits up to x_r: (items, width, gap)."""
        for size in (SEAL_PX, 18, 15, 13, 12, 11):
            gap = max(4, size // 3)                       # between one seal's score and the next seal
            items = [(text_sprite(SEAL_ZH[ev.seal], size, color),
                      text_sprite(score_text(v), max(11, size * 3 // 5), score_color(v), True, 1))
                     for ev, v in zip(trail, result.seals)]
            width = sum(g[1].shape[1] + 2 + n[1].shape[1] + gap for g, n in items) - gap
            if x_l + width <= x_r:
                break
        return items, width, gap

    text, vcolor = verdict_text(result, short=True)
    vb, va = text_sprite(text, 14, vcolor, True, 1)
    tb, ta = text_sprite(time_text(result), 14, (200, 200, 200), False, 0)
    x_r = w - 10 - va.shape[1] - 6 - ta.shape[1] - 8                  # time after the verdict
    items, width, gap = fit(x_r)
    if x_l + width <= x_r:
        blit(strip, vb, va, x_r + 8, (h - va.shape[0]) // 2)
        blit(strip, tb, ta, w - 10 - ta.shape[1], (h - ta.shape[0]) // 2)
    else:                                                             # time under the verdict
        tb, ta = text_sprite(time_text(result), 12, (200, 200, 200), False, 0)
        x_r = w - 10 - max(va.shape[1], ta.shape[1]) - 8
        items, width, gap = fit(x_r)
        top = max(0, (h - va.shape[0] - ta.shape[0]) // 2)
        blit(strip, vb, va, w - 10 - va.shape[1], top)
        blit(strip, tb, ta, w - 10 - ta.shape[1], min(h - ta.shape[0], top + va.shape[0]))
    while items and x_l + width > x_r:                    # still too long: drop seals off the front
        g, n = items.pop(0)
        width -= g[1].shape[1] + 2 + n[1].shape[1] + gap
    x = x_l
    for (gb, ga), (nb, na) in items:
        top = (h - ga.shape[0]) // 2
        blit(strip, gb, ga, x, top)
        x += ga.shape[1] + 2
        blit(strip, nb, na, x, top + ga.shape[0] - na.shape[0])
        x += na.shape[1] + gap


def draw_menu(view: np.ndarray, mode: coach.CoachMode) -> None:
    """Coaching mode, before a seal is chosen: the seals with the key that picks each."""
    h, w = view.shape[:2]
    shade_rect(view, 0, 0, w, h, 0.65)
    bgr, a = text_sprite("Coaching　按鍵選擇要練習的印", 26, (255, 255, 255), True, 2)
    blit(view, bgr, a, (w - a.shape[1]) // 2, h // 2 - 150)
    cell_w, cell_h = 150, 56
    for i, seal in enumerate(mode.seals):
        x = (w - 4 * cell_w) // 2 + (i % 4) * cell_w
        y = h // 2 - 90 + (i // 4) * cell_h
        ok = seal in mode.available
        cv2.rectangle(view, (x + 6, y), (x + cell_w - 6, y + cell_h - 10), (200, 200, 200) if ok else GRAY, 1)
        put(view, coach.MENU_KEYS[i], (x + 16, y + 30), 0.7, YELLOW if ok else GRAY, 2)
        bgr, a = text_sprite(SEAL_ZH[seal], 28, (255, 255, 255) if ok else (110, 110, 110), True, 2)
        blit(view, bgr, a, x + 46, y + 8)
        put(view, seal, (x + 84, y + 29), 0.4, (220, 220, 220) if ok else GRAY)
    bgr, a = text_sprite("J 術式教學　M 回選單　N／B 換印　G 手型引導　C 離開", 18, (210, 210, 210), True, 1)
    blit(view, bgr, a, (w - a.shape[1]) // 2, h // 2 + 95)


def draw_jutsu_menu(view: np.ndarray, mode: coach.CoachMode, table: dict[str, list[str]]) -> None:
    """Coaching mode, the jutsu to learn: two columns of names, the highlighted one's seals below."""
    h, w = view.shape[:2]
    shade_rect(view, 0, 0, w, h, 0.75)
    bgr, a = text_sprite("術式教學　N／B 選擇　Enter 開始　J 單印練習", 18, (255, 255, 255), True, 2)
    blit(view, bgr, a, (w - a.shape[1]) // 2, 12)
    rows = (len(mode.jutsus) + 1) // 2
    row_h = min(32, (h - 110) // max(rows, 1))
    for i, name in enumerate(mode.jutsus):
        x, y = 20 + (i // rows) * (w // 2), 48 + (i % rows) * row_h
        here = i == mode.cursor
        if here:
            cv2.rectangle(view, (x - 8, y - 2), (x + w // 2 - 32, y + row_h - 4), (90, 90, 90), -1)
        bgr, a = text_sprite(name, 18, YELLOW if here else (220, 220, 220), here, 1)
        blit(view, bgr, a, x, y + 2)
    order = DASH.join(SEAL_ZH[s] for s in table[mode.jutsus[mode.cursor]])
    bgr, a = text_sprite(order, 26, (255, 255, 255), True, 2)
    blit(view, bgr, a, (w - a.shape[1]) // 2, h - 48)


def draw_lesson(view: np.ndarray, lesson: Lesson, keys: bool = True) -> None:
    """A lesson over the camera view: the jutsu and its seals in order at the top (learn: the
    current one boxed, scores under the learned ones; test: the confirmed ones lit; result: every
    seal's score, 通過 / 不通過 with the jutsu's score, and how it was made up of the seals' average
    and the speed), and what the keys do at the bottom."""
    h, w = view.shape[:2]
    n = len(lesson.seals)
    cell = min(56, (w - 20) // n)
    shade_rect(view, 0, 0, w, 100, 0.55)
    part = {"learn": f"跟著做　{min(lesson.step + 1, n)}／{n}", "ready": "順序學完了", "test": "測驗：從頭結一次",
            "result": "測驗結果"}[lesson.phase]
    bgr, a = text_sprite(f"{lesson.name}　{part}", 18, (255, 255, 255), True, 1)
    blit(view, bgr, a, (w - a.shape[1]) // 2, 6)
    for i, seal in enumerate(lesson.seals):
        x = (w - cell * n) // 2 + i * cell
        color, value = (150, 150, 150), None
        if lesson.phase in ("learn", "ready"):
            if i < lesson.step:
                value = lesson.learned[i]
                color = GREEN if value is not None else (110, 110, 110)
            elif i == lesson.step:
                color = YELLOW
                cv2.rectangle(view, (x + 3, 32), (x + cell - 3, 74), YELLOW, 2)
        elif lesson.phase == "test":
            color = SEAL_DONE if i < lesson.confirmed() else (235, 235, 235)
        else:
            value = lesson.scores[i]
            color = SEAL_DONE if lesson.passed else SEAL_FAIL
        bgr, a = text_sprite(SEAL_ZH[seal], min(30, cell - 8), color, True, 2)
        blit(view, bgr, a, x + (cell - a.shape[1]) // 2, 38)
        if value is not None:
            bgr, a = text_sprite(score_text(value), 14, score_color(value), True, 1)
            blit(view, bgr, a, x + (cell - a.shape[1]) // 2, 78)
    if lesson.phase == "result":
        text, color = verdict_text(lesson.result)
        text = text.replace("成功", "通過").replace("失敗", "不通過")
        bgr, a = text_sprite(text, 40, color, True, 3)
        blit(view, bgr, a, (w - a.shape[1]) // 2, 112)
        pose = "" if lesson.result.pose is None else f"姿勢 {lesson.result.pose:.0f}　"
        bgr, b = text_sprite(pose + time_text(lesson.result), 18, (235, 235, 235), True, 2)
        blit(view, bgr, b, (w - b.shape[1]) // 2, 112 + a.shape[0] + 6)
    if keys:
        help_text = {"learn": f"維持 {LEARN_SCORE} 分換下一印　N 跳過　B 上一印　R 重來　M 選單",
                     "ready": "Enter 開始測驗　L 再學一次　M 選單",
                     "test": "R 重來　L 回去學順序　M 選單",
                     "result": "Enter／R 重來　L 回去學順序　M 選單"}[lesson.phase]
        bgr, a = text_sprite(help_text, 16, (235, 235, 235), True, 2)
        blit(view, bgr, a, (w - a.shape[1]) // 2, h - a.shape[0] - 8)


# ---------------------------------------------------------------- jutsu result

class JutsuResult:
    """The last completed jutsu's result, for SHOW_S. Its score is shown in the seal sequence
    (已結印: draw_panel / draw_strip with result): each seal's score, 成功 / 失敗, the jutsu's
    score and time.
    Failed (coach.JutsuJudge): no effect plays; 結印失敗 in the middle of the camera view for
    TITLE_S instead. A jutsu none of whose seals could be scored (e.g. no rules file) passes and
    shows no scores.
    """

    SHOW_S = 5.0                # longer than the effect: time to read the scores
    TITLE_S = 2.0
    TITLE = "結印失敗"
    TITLE_Y = 0.28              # the title's centre, as a share of the view's height: above the hands

    def __init__(self):
        self.t0: float | None = None
        self.passed = True

    def start(self, jutsu: str, events: list[SealEvent], score: coach.JutsuScore, now: float) -> None:
        self.jutsu, self.events, self.score, self.passed, self.t0 = jutsu, events, score, score.passed, now

    def stop(self) -> None:
        self.t0 = None

    def active(self, now: float) -> bool:
        return self.t0 is not None and now - self.t0 <= self.SHOW_S

    def shown(self, now: float) -> coach.JutsuScore | None:
        """The score for the seal sequence while the result shows; None when no seal was scored."""
        if self.active(now) and self.score.total is not None:
            return self.score
        return None

    def draw(self, view: np.ndarray, now: float) -> None:
        """結印失敗 in the middle of the (mirrored) camera view, in place, for TITLE_S after a failed jutsu."""
        if not self.active(now) or self.passed or now - self.t0 >= self.TITLE_S:
            return
        e = now - self.t0
        h, w = view.shape[:2]
        bgr, a = text_sprite(self.TITLE, 56, SEAL_FAIL, True, 2)
        blit(view, bgr, a, (w - a.shape[1]) // 2, int(h * self.TITLE_Y - a.shape[0] / 2),
             min(1.0, e / 0.15) * min(1.0, (self.TITLE_S - e) / 0.4))


# ---------------------------------------------------------------- camera

class LatestFrame:
    """Reads a camera on a background thread; read() returns the newest frame not returned yet
    (waiting for one if needed) and its capture time (time.monotonic())."""

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self.frame, self.t, self.n, self.last_n = None, 0.0, 0, 0
        self.cond = threading.Condition()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.cond:
                    self.frame, self.t, self.n = frame, time.monotonic(), self.n + 1
                    self.cond.notify_all()

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        with self.cond:
            if not self.cond.wait_for(lambda: self.n != self.last_n, timeout=1.0):
                return False, None, 0.0
            self.last_n = self.n
            return True, self.frame, self.t

    def release(self):
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()


class DirectFrame:
    """The camera read in the main loop (as before); same read() as LatestFrame."""

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        ok, frame = self.cap.read()
        return ok, frame, time.monotonic()

    def release(self):
        self.cap.release()


def fill_crop(cam_w: int, cam_h: int, extra_h: int, win: tuple[int, int] | None) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the camera view to show so that it, with a block extra_h high under it,
    has the window's shape and fills it: a centred crop, as video calls do. At most MAX_CUT of
    the width or height is cut; beyond that letterbox() adds bars. win None: the whole view."""
    if not win:
        return 0, 0, cam_w, cam_h
    ratio = win[0] / win[1]
    ch = cam_w / ratio - extra_h
    if ch <= cam_h:                                       # window wider: cut top and bottom
        ch = int(round(max(ch, cam_h * (1 - MAX_CUT))))
        y0 = (cam_h - ch) // 2
        return 0, y0, cam_w, y0 + ch
    cw = int(round(max((cam_h + extra_h) * ratio, cam_w * (1 - MAX_CUT))))   # window taller: cut the sides
    x0 = (cam_w - cw) // 2
    return x0, 0, x0 + cw, cam_h


def letterbox(canvas: np.ndarray, win: tuple[int, int] | None) -> np.ndarray:
    """Pad canvas with black bars (sides or top and bottom) to the window's aspect ratio, so the
    window (WINDOW_NORMAL stretches the image to fill it) scales it without distorting it.
    win: the window's image area (width, height), or None to leave the canvas as it is."""
    if not win or win[0] <= 0 or win[1] <= 0:
        return canvas
    h, w = canvas.shape[:2]
    if w * win[1] < win[0] * h:                           # window wider: bars left and right
        pad = int(round(h * win[0] / win[1])) - w
        return cv2.copyMakeBorder(canvas, 0, 0, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT, value=0)
    pad = int(round(w * win[1] / win[0])) - h
    if pad <= 0:
        return canvas
    return cv2.copyMakeBorder(canvas, pad // 2, pad - pad // 2, 0, 0, cv2.BORDER_CONSTANT, value=0)


@lru_cache(maxsize=1)
def screen_size() -> tuple[int, int] | None:
    """macOS: the main display's size in points (CoreGraphics, through ctypes); None elsewhere or
    if it cannot be read."""
    if sys.platform != "darwin":
        return None
    try:
        cg = ctypes.CDLL(ctypes.util.find_library("CoreGraphics"))

        class Point(ctypes.Structure):
            _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]

        class Rect(ctypes.Structure):
            _fields_ = [("origin", Point), ("size", Point)]

        cg.CGMainDisplayID.restype = ctypes.c_uint32
        cg.CGDisplayBounds.restype, cg.CGDisplayBounds.argtypes = Rect, [ctypes.c_uint32]
        size = cg.CGDisplayBounds(cg.CGMainDisplayID()).size
    except (OSError, AttributeError, TypeError):
        return None
    return (int(size.x), int(size.y)) if size.x > 0 and size.y > 0 else None


def is_fullscreen() -> bool:
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
    except cv2.error:
        return False


def window_size() -> tuple[int, int] | None:
    """The window's image area (width, height), or None if it cannot be read.
    macOS: OpenCV reports the size of the last image shown, not the window's, so the layout would
    keep the shape it had (black bars that never go away, grey where the window is larger).
    There, full screen (F) gives the display's size, and a window None (the window keeps the
    picture's shape by itself)."""
    if sys.platform == "darwin":
        return screen_size() if is_fullscreen() else None
    try:
        _, _, w, h = cv2.getWindowImageRect(WINDOW)
    except cv2.error:
        return None
    return (w, h) if w > 0 and h > 0 else None


def toggle_fullscreen() -> None:
    """F: full screen on / off (OpenCV's own, so window_size() knows about it; on macOS the
    window's green button is not seen by OpenCV)."""
    mode = cv2.WINDOW_NORMAL if is_fullscreen() else cv2.WINDOW_FULLSCREEN
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, mode)


def hands_center(pose: HandPose, size: tuple[int, int]) -> tuple[float, float] | None:
    """Mean of all landmarks of the hands seen, in pixels of the mirrored view (None: no hands)."""
    pts = [lm[:, :2] for lm in (pose.left, pose.right) if lm is not None]
    if not pts:
        return None
    x, y = np.concatenate(pts).mean(axis=0)
    return (1 - float(x)) * size[0], float(y) * size[1]


def in_crop(point: tuple[float, float] | None, crop: tuple[int, int, int, int]) -> tuple[float, float] | None:
    """point (view pixels) in the pixels of the crop (x0, y0, x1, y1) of the view, kept inside it:
    hands in the cropped-away part start the effect from the edge that is shown."""
    if point is None:
        return None
    x0, y0, x1, y1 = crop
    return (min(max(point[0] - x0, 0.0), x1 - x0 - 1.0), min(max(point[1] - y0, 0.0), y1 - y0 - 1.0))


def hands_px(pose: HandPose, size: tuple[int, int]) -> np.ndarray:
    """(2, 21, 3) hands in pixels for verify.LiveVerifier (slot 0 = left, 1 = right, NaN = missing)."""
    unit = np.array([size[0], size[1], size[0]], dtype=np.float64)
    return np.stack([np.full((21, 3), np.nan) if lm is None else lm * unit for lm in (pose.left, pose.right)])


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Real-time hand seal -> jutsu demo")
    ap.add_argument("--tracker", default="mediapipe", choices=app_config.TRACKERS,
                    help="hand landmarks: MediaPipe or WiLoR-mini")
    ap.add_argument("--kind", default="cnn", choices=list(CLASSIFIERS), help="classifier type (classifier.py)")
    ap.add_argument("--model", default=None, help="model file for --kind (default: config/app.yaml)")
    ap.add_argument("--force", action="store_true",
                    help="run even if the model was trained on other landmarks than --tracker gives")
    ap.add_argument("--rules", default=None,
                    help="verifier rules file (default: config/app.yaml; '' = verifier off)")
    ap.add_argument("--check", action="store_true", help="load the tracker, model and rules, then exit")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--font", default=None, help="CJK font file (default: Microsoft JhengHei on Windows)")
    args = ap.parse_args()
    set_font(args.font)
    load_font(16, True)                                   # fail early if there is no CJK font
    cfg = app_config.load_app_config()
    model_path = args.model or app_config.default_model(cfg, args.tracker, args.kind)
    clf = load_classifier(args.kind, model_path)
    warning = app_config.check_model_landmarks(clf.landmarks, args.tracker, args.force)
    if warning:
        print(warning)
    rules_path = app_config.default_rules(cfg, args.tracker) if args.rules is None else (args.rules or None)
    rules_path, note = app_config.pick_rules(rules_path, args.tracker)
    if note:
        print(note)
    window = coach.VERIFIER_WINDOW_MS                     # config/score.yaml
    checker = verify.LiveVerifier(verify.load_specs(rules_path), window) if rules_path else None
    rules_on = checker is not None
    print(f"tracker {args.tracker}, {args.kind} model {app_config.shown(model_path)} ({clf.landmarks} landmarks), "
          f"rules {app_config.shown(rules_path)}, score settings {app_config.shown(coach.SCORE_CONFIG)}")

    tracker = make_tracker(args.tracker)
    if args.check:                                        # one blank frame through the tracker and model
        pose = tracker.detect(np.zeros((args.height, args.width, 3), np.uint8), 0)
        clf.predict_proba(pose, (args.width, args.height))
        tracker.close()
        print("check OK")
        return
    seals = SealTracker(TrackerConfig.from_yaml(), classes=clf.classes)
    matcher = JutsuMatcher.from_yaml()
    for jutsu, need in matcher.table.items():
        missing = sorted(set(need) - set(clf.classes))
        if missing:
            print(f"warning: {jutsu} can never fire, the model has no class {missing}")
    # Coaching: its own reading of the rules (checker above belongs to the normal mode's verdict).
    placer = former = None                                # placement and hand shape ranges, if made
    if checker is not None and coach.placement_path(rules_path).exists():
        placer = verify.LiveVerifier(verify.load_specs(coach.placement_path(rules_path)), window)
    if checker is not None and coach.shape_path(rules_path).exists():
        former = verify.LiveVerifier(verify.load_specs(coach.shape_path(rules_path)), window)
    history = coach.ScoreHistory()
    judge = coach.JutsuJudge(history)                     # a completed jutsu waiting for its verdict
    shaper = guide.Guide() if guide.REFERENCE_PATH.exists() else None
    motion = guide.GuideMotion()          # the guide as a loop: open hands closing into the seal
    guide_on = True
    mode = coach.CoachMode(SEALS, [c for c in clf.classes if checker is not None and c in checker.specs],
                           matcher.table)
    lesson: Lesson | None = None                          # the jutsu being learned in coaching mode
    lesson_tracker = SealTracker(TrackerConfig.from_yaml(), classes=clf.classes)
    best: dict[str, float] = {}
    effect = JutsuEffect()
    outcome = JutsuResult()                               # score of the last jutsu; failed = no effect
    trail: list[SealEvent] = []
    done: list[SealEvent] = []                            # the completed jutsu, shown while its result is
    demo = list(matcher.table)                            # t / T: next / previous effect
    demo_i = -1
    preview = False                                       # the effect playing came from t / T
    compact = False                                       # V: camera only, top 3 + seal strip

    cam = open_camera(args.camera, args.width, args.height)
    cap = LatestFrame(cam) if args.tracker == "wilor" else DirectFrame(cam)
    t_start = time.monotonic()
    frame_times = deque(maxlen=30)
    infer_ms = deque(maxlen=30)
    hands_ms = deque(maxlen=30)
    lag_ms = deque(maxlen=30)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame, t_cap = cap.read()
            if not ok:
                continue
            t = int((t_cap - t_start) * 1000)
            frame_times.append(t)
            size = (frame.shape[1], frame.shape[0])
            t0 = time.perf_counter()
            pose = tracker.detect(frame, t)
            hands_ms.append((time.perf_counter() - t0) * 1000)
            win = window_size()
            # compact: the part of the camera view that fills the window; effects are drawn on it
            crop = fill_crop(size[0], size[1], STRIP_H, win) if compact else (0, 0, size[0], size[1])
            anchor = in_crop(hands_center(pose, size), crop)
            now = time.monotonic()
            t0 = time.perf_counter()
            probs = clf.predict_proba(pose, size)
            if probs is not None:
                infer_ms.append((time.perf_counter() - t0) * 1000)
            verdict = None                                # hints only: the FSM below never sees it
            score = None
            if checker is not None:
                if pose.num_hands:
                    checker.push(hands_px(pose, size), t)
                    for extra in (placer, former):
                        if extra is not None:
                            extra.push(hands_px(pose, size), t)
                top = None if probs is None else clf.classes[int(np.argmax(probs))]
                if rules_on and not mode.active and top is not None:
                    verdict = checker.verify(top)
                # score: the seal practised, or (normal mode) the top class, for the jutsu summary
                seal = top
                if mode.active and (lesson is None or lesson.phase != "test"):
                    seal = mode.seal if lesson is None else lesson.target
                if probs is not None and seal in SEALS and seal in clf.classes:
                    place, form = [None if v is None else (v.verify(seal)[1], v.values(seal))
                                   for v in (placer, former)]
                    score = coach.score(checker.verify(seal)[1], checker.values(seal),
                                        probs[clf.classes.index(seal)], place, form)
                    if score is not None:
                        history.push(t, seal, score.total)
            if mode.seal is not None and score is not None:
                # held for a moment, not one lucky frame: the same window as a seal's score in a jutsu
                recent = history.of(mode.seal, t - coach.BEST_WINDOW_MS, t)
                best[mode.seal] = max(best.get(mode.seal, 0.0), recent)
            if lesson is not None:
                if lesson.update(t, probs) == "passed":
                    effect.start(lesson.name, now, anchor)

            # FSM. The timeout counts from the last frame the last seal was held (previous frame).
            matcher.keep_alive(seals.last_held_ms)
            matcher.expire(t)
            if trail and t - max(trail[-1].confirm_ms, seals.last_held_ms or 0) > matcher.timeout_ms:
                trail = []
            ev = None if mode.active else seals.update(probs, t)     # no jutsu while coaching
            verdicts = []
            if ev is not None:
                if judge.pending is not None:             # moved on to a new seal: decide the last jutsu now
                    verdicts.append(judge.update(t, seals.last_held_ms, force=True))
                result = matcher.push(ev)
                if not matcher.ignored_repeat:
                    trail = (trail + [ev])[-MAX_TRAIL:]
                if result is not None:
                    trail = []
                    judge.start(result)                   # verdict below, or while its last seal is held
            verdicts.append(judge.update(t, seals.last_held_ms))
            for decided in filter(None, verdicts):
                result, jscore = decided
                done, scores = result.events, jscore.seals
                outcome.start(result.jutsu, done, jscore, now)
                if jscore.passed:
                    effect.start(result.jutsu, now, anchor)
                else:
                    effect.stop()                         # also a preview still playing
                preview = False
                zh = DASH.join(SEAL_ZH[e.seal] for e in done)
                each = " ".join(f"{SEAL_ZH[e.seal]}{'-' if v is None else round(v)}" for e, v in zip(done, scores))
                note = coach.summary([SEAL_ZH[e.seal] for e in done], scores) if checker is not None else ""
                if jscore.total is not None:
                    note += f"  總分 {jscore.total:.0f}"
                wait = t - done[-1].confirm_ms
                print(f"{result.jutsu}  {zh}  {jscore.seconds:.2f} s  {each}  {note}"
                      + (f"  (+{wait} ms)" if wait else "") + ("" if jscore.passed else f"  {JutsuResult.TITLE}"))

            view = cv2.flip(frame, 1)             # mirror for display only, like collect.py
            draw_pose(view, pose, mirrored=True)
            guided = mode.seal if lesson is None else lesson.target      # not in a test
            enough = coach.GRADES[0][0] if lesson is None else LEARN_SCORE
            if (shaper is not None and guide_on and guided is not None
                    and (score is None or score.total < enough)):
                shape = shaper.place(guided, pose, size)
                if shape is not None:
                    hands, fade = motion.frame(shape, t, guided)
                    guide.draw_guide(view, hands, alpha=fade, through=guide.hidden(guided), through_alpha=motion.k)
            h, w = view.shape[:2]
            x0, y0, x1, y1 = crop
            # Crop first, then the effect: drawn on the whole frame, the parts along its bottom
            # (sea of fire, splashes, swamp, ...) fell in the cropped-away rows, under the seal strip.
            view = np.ascontiguousarray(view[y0:y1, x0:x1])
            effect.draw(view, now, anchor)
            outcome.draw(view, now)                       # 結印失敗 after a failed jutsu
            if lesson is not None:
                draw_lesson(view, lesson, keys=not effect.active)
            elif mode.active and mode.seal is None:
                if mode.tab == "jutsu":
                    draw_jutsu_menu(view, mode, matcher.table)
                else:
                    draw_menu(view, mode)
            if preview and effect.active:                 # which preview, top left
                bgr, a = text_sprite(f"{demo_i + 1}/{len(demo)}  {effect.name}", 20, (255, 255, 255), True, 2)
                blit(view, bgr, a, 10, 10)
            fps = (len(frame_times) - 1) * 1000 / max(frame_times[-1] - frame_times[0], 1)
            ms = f"{np.mean(infer_ms):.1f}" if infer_ms else "-"
            lag_ms.append((time.monotonic() - t_cap) * 1000)
            # ms per frame: hand landmarks, classifier; lag = capture -> shown (this PC only)
            status = f"{fps:4.1f} FPS hand {np.mean(hands_ms):.0f} {args.kind} {ms} lag {np.mean(lag_ms):.0f}ms " + ("CMNBGFQ" if mode.active else "RVCTFQ")
            show_done = not trail and outcome.active(now) and bool(done)
            failed = show_done and not outcome.passed
            shown = done if show_done else trail
            result_score = outcome.shown(now) if show_done else None     # its seals are done
            n_active = len(matcher.sequence)
            if judge.pending is not None:                 # waiting for the last seal to settle or be fixed
                shown = judge.pending.events
                n_active = len(shown)
            countdown = time_left(t, trail, seals.last_held_ms, matcher.timeout_ms)
            practice = None if mode.seal is None else (mode.seal, score, best.get(mode.seal))
            if lesson is not None:
                if lesson.target is not None:
                    practice = (lesson.target, score, None)
            if compact:
                short = f"{fps:4.1f} FPS  hand {np.mean(hands_ms):.0f}  {args.kind} {ms}  lag {np.mean(lag_ms):.0f}ms"
                draw_top3(view, clf.classes, probs, short)
                strip = np.zeros((STRIP_H, view.shape[1], 3), np.uint8)
                draw_strip(strip, shown, n_active, show_done, failed, countdown, result_score)
                canvas = np.vstack([view, strip])
            else:
                canvas = np.full((h, w + PANEL_W, 3), 30, np.uint8)
                canvas[:, :w] = view
                draw_panel(canvas, w, clf.classes, probs, status, shown, n_active, show_done,
                           verdict, rules_on,
                           practice, failed,
                           countdown, result_score)

            cv2.imshow(WINDOW, letterbox(canvas, win))
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), ord("Q"), KEY_ESC):
                break
            if k in (ord("r"), ord("R")) and lesson is None:
                clf.reset()
                seals.reset()
                matcher.reset()
                effect.stop()
                outcome.stop()
                judge.reset()
                trail, done = [], []
                history.reset()
                best.clear()
                if shaper is not None:
                    shaper.reset()
                if checker is not None:
                    checker.reset()
                for extra in (placer, former):
                    if extra is not None:
                        extra.reset()
            changed = k != 0xFF and mode.key(chr(k))
            if changed:
                seals.reset()                             # entering / leaving: forget the holds
                matcher.reset()
                effect.stop()
                outcome.stop()
                judge.reset()
                trail, done = [], []
                if mode.active:                           # coaching uses the full layout
                    compact, rules_on = False, checker is not None
                if mode.jutsu is None:
                    lesson = None
                else:
                    history.reset()
                    lesson = Lesson(mode.jutsu, matcher.table[mode.jutsu], history, lesson_tracker,
                                    matcher.timeout_ms, t)
            elif lesson is not None and k != 0xFF and lesson.key(chr(k), t):
                effect.stop()
                history.reset()
            if k in (ord("g"), ord("G")):
                guide_on = not guide_on
            if k in (ord("f"), ord("F")):
                toggle_fullscreen()
            if k in (ord("v"), ord("V")) and not mode.active:
                compact = not compact
                rules_on = not compact and checker is not None
            if k in (ord("t"), ord("T")) and demo and not mode.active:
                if k == ord("t"):
                    demo_i = (demo_i + 1) % len(demo)
                else:
                    demo_i = (demo_i - 1) % len(demo) if demo_i >= 0 else len(demo) - 1
                effect.start(demo[demo_i], now, anchor)
                preview = True
                print(f"effect {demo_i + 1}/{len(demo)}: {demo[demo_i]}")
                outcome.stop()
                judge.reset()
                done = []
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
