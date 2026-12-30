# Prompted recording tool: shows prompts, draws the skeleton, and saves video, landmarks, and prompt log.
"""
Run from the repo root:

    python src/collect.py --person p01

Flow
    MENU       pick a gesture (Up/Down or W/S) and an angle (Left/Right or A/D), SPACE to start
    COUNTDOWN  3 s
    RECORDING  relaxed -> raise hands -> hold the seal ~1 s -> separate -> SPACE to stop
               (stops by itself after max_record_s; ESC cancels)
    REVIEW     replay with the automatic labels; fix the ranges or re-record
               labels: [nothing][transition][seal][transition][nothing]
                 SPACE play/pause    A/D or Left/Right step one frame (pauses)
                 [  set seal start   ]  set seal end
                 ,  set active start  .  set active end   (outside the active range = nothing,
                    e.g. hands not in view, or a hand coming back from the SPACE key)
                 R  back to automatic ranges
                 ENTER save          X  discard and re-record    ESC discard -> menu
    MENU also: U delete the last saved take of the selected gesture/angle, Q quit
               E edit the saved takes of the selected gesture/angle (see EDIT)

EDIT (fix the labels of takes that are already saved)
    Opens the take in the REVIEW screen with its saved ranges. Same keys as REVIEW, except:
        ENTER  overwrite data/labels/<stem>.csv, then open the next saved take
        N / P  next / previous saved take of this person (gesture order, then angle, then take)
        ESC    back to the menu
    N, P and ESC ask to be pressed twice when there are unsaved changes. The video and the
    landmarks are never changed; only label_source in the landmark file's meta is updated.
    Without data/raw/<stem>.mp4 (e.g. someone else's take) only the skeleton is shown.

        python src\\collect.py --person p02 --edit      edit only: no camera, no recording

Each saved take writes three files with the same stem <person>_<item>_<angle>_<take>:
    data/raw/<stem>.mp4         video (local only, not uploaded)
    data/landmarks/<stem>.npz   t_ms, left/right, left_world/right_world (N,21,3; NaN = no hand),
                                left_score/right_score, meta (JSON string)
    data/labels/<stem>.csv      start_ms,end_ms,label
Frames are used as the camera gives them (not mirrored); t_ms is relative to the first recorded frame.
"""
import argparse
import json
import re
import sys
import time
from collections import deque
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

import labels as lb
from config import LABELS_DIR, LANDMARKS_DIR, NOTHING, RAW_DIR, TRANSITION, HAND_LANDMARKER_PATH, load_yaml
from perception import HandTracker, draw_pose
from schema import HandPose

WINDOW = "Hand Seal Recorder"
PANEL_W = 360
TIMELINE_H = 100
FONT = cv2.FONT_HERSHEY_SIMPLEX

# cv2.waitKeyEx codes for arrow keys (Windows, then X11).
KEY_LEFT = {2424832, 65361}
KEY_RIGHT = {2555904, 65363}
KEY_UP = {2490368, 65362}
KEY_DOWN = {2621440, 65364}
KEY_ENTER = {13, 10}
KEY_ESC = 27
KEY_SPACE = 32

GREEN = (80, 200, 80)
GRAY = (130, 130, 130)
RED = (60, 60, 230)
YELLOW = (0, 220, 255)
ORANGE = (40, 150, 240)
WHITE = (255, 255, 255)


def is_key(k: int, *chars: str) -> bool:
    return k != -1 and any(k in (ord(c.lower()), ord(c.upper())) for c in chars)


@dataclass
class Item:
    name: str
    kind: str              # "seal" or "whole"
    label: str
    hint: str = ""


@dataclass
class Take:
    item: Item
    angle: str
    t0_unix: float
    jpgs: list = field(default_factory=list)    # JPEG bytes of each camera frame
    poses: list = field(default_factory=list)   # HandPose per frame, t_ms relative to start
    size: tuple[int, int] | None = None         # (w, h) of the camera image
    stem: str | None = None                     # set when a saved take is opened for editing

    def t_ms(self) -> np.ndarray:
        return np.array([p.t_ms for p in self.poses], dtype=np.int64)

    def frame(self, i: int) -> np.ndarray:
        if not self.jpgs:                       # saved take without its video: blank background
            w, h = self.size
            return np.full((h, w, 3), 40, np.uint8)
        i = min(i, len(self.jpgs) - 1)
        return cv2.imdecode(np.frombuffer(self.jpgs[i], np.uint8), cv2.IMREAD_COLOR)


def stack_poses(poses: list[HandPose]) -> dict[str, np.ndarray]:
    """List of HandPose -> arrays (N,21,3) / (N,), NaN where a hand is missing."""
    n = len(poses)
    out = {}
    for name in ("left", "right", "left_world", "right_world"):
        arr = np.full((n, 21, 3), np.nan, dtype=np.float32)
        for i, p in enumerate(poses):
            v = getattr(p, name)
            if v is not None:
                arr[i] = v
        out[name] = arr
    for name in ("left_score", "right_score"):
        out[name] = np.array([np.nan if getattr(p, name) is None else getattr(p, name) for p in poses],
                             dtype=np.float32)
    return out


def unstack_poses(t_ms: np.ndarray, arrs) -> list[HandPose]:
    """Inverse of stack_poses: arrays from a landmark file -> list of HandPose (None = no hand)."""
    def hand(name, i):
        v = arrs[name][i]
        return None if np.isnan(v).all() else v

    def score(name, i):
        v = arrs[name][i]
        return None if np.isnan(v) else float(v)

    return [HandPose(int(t), hand("left", i), hand("right", i), hand("left_world", i), hand("right_world", i),
                     score("left_score", i), score("right_score", i))
            for i, t in enumerate(t_ms)]


def ranges_from_segments(t_ms: np.ndarray, segments, label: str):
    """Saved label segments -> (range, active) frame index pairs, the inverse of segments_from_range.

    range = first..last frame labelled `label` (None if there is none), active = first..last frame
    that is not `nothing` (None if every frame is nothing).
    """
    labs = [lb.label_at(segments, int(t)) for t in t_ms]
    seal = [i for i, x in enumerate(labs) if x == label]
    act = [i for i, x in enumerate(labs) if x is not None and x != NOTHING]
    rng = (seal[0], seal[-1]) if seal else None
    active = (act[0], act[-1]) if act else None
    return rng, active


def read_video_jpgs(path) -> list[bytes]:
    """All frames of a saved video as JPEG bytes (same form as Take.jpgs); [] if it cannot be read."""
    cap = cv2.VideoCapture(str(path))
    jpgs = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        jpgs.append(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    cap.release()
    return jpgs


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        ok, _ = cap.read()
        if ok:
            return cap
        cap.release()
    raise SystemExit(f"Cannot open camera {index}")


def put(img, text, org, scale=0.5, color=WHITE, thick=1):
    """Text with a black outline. The outline is the same text drawn 1 px off in 8 directions:
    a thicker stroke would also space the letters wider (OpenCV adds the thickness to each
    letter's advance), so at small sizes the two layers would drift apart."""
    x, y = org
    for dx, dy in ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)):
        cv2.putText(img, text, (x + dx, y + dy), FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


class Recorder:
    def __init__(self, args, script: dict):
        self.person = args.person
        self.items = [Item(d["name"], d.get("kind", "seal"), d.get("label", d["name"]), d.get("hint", ""))
                      for d in script["items"]]
        self.angles = script["angles"]
        self.countdown_s = float(script.get("countdown_s", 3))
        self.max_record_s = float(script.get("max_record_s", 8))
        self.hold_hint_s = script.get("hold_hint_s", 1)
        self.reps = int(script.get("reps_per_angle", 2))
        self.motion = script.get("motion", {})

        for d in (RAW_DIR, LANDMARKS_DIR, LABELS_DIR):
            d.mkdir(parents=True, exist_ok=True)

        # --edit: no camera and no tracker; the menu only opens saved takes.
        self.cap = None if args.edit else open_camera(args.camera, args.width, args.height)
        self.tracker = None if args.edit else HandTracker(HAND_LANDMARKER_PATH)
        self.clock0 = time.monotonic()

        self.state = "menu"
        self.sel_item = 0
        self.sel_angle = 0
        self.message, self.message_until = "", 0.0
        self.fps = 0.0
        self.last_loop = time.monotonic()
        self.recent = deque()           # (t_ms, HandPose) of the last ~1.5 s, for the live motion meter
        self.meter = deque()            # (t_ms, speed) of the last 3 s
        self.image_size = None          # (w, h)

        self.countdown_end = 0.0
        self.take: Take | None = None
        self.rec_start_ms = 0
        # review state
        self.idx = 0
        self.playing = True
        self.speed = None
        self.range = None               # (i0, i1) inclusive: the seal / non-seal action, or None
        self.active = None              # (a0, a1) inclusive, contains range; outside it = nothing
        self.range_source = "auto"
        self.edit_base = None           # (range, active) as saved, while editing a saved take
        self.confirm = None             # key pressed once to leave an edited take with unsaved changes
        self.pending_delete = None      # stem waiting for Y/N
        self.counts = {}                # (item name, angle) -> number of saved takes
        self.refresh_counts()

    # ------------------------------------------------------------ helpers

    def refresh_counts(self):
        self.counts = {(it.name, a["name"]): len(self.takes(it, a["name"]))
                       for it in self.items for a in self.angles}

    def now_ms(self) -> int:
        return int((time.monotonic() - self.clock0) * 1000)

    def flash(self, text: str, seconds: float = 3.0):
        self.message, self.message_until = text, time.monotonic() + seconds

    def item(self) -> Item:
        return self.items[self.sel_item]

    def angle(self) -> dict:
        return self.angles[self.sel_angle]

    def takes(self, item: Item, angle: str) -> list[int]:
        """Saved take numbers for (person, item, angle), from the label files."""
        prefix = f"{self.person}_{item.name}_{angle}_"
        nums = []
        for p in LABELS_DIR.glob(f"{prefix}*.csv"):
            tail = p.stem[len(prefix):]
            if tail.isdigit():
                nums.append(int(tail))
        return sorted(nums)

    def stem(self, item: Item, angle: str, num: int) -> str:
        return f"{self.person}_{item.name}_{angle}_{num:02d}"

    def saved_stems(self) -> list[str]:
        """Every saved take of this person, in menu order: gesture, then angle, then take number."""
        return [self.stem(it, a["name"], num)
                for it in self.items for a in self.angles for num in self.takes(it, a["name"])]

    def live_speed(self, t: int, pose: HandPose) -> float:
        self.recent.append((t, pose))
        while self.recent and t - self.recent[0][0] > 1500:
            self.recent.popleft()
        arrs = stack_poses([p for _, p in self.recent])
        ts = np.array([tt for tt, _ in self.recent])
        s = lb.hand_motion(ts, arrs["left"], arrs["right"], self.image_size, self.motion.get("lag_ms", 150))
        s = lb.smooth(s, self.motion.get("smooth_frames", 5))
        v = float(s[-1])
        self.meter.append((t, v))
        while self.meter and t - self.meter[0][0] > 3000:
            self.meter.popleft()
        return v

    # ------------------------------------------------------------ main loop

    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        try:
            while True:
                now = time.monotonic()
                dt = now - self.last_loop
                self.last_loop = now
                if dt > 0:
                    self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt) if self.fps else 1.0 / dt

                if self.state == "review":
                    if self.cap is not None:
                        self.cap.grab()  # keep the camera buffer fresh while replaying
                    canvas = self.render_review()
                    time.sleep(self.replay_delay())
                elif self.cap is None:
                    canvas = self.render_offline_menu()
                else:
                    ok, frame = self.cap.read()
                    if not ok:
                        self.flash("Camera read failed")
                        continue
                    self.image_size = (frame.shape[1], frame.shape[0])
                    t = self.now_ms()
                    pose = self.tracker.detect(frame, t)
                    speed = self.live_speed(t, pose)
                    canvas = self.step_live(frame, pose, t, speed)

                cv2.imshow(WINDOW, canvas)
                k = cv2.waitKeyEx(1)
                if self.handle_key(k) == "quit":
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            if self.cap is not None:
                self.cap.release()
            if self.tracker is not None:
                self.tracker.close()
            cv2.destroyAllWindows()

    def replay_delay(self) -> float:
        """Seconds to wait per replayed frame. With a camera, cap.grab() already paces the loop."""
        if self.cap is not None or not self.playing or self.take is None or len(self.take.poses) < 2:
            return 0.0
        return float(np.median(np.diff(self.take.t_ms()))) / 1000

    def render_offline_menu(self) -> np.ndarray:
        """Menu screen for --edit (no camera)."""
        view = np.full((480, 640, 3), 30, np.uint8)
        put(view, "Edit mode (no camera)", (20, 60), 0.9, YELLOW, 2)
        put(view, "Pick a gesture and angle, then E or SPACE", (20, 100), 0.6)
        put(view, "to open its saved takes.", (20, 125), 0.6)
        canvas = self.layout(view)
        self.draw_menu_panel(canvas, view.shape[1])
        return canvas

    # ------------------------------------------------------------ live states

    def step_live(self, frame, pose: HandPose, t: int, speed: float) -> np.ndarray:
        if self.state == "countdown" and time.monotonic() >= self.countdown_end:
            self.start_recording(t)

        if self.state == "recording":
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            self.take.jpgs.append(jpg.tobytes())
            self.take.poses.append(replace(pose, t_ms=t - self.rec_start_ms))
            if (t - self.rec_start_ms) / 1000 >= self.max_record_s:
                self.stop_recording()

        view = cv2.flip(frame, 1)                 # mirror for display only; MediaPipe and files use the raw frame
        draw_pose(view, pose, mirrored=True)
        h, w = view.shape[:2]
        if self.state == "countdown":
            left = max(0.0, self.countdown_end - time.monotonic())
            put(view, str(int(left) + 1), (w // 2 - 30, h // 2 + 30), 3.0, YELLOW, 6)
            put(view, "Hands relaxed", (w // 2 - 90, h // 2 + 80), 0.8, YELLOW, 2)
        elif self.state == "recording":
            cv2.circle(view, (25, 25), 10, RED, -1)
            put(view, f"REC {(t - self.rec_start_ms) / 1000:4.1f}s", (45, 32), 0.7, RED, 2)
            if self.item().kind == "seal":
                put(view, f"Raise -> hold ~{self.hold_hint_s}s -> separate -> SPACE", (15, h - 15), 0.6, YELLOW, 2)
            else:
                put(view, f"{self.item().hint} -> SPACE", (15, h - 15), 0.6, YELLOW, 2)

        canvas = self.layout(view)
        self.draw_menu_panel(canvas, w)
        self.draw_meter(canvas, w, h, speed)
        return canvas

    def start_countdown(self):
        self.state = "countdown"
        self.countdown_end = time.monotonic() + self.countdown_s

    def start_recording(self, t: int):
        self.state = "recording"
        self.rec_start_ms = t
        self.take = Take(self.item(), self.angle()["name"], time.time(), size=self.image_size)

    def stop_recording(self):
        take = self.take
        if take is None or len(take.poses) < 5:
            self.state = "menu"
            self.flash("Recording too short, discarded")
            return
        self.compute_speed()
        self.auto_range()
        self.edit_base = None
        self.idx, self.playing = 0, True
        self.state = "review"

    def compute_speed(self):
        take = self.take
        t = take.t_ms()
        arrs = stack_poses(take.poses)
        size = take.size or self.image_size
        self.speed = lb.smooth(
            lb.hand_motion(t, arrs["left"], arrs["right"], size, self.motion.get("lag_ms", 150)),
            self.motion.get("smooth_frames", 5))

    # ------------------------------------------------------------ editing saved takes

    def open_take(self, stem: str) -> bool:
        """Open a saved take in the review screen with its saved ranges. False if it cannot be read."""
        npz_path, csv_path = LANDMARKS_DIR / f"{stem}.npz", LABELS_DIR / f"{stem}.csv"
        if not npz_path.exists() or not csv_path.exists():
            self.flash(f"{stem}: landmark or label file missing")
            return False
        with np.load(npz_path) as z:
            arrs = {k: z[k] for k in z.files}
        meta = json.loads(str(arrs["meta"]))
        t = arrs["t_ms"]
        item = next((it for it in self.items if it.name == meta["item"]),
                    Item(meta["item"], meta.get("kind", "seal"), meta.get("label", meta["item"])))
        take = Take(item, meta["angle"], meta.get("recorded_at_unix", 0.0),
                    jpgs=read_video_jpgs(RAW_DIR / f"{stem}.mp4"),
                    poses=unstack_poses(t, arrs),
                    size=(int(meta["image_w"]), int(meta["image_h"])),
                    stem=stem)
        self.take = take
        self.range, self.active = ranges_from_segments(t, lb.load_labels(csv_path), item.label)
        self.range_source = meta.get("label_source", "auto")
        self.edit_base = (self.range, self.active)
        self.confirm = None
        self.compute_speed()
        self.idx, self.playing = 0, True
        self.state = "review"
        # Follow the take in the menu, so ESC returns to its gesture / angle.
        self.sel_item = next((i for i, it in enumerate(self.items) if it.name == item.name), self.sel_item)
        self.sel_angle = next((i for i, a in enumerate(self.angles) if a["name"] == take.angle), self.sel_angle)
        if not take.jpgs:
            self.flash("No video: skeleton only", 4.0)
        elif len(take.jpgs) != len(take.poses):
            self.flash(f"Video has {len(take.jpgs)} frames, landmarks {len(take.poses)}", 4.0)
        return True

    def editing(self) -> bool:
        return self.take is not None and self.take.stem is not None

    def unsaved(self) -> bool:
        return self.editing() and (self.range, self.active) != self.edit_base

    def leave_edit(self, key: str) -> bool:
        """True if the edited take may be left now; with unsaved changes the key must be pressed twice."""
        if not self.unsaved() or self.confirm == key:
            self.confirm = None
            return True
        self.confirm = key
        self.flash(f"Unsaved changes: press {key} again to discard", 4.0)
        return False

    def open_neighbour(self, step: int):
        """Open the next (step=1) / previous (step=-1) saved take of this person."""
        stems = self.saved_stems()
        cur = self.take.stem
        if cur in stems:
            j = stems.index(cur) + step
        else:  # current take was deleted meanwhile: first one after it in name order
            j = sum(s < cur for s in stems) + (0 if step > 0 else -1)
        if not 0 <= j < len(stems):
            self.flash("No more saved takes" if step > 0 else "This is the first saved take")
            return False
        return self.open_take(stems[j])

    def open_selected(self):
        """Menu E: open the first saved take of the selected gesture / angle."""
        nums = self.takes(self.item(), self.angle()["name"])
        if not nums:
            self.flash("No saved take for this gesture / angle")
            return
        self.open_take(self.stem(self.item(), self.angle()["name"], nums[0]))

    def save_edit(self):
        """Overwrite the label file of the edited take; the video and landmarks stay as they are."""
        take = self.take
        if self.range is None:
            self.flash("No range set: use [ and ] first")
            return False
        t = take.t_ms()
        npz_path = LANDMARKS_DIR / f"{take.stem}.npz"
        with np.load(npz_path) as z:
            arrs = {k: z[k] for k in z.files}
        meta = json.loads(str(arrs["meta"]))
        if meta.get("label_source") != self.range_source:
            meta["label_source"] = self.range_source
            arrs["meta"] = json.dumps(meta)
            tmp = npz_path.with_name(f"{take.stem}.tmp.npz")
            np.savez_compressed(tmp, **arrs)
            tmp.replace(npz_path)
        lb.save_labels(LABELS_DIR / f"{take.stem}.csv",
                       lb.segments_from_range(t, *self.range, take.item.label, self.active))
        self.edit_base = (self.range, self.active)
        return True

    def auto_range(self):
        take = self.take
        n = len(take.poses)
        t = take.t_ms()
        present = np.array([p.num_hands > 0 for p in take.poses])
        gap = self.motion.get("max_gap_ms", 150)
        if take.item.kind == "seal":
            self.range = lb.find_hold(
                t, self.speed, present,
                self.motion.get("still_threshold", 0.6),
                self.motion.get("min_hold_ms", 300),
                gap)
            self.active = lb.find_active(t, present, self.range, gap)
        else:
            self.active = lb.find_active(t, present, None, gap) or (0, n - 1)
            self.range = self.active
        self.range_source = "auto"

    def set_bound(self, which: str):
        """Move one end of the label range ([ ]) or the active range (, .) to the current frame.

        The label range always stays inside the active range: moving the label range grows
        the active range if needed, moving the active range shrinks the label range.
        """
        n, i = len(self.take.poses), self.idx
        a0, a1 = self.active if self.active else (0, n - 1)
        r = self.range
        if which == "label_start":
            r = (i, max(i, r[1] if r else n - 1))
        elif which == "label_end":
            r = (min(i, r[0] if r else 0), i)
        elif which == "active_start":
            a0, a1 = i, max(i, a1)
        elif which == "active_end":
            a0, a1 = min(i, a0), i
        if r is not None:
            if which.startswith("label"):
                a0, a1 = min(a0, r[0]), max(a1, r[1])
            else:
                r = (max(r[0], a0), min(r[1], a1))
                if r[0] > r[1]:
                    r = None
                    self.flash("Seal range was outside the active range: set it again")
        self.range, self.active = r, (a0, a1)
        self.range_source, self.playing = "manual", False

    def frame_label(self, i: int) -> str:
        a0, a1 = self.active if self.active else (0, len(self.take.poses) - 1)
        if self.range is not None and self.range[0] <= i <= self.range[1]:
            return self.take.item.label
        return TRANSITION if a0 <= i <= a1 else NOTHING

    # ------------------------------------------------------------ review

    def render_review(self) -> np.ndarray:
        take = self.take
        n = len(take.poses)
        view = cv2.flip(take.frame(self.idx), 1)  # mirror for display only
        draw_pose(view, take.poses[self.idx], mirrored=True)
        h, w = view.shape[:2]
        tag = self.frame_label(self.idx)
        color = GRAY if tag == NOTHING else (ORANGE if tag == TRANSITION else GREEN)
        put(view, tag, (15, 35), 0.9, color, 2)
        put(view, f"frame {self.idx + 1}/{n}  t={take.poses[self.idx].t_ms} ms"
                  f"{'' if self.playing else '  (paused)'}", (15, h - 15), 0.55)

        canvas = self.layout(view)
        self.draw_review_panel(canvas, w)
        self.draw_timeline(canvas, w, h)
        if self.playing:
            self.idx = (self.idx + 1) % n
        return canvas

    def range_stats(self) -> list[str]:
        take = self.take
        t = take.t_ms()
        lines = []
        if self.range is None:
            lines.append(("No still hold found.", RED))
            lines.append(("Set it with [ and ].", RED))
            return lines
        i0, i1 = self.range
        a0, a1 = self.active if self.active else (0, len(t) - 1)
        dur = int(t[i1] - t[i0])
        lines.append((f"{take.item.label}: {t[i0]}-{t[i1]} ms ({dur} ms)", WHITE))
        lines.append((f"nothing: first {t[a0] - t[0]} ms, last {t[-1] - t[a1]} ms", WHITE))
        if take.item.kind == "seal" and dur < self.motion.get("min_hold_ms", 300):
            lines.append((f"Shorter than {self.motion.get('min_hold_ms', 300)} ms", YELLOW))
        counts = np.array([p.num_hands for p in take.poses[i0:i1 + 1]])
        lines.append((f"2 hands {np.mean(counts == 2):.0%}  1 hand {np.mean(counts == 1):.0%}"
                      f"  none {np.mean(counts == 0):.0%}", WHITE))
        if np.mean(counts == 0) > 0.2:
            lines.append(("Hands missing in many frames", YELLOW))
        return lines

    def save_take(self):
        take = self.take
        if take.stem is not None:               # editing a saved take: labels only, then the next take
            if self.save_edit():
                stem = take.stem
                if not self.open_neighbour(+1):
                    self.take, self.state = None, "menu"
                    self.refresh_counts()
                    self.flash(f"Updated {stem} (last saved take)")
                else:
                    self.flash(f"Updated {stem}, opened {self.take.stem}")
            return
        if self.range is None:
            self.flash("No range set: use [ and ] first")
            return
        nums = self.takes(take.item, take.angle)
        stem = self.stem(take.item, take.angle, (nums[-1] + 1) if nums else 1)
        t = take.t_ms()
        i0, i1 = self.range
        fps = (len(t) - 1) / max((t[-1] - t[0]) / 1000, 1e-6)

        # Video first, labels last: a take counts as saved once its label file exists.
        first = take.frame(0)
        h, w = first.shape[:2]
        writer = cv2.VideoWriter(str(RAW_DIR / f"{stem}.mp4"), cv2.VideoWriter.fourcc(*"mp4v"), fps, (w, h))
        for i in range(len(take.jpgs)):
            writer.write(take.frame(i))
        writer.release()

        import mediapipe as mp                  # here, so app.py can import collect without mediapipe
        meta = {
            "person": self.person, "item": take.item.name, "label": take.item.label,
            "kind": take.item.kind, "angle": take.angle, "take": stem.rsplit("_", 1)[1],
            "image_w": w, "image_h": h, "mirrored": False, "fps": round(fps, 2),
            "recorded_at_unix": take.t0_unix, "label_source": self.range_source,
            "mediapipe": mp.__version__, "motion": self.motion,
        }
        np.savez_compressed(LANDMARKS_DIR / f"{stem}.npz", t_ms=t, meta=json.dumps(meta), **stack_poses(take.poses))
        lb.save_labels(LABELS_DIR / f"{stem}.csv",
                       lb.segments_from_range(t, i0, i1, take.item.label, self.active))

        self.take = None
        self.state = "menu"
        self.refresh_counts()
        self.flash(f"Saved {stem}")

    # ------------------------------------------------------------ keys

    def handle_key(self, k: int):
        if k == -1:
            return None

        if self.pending_delete:
            if is_key(k, "y"):
                for path in (RAW_DIR / f"{self.pending_delete}.mp4", LANDMARKS_DIR / f"{self.pending_delete}.npz",
                             LABELS_DIR / f"{self.pending_delete}.csv"):
                    path.unlink(missing_ok=True)
                self.refresh_counts()
                self.flash(f"Deleted {self.pending_delete}")
            else:
                self.flash("Delete cancelled")
            self.pending_delete = None
            return None

        if self.state == "menu":
            if is_key(k, "q") or k == KEY_ESC:
                return "quit"
            if k in KEY_UP or is_key(k, "w"):
                self.sel_item = (self.sel_item - 1) % len(self.items)
            elif k in KEY_DOWN or is_key(k, "s"):
                self.sel_item = (self.sel_item + 1) % len(self.items)
            elif k in KEY_LEFT or is_key(k, "a"):
                self.sel_angle = (self.sel_angle - 1) % len(self.angles)
            elif k in KEY_RIGHT or is_key(k, "d"):
                self.sel_angle = (self.sel_angle + 1) % len(self.angles)
            elif k == KEY_SPACE:
                if self.cap is None:
                    self.open_selected()     # --edit: nothing to record
                else:
                    self.start_countdown()
            elif is_key(k, "e"):
                self.open_selected()
            elif is_key(k, "u"):
                nums = self.takes(self.item(), self.angle()["name"])
                if nums:
                    self.pending_delete = self.stem(self.item(), self.angle()["name"], nums[-1])
                else:
                    self.flash("No saved take to delete")

        elif self.state == "countdown":
            if k == KEY_ESC:
                self.state = "menu"

        elif self.state == "recording":
            if k == KEY_SPACE:
                self.stop_recording()
            elif k == KEY_ESC:
                self.take = None
                self.state = "menu"
                self.flash("Recording cancelled")

        elif self.state == "review":
            n = len(self.take.poses)
            if self.editing() and (is_key(k, "n", "p") or k == KEY_ESC):
                key = "ESC" if k == KEY_ESC else chr(k).upper()
                if self.leave_edit(key):
                    if k == KEY_ESC:
                        self.take, self.state = None, "menu"
                        self.refresh_counts()
                    else:
                        self.open_neighbour(+1 if key == "N" else -1)
                return None
            if k != -1:
                self.confirm = None          # any other key cancels a pending "press again"
            if k == KEY_SPACE:
                self.playing = not self.playing
            elif k in KEY_LEFT or is_key(k, "a"):
                self.playing, self.idx = False, max(0, self.idx - 1)
            elif k in KEY_RIGHT or is_key(k, "d"):
                self.playing, self.idx = False, min(n - 1, self.idx + 1)
            elif k == ord("["):
                self.set_bound("label_start")
            elif k == ord("]"):
                self.set_bound("label_end")
            elif k in (ord(","), ord("<")):
                self.set_bound("active_start")
            elif k in (ord("."), ord(">")):
                self.set_bound("active_end")
            elif is_key(k, "r"):
                self.auto_range()
            elif k in KEY_ENTER:
                self.save_take()
            elif is_key(k, "x"):
                if self.editing():
                    self.flash("X re-records a new take: not available when editing")
                elif self.cap is not None:
                    self.take = None
                    self.start_countdown()
            elif k == KEY_ESC:
                self.take = None
                self.state = "menu"
                self.flash("Take discarded")
        return None

    # ------------------------------------------------------------ drawing

    def layout(self, view: np.ndarray) -> np.ndarray:
        h, w = view.shape[:2]
        canvas = np.full((h + TIMELINE_H, w + PANEL_W, 3), 30, np.uint8)
        canvas[:h, :w] = view
        return canvas

    def draw_menu_panel(self, canvas, x0: int):
        y = 24
        put(canvas, f"Person {self.person}   {self.fps:4.1f} FPS", (x0 + 12, y), 0.55)
        y += 22
        angle = self.angle()
        put(canvas, "Angle: " + "  ".join(f"[{a['name']}]" if i == self.sel_angle else a["name"]
                                          for i, a in enumerate(self.angles)), (x0 + 12, y), 0.5, YELLOW)
        y += 18
        put(canvas, angle.get("hint", ""), (x0 + 12, y), 0.42, YELLOW)
        y += 22
        heads = " ".join(a["name"][0].upper() for a in self.angles)
        put(canvas, f"   gesture         {heads}  (target {self.reps}/angle)", (x0 + 12, y), 0.42, GRAY)
        y += 4
        for i, it in enumerate(self.items):
            y += 19
            counts = [self.counts[(it.name, a["name"])] for a in self.angles]
            done = all(c >= self.reps for c in counts)
            color = YELLOW if i == self.sel_item else (GREEN if done else WHITE)
            mark = ">" if i == self.sel_item else " "
            put(canvas, f"{mark} {it.name:<14}" + " ".join(str(c) for c in counts), (x0 + 12, y), 0.45, color)
        y += 26
        if self.item().hint:
            put(canvas, self.item().hint, (x0 + 12, y), 0.42, YELLOW)
            y += 20
        record = "SPACE/E edit" if self.cap is None else "SPACE record"
        for line in (f"W/S gesture  A/D angle  {record}",
                     "E edit saved takes  U delete last take  Q quit"):
            put(canvas, line, (x0 + 12, y), 0.42, GRAY)
            y += 18
        if self.pending_delete:
            put(canvas, f"Delete {self.pending_delete}?  Y / N", (x0 + 12, y + 6), 0.5, RED, 2)
        elif time.monotonic() < self.message_until:
            put(canvas, self.message, (x0 + 12, y + 6), 0.5, GREEN, 1)

    def draw_review_panel(self, canvas, x0: int):
        take = self.take
        y = 24
        if self.editing():
            put(canvas, f"EDIT {take.stem}", (x0 + 12, y), 0.6, YELLOW, 2)
        else:
            put(canvas, "REVIEW", (x0 + 12, y), 0.7, YELLOW, 2)
        y += 24
        put(canvas, f"{take.item.name} / {take.angle} / {self.person}", (x0 + 12, y), 0.5)
        y += 20
        status = "  (unsaved changes)" if self.unsaved() else ""
        put(canvas, f"range: {self.range_source}{status}", (x0 + 12, y), 0.5, YELLOW if status else GRAY)
        for text, color in self.range_stats():
            y += 20
            put(canvas, text, (x0 + 12, y), 0.45, color)
        y += 30
        if self.editing():
            last = ("ENTER save -> next take", "N / P  next / previous take", "ESC back to menu")
        else:
            last = ("ENTER save", "X  discard and re-record", "ESC discard -> menu")
        for line in ("SPACE play/pause", "A/D or <-/-> step frame",
                     "[  set seal start   ]  set seal end",
                     ",  set active start  .  set active end",
                     "   (outside active = nothing)", "R  automatic ranges again") + last:
            put(canvas, line, (x0 + 12, y), 0.45, GRAY)
            y += 19
        if time.monotonic() < self.message_until:
            put(canvas, self.message, (x0 + 12, y + 8), 0.5, RED)

    def draw_meter(self, canvas, w: int, h: int, speed: float):
        """Live motion meter: last 3 s of hand speed against the still threshold."""
        thr = self.motion.get("still_threshold", 0.6)
        top, bottom = h + 15, h + TIMELINE_H - 15
        vmax = thr * 4
        cv2.rectangle(canvas, (10, top), (w - 10, bottom), (50, 50, 50), -1)
        y_thr = int(bottom - (bottom - top) * thr / vmax)
        cv2.line(canvas, (10, y_thr), (w - 10, y_thr), YELLOW, 1)
        if len(self.meter) > 1:
            t_end = self.meter[-1][0]
            pts = []
            for t, v in self.meter:
                if np.isnan(v):
                    continue
                x = int(w - 10 - (t_end - t) / 3000 * (w - 20))
                y = int(bottom - (bottom - top) * min(v, vmax) / vmax)
                pts.append((x, y))
            if len(pts) > 1:
                cv2.polylines(canvas, [np.array(pts, np.int32)], False, WHITE, 1, cv2.LINE_AA)
        still = not np.isnan(speed) and speed < thr
        label = "STILL" if still else ("no hands" if np.isnan(speed) else "moving")
        put(canvas, f"motion {0 if np.isnan(speed) else speed:4.2f}  {label}", (w + 12, h + 40), 0.55,
            GREEN if still else GRAY)
        put(canvas, f"threshold {thr}", (w + 12, h + 62), 0.45, YELLOW)

    def draw_timeline(self, canvas, w: int, h: int):
        """Whole take: nothing (gray), transition (orange), seal (green), motion curve, threshold, playhead."""
        take = self.take
        n = len(take.poses)
        top, bottom = h + 15, h + TIMELINE_H - 15
        x_of = lambda i: int(10 + (w - 20) * i / max(n - 1, 1))
        cv2.rectangle(canvas, (10, top), (w - 10, bottom), (60, 60, 60), -1)
        if self.active is not None:
            cv2.rectangle(canvas, (x_of(self.active[0]), top), (x_of(self.active[1]), bottom), (20, 80, 130), -1)
        if self.range is not None:
            cv2.rectangle(canvas, (x_of(self.range[0]), top), (x_of(self.range[1]), bottom), (40, 110, 40), -1)
        thr = self.motion.get("still_threshold", 0.6)
        vmax = thr * 4
        y_thr = int(bottom - (bottom - top) * thr / vmax)
        cv2.line(canvas, (10, y_thr), (w - 10, y_thr), YELLOW, 1)
        pts = [(x_of(i), int(bottom - (bottom - top) * min(v, vmax) / vmax))
               for i, v in enumerate(self.speed) if not np.isnan(v)]
        if len(pts) > 1:
            cv2.polylines(canvas, [np.array(pts, np.int32)], False, WHITE, 1, cv2.LINE_AA)
        x = x_of(self.idx)
        cv2.line(canvas, (x, top - 5), (x, bottom + 5), RED, 2)
        put(canvas, "gray = nothing  orange = transition", (w + 12, h + 34), 0.4, GRAY)
        put(canvas, "green = seal  white = motion", (w + 12, h + 52), 0.4, GRAY)
        put(canvas, "yellow = still threshold", (w + 12, h + 70), 0.4, GRAY)


def main():
    ap = argparse.ArgumentParser(description="Prompted hand-seal recording tool")
    ap.add_argument("--person", required=True, help="person id, letters/digits/dash only (e.g. p01)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--edit", action="store_true",
                    help="only edit the labels of saved takes: no camera, no recording")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9-]+", args.person):
        raise SystemExit("--person may only contain letters, digits and '-' (it is part of file names)")
    if not args.edit and not HAND_LANDMARKER_PATH.exists():
        raise SystemExit(f"Model file not found: {HAND_LANDMARKER_PATH}")
    Recorder(args, load_yaml("recording_script.yaml")).run()


if __name__ == "__main__":
    main()
