# Records whole jutsu (several seals in a row) for system-level evaluation; shows the seal guide.
"""
collect.py records one seal per take; this records a whole jutsu per take, the way it is done in
the demo (seals one after another, hands not lowered in between). The takes are the test set for
"does the whole system recognise the jutsu" (classifier + tracker + matcher), not training data.

    python src/record_sequence.py --person p04

What to record: config/sequence_script.yaml (jutsu ids, reps, angles). The seal order of each
jutsu is read from config/jutsu.yaml, and the guide pictures from assets/seal_guide/<seal>.jpg.

Files (same format as collect.py, so extract_wilor_sequences.py can make WiLoR landmarks):
    data/sequences/raw/<stem>.mp4          video (local only: shows your face, never commit it)
    data/sequences/landmarks/<stem>.npz    MediaPipe landmarks + meta (meta["seals"] = the order)
stem = <person>_seq_<jutsu id>_<angle>_<nn>, e.g. p04_seq_fireball_front_01.
Kept out of data/landmarks on purpose: dataset.py reads every file there as a labelled take.

Deliberate mistakes (config/sequence_script.yaml `mistakes`, for tuning config/score.yaml): listed
in the menu after the jutsu, with a red bar saying what to do wrong and a red box around that seal.
stem = <person>_seq_<jutsu id>-<mistake id>_<angle>_<nn>, meta["mistake"] = {id, seal, say}.

Screens and keys (letters work on every OS; arrow keys only on Windows / Linux):
    menu        W S choose jutsu, A D choose angle, SPACE start, U delete the last take of this
                jutsu + angle (asks Y), Q / ESC quit
    any screen  M flips the guide pictures left-right (default: config guide_flip)
    countdown   get ready
    recording   do the whole jutsu, then lower your hands and press SPACE (stops by itself
                after max_record_s); ESC cancels
    review      the take replays in a loop: ENTER save, X record again, ESC throw away
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from collect import (GREEN, KEY_DOWN, KEY_ENTER, KEY_ESC, KEY_LEFT, KEY_RIGHT, KEY_SPACE, KEY_UP,
                     ORANGE, RED, WHITE, YELLOW, is_key, open_camera, put, stack_poses)
from config import DATA_DIR, ROOT, SEALS, load_yaml
from perception import HandTracker, draw_pose
from schema import HandPose

SEQ_DIR = DATA_DIR / "sequences"
SEQ_RAW_DIR = SEQ_DIR / "raw"
SEQ_LANDMARKS_DIR = SEQ_DIR / "landmarks"
GUIDE_DIR = ROOT / "assets" / "seal_guide"
WINDOW = "Jutsu Sequence Recorder"
STRIP_MAX_H = 170             # the seal guide strip under the camera image is at most this tall
GUIDE_CROP = (0.12, 0.92, 0.18, 0.88)   # (top, bottom, left, right) of a guide picture: the hands
SEAL_ZH = dict(zip(SEALS, "子丑寅卯辰巳午未申酉戌亥"))
FONT_FILES = [                # CJK fonts for the jutsu name; the first one found is used
    "C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/msyh.ttc",
    "/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


def load_script(name: str = "sequence_script.yaml", table: str = "jutsu.yaml") -> dict:
    """Recording script with each jutsu's seal order looked up in the jutsu table."""
    script = load_yaml(name)
    jutsu_table = load_yaml(table)
    items = []
    for entry in script.get("jutsu", []):
        jid, jname = str(entry["id"]), str(entry["name"])
        if not re.fullmatch(r"[a-z0-9]+", jid):
            raise ValueError(f"{name}: jutsu id {jid!r} must be lowercase letters / digits (it goes in file names)")
        if jname not in jutsu_table:
            raise ValueError(f"{name}: {jname!r} is not in config/{table}")
        seals = list(jutsu_table[jname])
        bad = [s for s in seals if s not in SEALS]
        if bad:
            raise ValueError(f"{table}: {jname} has unknown seals {bad}")
        items.append({"id": jid, "name": jname, "seals": seals})
    if not items:
        raise ValueError(f"{name}: no jutsu listed")
    reps, mistake_reps = script.get("reps", 3), script.get("mistake_reps", 2)
    for it in items:
        it.update(key=it["id"], mistake=None, reps=reps)
    by_id = {it["id"]: it for it in items}
    seen = set()
    for entry in script.get("mistakes", []) or []:
        mid, jid = str(entry["id"]), str(entry["jutsu"])
        seal = entry.get("seal")
        if not re.fullmatch(r"[a-z0-9]+", mid) or mid in seen:
            raise ValueError(f"{name}: mistake id {mid!r} must be unique lowercase letters / digits")
        seen.add(mid)
        if jid not in by_id:
            raise ValueError(f"{name}: mistake {mid}: jutsu {jid!r} is not in the jutsu list")
        base = by_id[jid]
        if seal is not None and seal not in base["seals"]:
            raise ValueError(f"{name}: mistake {mid}: {seal!r} is not a seal of {base['name']}")
        items.append({**base, "key": f"{jid}-{mid}", "reps": mistake_reps,
                      "mistake": {"id": mid, "seal": seal, "say": str(entry["say"])}})
    return {"guide_flip": script.get("guide_flip", True), "countdown_s": script.get("countdown_s", 3), "max_record_s": script.get("max_record_s", 25),
            "reps": reps, "angles": list(script.get("angles", ["front"])), "jutsu": items}


def display_name(name: str) -> str:
    """Jutsu name for the screen: the various middle dots (‧ · ．) become ・, which CJK fonts have."""
    return re.sub("[‧·．.]", "・", name)


def stem_for(person: str, jid: str, angle: str, num: int) -> str:
    return f"{person}_seq_{jid}_{angle}_{num:02d}"


def saved_takes(person: str, jid: str, angle: str, landmarks_dir: Path | None = None) -> list[int]:
    """Take numbers saved for (person, jutsu, angle). The folder is looked up at call time."""
    landmarks_dir = SEQ_LANDMARKS_DIR if landmarks_dir is None else landmarks_dir
    prefix = f"{person}_seq_{jid}_{angle}_"
    nums = [int(p.stem[len(prefix):]) for p in landmarks_dir.glob(f"{prefix}*.npz") if p.stem[len(prefix):].isdigit()]
    return sorted(nums)


# ---------------------------------------------------------------- drawing

class TextDrawer:
    """Chinese text via PIL when a CJK font exists; otherwise falls back to the given ASCII text."""

    def __init__(self):
        self.font_path = next((f for f in FONT_FILES if Path(f).exists()), None)
        self._fonts = {}

    def draw(self, img: np.ndarray, text: str, org: tuple[int, int], size: int, color, fallback: str) -> None:
        if self.font_path is None:
            put(img, fallback, (org[0], org[1] + size), size / 40, color, 2)
            return
        from PIL import Image, ImageDraw, ImageFont
        font = self._fonts.get(size) or self._fonts.setdefault(size, ImageFont.truetype(self.font_path, size))
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        d.text((org[0] + 2, org[1] + 2), text, font=font, fill=(0, 0, 0))
        d.text(org, text, font=font, fill=tuple(int(c) for c in color[::-1]))
        img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def guide_strip(seals: list[str], width: int, max_height: int = STRIP_MAX_H, flip: bool = True,
                mark: int | None = None) -> np.ndarray:
    """The jutsu's seals left to right, each with its guide picture (cropped to the hands) and number.
    flip: show the pictures left-right flipped (the source photo is mirrored); M toggles it live.
    mark: index of a seal to box in red (the one to do wrong on purpose)."""
    n = len(seals)
    tile_w = width // n
    height = min(max_height, int(tile_w * 0.9) + 24)
    strip = np.full((height, width, 3), 30, np.uint8)
    for k, seal in enumerate(seals):
        x0 = k * tile_w
        path = GUIDE_DIR / f"{seal}.jpg"
        pic = cv2.imread(str(path)) if path.exists() else None
        if pic is not None:
            top, bottom, left, right = GUIDE_CROP
            ph, pw = pic.shape[:2]
            pic = pic[int(top * ph):int(bottom * ph), int(left * pw):int(right * pw)]
            if flip:
                pic = cv2.flip(pic, 1)
            ph, pw = pic.shape[:2]
            s = min((tile_w - 6) / pw, (height - 26) / ph)
            pic = cv2.resize(pic, (max(1, int(pw * s)), max(1, int(ph * s))))
            ph, pw = pic.shape[:2]
            px = x0 + (tile_w - pw) // 2
            strip[2:2 + ph, px:px + pw] = pic
        else:
            put(strip, seal, (x0 + 8, height // 2), 0.6, WHITE, 1)
        put(strip, f"{k + 1}. {seal}", (x0 + 6, height - 8), 0.45, YELLOW, 1)
        if k:
            cv2.line(strip, (x0, 0), (x0, height), (90, 90, 90), 1)
        if k == mark:
            cv2.rectangle(strip, (x0 + 2, 1), (x0 + tile_w - 3, height - 2), RED, 3)
    return strip


# ---------------------------------------------------------------- recorder

class SequenceRecorder:
    def __init__(self, args, script: dict):
        self.person = args.person
        self.script = script
        self.items = script["jutsu"]
        self.angles = script["angles"]
        self.sel_item = 0
        self.sel_angle = 0
        self.state = "menu"
        self.text = TextDrawer()
        self.guide_flip = bool(script.get("guide_flip", True))
        self.cap = open_camera(args.camera, args.width, args.height)
        self.tracker = HandTracker()
        self.t0 = time.monotonic()
        self.phase_start = 0.0
        self.frames: list[np.ndarray] = []      # camera frames of the take (not mirrored)
        self.poses: list[HandPose] = []
        self.t_ms: list[int] = []
        self.t0_unix = 0.0
        self.replay_i = 0
        self.pending_delete: str | None = None
        self.message, self.message_until = "", 0.0
        SEQ_RAW_DIR.mkdir(parents=True, exist_ok=True)
        SEQ_LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)

    def item(self) -> dict:
        return self.items[self.sel_item]

    def angle(self) -> str:
        return self.angles[self.sel_angle]

    def now_ms(self) -> int:
        return int((time.monotonic() - self.t0) * 1000)

    def flash(self, text: str, seconds: float = 3.0) -> None:
        self.message, self.message_until = text, time.monotonic() + seconds

    # ------------------------------------------------------------ screens

    def compose(self, frame: np.ndarray, pose: HandPose | None, status: str, color) -> np.ndarray:
        view = cv2.flip(frame, 1)                                   # mirrored for the user only
        if pose is not None:
            draw_pose(view, pose, mirrored=True)
        h, w = view.shape[:2]
        it = self.item()
        bad = it["mistake"]
        mark = it["seals"].index(bad["seal"]) if bad and bad["seal"] else None
        canvas = np.vstack([view, guide_strip(it["seals"], w, flip=self.guide_flip, mark=mark)])
        cv2.rectangle(canvas, (0, 0), (w, 62), (0, 0, 0), -1)
        if bad:                                                     # what to do wrong, in red
            cv2.rectangle(canvas, (0, 62), (w, 100), (0, 0, 120), -1)
            where = f"{SEAL_ZH[bad['seal']]}（{bad['seal']}）" if bad["seal"] else "整個術"
            self.text.draw(canvas, f"故意做錯 {where}：{bad['say']}", (12, 66), 24, WHITE,
                           f"MISTAKE {bad['id']}: {bad['seal'] or 'whole jutsu'}")
        name = display_name(it["name"])
        self.text.draw(canvas, name, (12, 6), 30, WHITE, it["id"])
        order = " ".join(SEAL_ZH[s] for s in it["seals"])
        self.text.draw(canvas, order, (12 + 32 * (len(name) + 1), 10), 24, YELLOW, " ".join(it["seals"]))
        put(canvas, f"{self.person}  {self.angle()}", (w - 150, 24), 0.55, WHITE, 1)
        put(canvas, status, (12, 56), 0.55, color, 1)
        if time.monotonic() < self.message_until:
            put(canvas, self.message, (12, h - 14), 0.6, ORANGE, 2)
        return canvas

    def menu_status(self) -> str:
        it = self.item()
        n = len(saved_takes(self.person, it["key"], self.angle()))
        return (f"[{self.sel_item + 1}/{len(self.items)}] saved {n}/{it['reps']}   "
                f"W S jutsu  A D angle  SPACE rec  U delete  M flip guide  Q quit")

    def all_counts(self) -> str:
        parts, bad_done, bad_need = [], 0, 0
        for it in self.items:
            done = sum(min(len(saved_takes(self.person, it["key"], a)), it["reps"]) for a in self.angles)
            if it["mistake"]:
                bad_done, bad_need = bad_done + done, bad_need + it["reps"] * len(self.angles)
            else:
                parts.append(f"{it['id']} {done}/{it['reps'] * len(self.angles)}")
        if bad_need:
            parts.append(f"mistakes {bad_done}/{bad_need}")
        return "  ".join(parts)

    # ------------------------------------------------------------ take

    def start_countdown(self) -> None:
        self.state, self.phase_start = "countdown", time.monotonic()

    def start_recording(self) -> None:
        self.frames, self.poses, self.t_ms = [], [], []
        self.t0_unix = time.time()
        self.rec_t0 = self.now_ms()
        self.state, self.phase_start = "recording", time.monotonic()

    def stop_recording(self) -> None:
        if len(self.frames) < 10:
            self.flash("Too short, not kept")
            self.state = "menu"
            return
        self.state, self.replay_i = "review", 0

    def save(self) -> None:
        it, angle = self.item(), self.angle()
        nums = saved_takes(self.person, it["key"], angle)
        stem = stem_for(self.person, it["key"], angle, (nums[-1] + 1) if nums else 1)
        t = np.array(self.t_ms, dtype=np.int64) - self.t_ms[0]
        fps = (len(t) - 1) / max((t[-1] - t[0]) / 1000, 1e-6)
        h, w = self.frames[0].shape[:2]
        writer = cv2.VideoWriter(str(SEQ_RAW_DIR / f"{stem}.mp4"), cv2.VideoWriter.fourcc(*"mp4v"), fps, (w, h))
        for f in self.frames:
            writer.write(f)
        writer.release()
        import mediapipe as mp
        meta = {"person": self.person, "item": f"seq_{it['key']}", "kind": "sequence", "jutsu_id": it["id"],
                "jutsu": it["name"], "seals": it["seals"], "mistake": it["mistake"],
                "angle": angle, "take": stem.rsplit("_", 1)[1],
                "image_w": w, "image_h": h, "mirrored": False, "fps": round(fps, 2),
                "recorded_at_unix": self.t0_unix, "mediapipe": mp.__version__}
        poses = [HandPose(int(ti), p.left, p.right, p.left_world, p.right_world, p.left_score, p.right_score)
                 for ti, p in zip(t, self.poses)]
        np.savez_compressed(SEQ_LANDMARKS_DIR / f"{stem}.npz", t_ms=t, meta=json.dumps(meta, ensure_ascii=False),
                            **stack_poses(poses))
        self.state = "menu"
        self.flash(f"Saved {stem}")

    def delete(self, stem: str) -> None:
        for path in (SEQ_RAW_DIR / f"{stem}.mp4", SEQ_LANDMARKS_DIR / f"{stem}.npz"):
            path.unlink(missing_ok=True)
        self.flash(f"Deleted {stem}")

    # ------------------------------------------------------------ keys

    def handle_key(self, k: int) -> str | None:
        if k == -1:
            return None
        if is_key(k, "m") and not self.pending_delete:
            self.guide_flip = not self.guide_flip
            self.flash("Guide pictures " + ("flipped" if self.guide_flip else "as in the source photo"))
            return None
        if self.pending_delete:
            if is_key(k, "y"):
                self.delete(self.pending_delete)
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
                self.start_countdown()
            elif is_key(k, "u"):
                nums = saved_takes(self.person, self.item()["key"], self.angle())
                if nums:
                    self.pending_delete = stem_for(self.person, self.item()["key"], self.angle(), nums[-1])
                    self.flash(f"Delete {self.pending_delete}? Y = yes, any other key = no", 10)
                else:
                    self.flash("No saved take to delete")
        elif self.state == "countdown":
            if k == KEY_ESC:
                self.state = "menu"
        elif self.state == "recording":
            if k == KEY_SPACE:
                self.stop_recording()
            elif k == KEY_ESC:
                self.state = "menu"
                self.flash("Cancelled")
        elif self.state == "review":
            if k in KEY_ENTER:
                self.save()
            elif is_key(k, "x"):
                self.start_countdown()
            elif k == KEY_ESC:
                self.state = "menu"
                self.flash("Thrown away")
        return None

    # ------------------------------------------------------------ loop

    def run(self) -> None:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        try:
            while True:
                if self.state == "review":
                    self.cap.grab()
                    i = self.replay_i % len(self.frames)
                    self.replay_i += 1
                    dur = (self.t_ms[-1] - self.t_ms[0]) / 1000
                    hands = np.mean([p.num_hands == 2 for p in self.poses])
                    canvas = self.compose(self.frames[i], self.poses[i],
                                          f"REVIEW {len(self.frames)} frames, {dur:.1f} s, both hands seen "
                                          f"{hands:.0%}   ENTER save  X redo  ESC discard", GREEN)
                    time.sleep(0.03)
                else:
                    ok, frame = self.cap.read()
                    if not ok:
                        self.flash("Camera read failed")
                        continue
                    t = self.now_ms()
                    pose = self.tracker.detect(frame, t)
                    elapsed = time.monotonic() - self.phase_start
                    if self.state == "menu":
                        status, color = self.menu_status(), WHITE
                        canvas = self.compose(frame, pose, status, color)
                        cv2.putText(canvas, self.all_counts(), (12, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.42, WHITE, 1, cv2.LINE_AA)
                    elif self.state == "countdown":
                        left = self.script["countdown_s"] - elapsed
                        if left <= 0:
                            self.start_recording()
                            continue
                        canvas = self.compose(frame, pose, f"Get ready... {left:.0f}   (ESC back)", YELLOW)
                        put(canvas, f"{int(left) + 1}", (frame.shape[1] // 2 - 30, frame.shape[0] // 2), 3, YELLOW, 6)
                    else:   # recording
                        self.frames.append(frame)
                        self.poses.append(pose)
                        self.t_ms.append(t)
                        if elapsed >= self.script["max_record_s"]:
                            self.stop_recording()
                            continue
                        canvas = self.compose(frame, pose, f"REC {elapsed:4.1f} s   do the whole jutsu, "
                                              f"lower your hands, then SPACE   (ESC cancel)", RED)
                        cv2.circle(canvas, (frame.shape[1] - 30, 90), 12, RED, -1)
                cv2.imshow(WINDOW, canvas)
                if self.handle_key(cv2.waitKeyEx(1)) == "quit":
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.cap.release()
            self.tracker.close()
            cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Record whole jutsu for system-level evaluation")
    ap.add_argument("--person", required=True, help="person id, e.g. p04")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9-]+", args.person):
        sys.exit("--person: letters, digits and '-' only")
    SequenceRecorder(args, load_script()).run()


if __name__ == "__main__":
    main()
