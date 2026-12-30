# Live preview of the 1D-CNN: webcam -> skeleton on the left, every class's probability on the right.
"""
For trying a trained model by hand; not the demo (that is app.py, with the tracker and jutsu
matching). Run from the repo root:

    python src/cnn_live.py                               # MediaPipe, model from config/app.yaml
    python src/cnn_live.py --tracker wilor --model models/cnn_w500_wilor.pt

Train a model first:  python src/cnn.py --window 500 --final models/cnn_w500.pt
As in app.py, the model must have been trained on the tracker's landmarks (--force to ignore).
Rules (verify.py) are checked for the top class when the rules file for the tracker exists
(config/app.yaml, or --rules; make one with python src/verify.py --angles front,left,right
--margin 2 --save models/seal_rules.yaml): OK = every rule holds, CHECK = some do not, with the
hint of the rule furthest out of its range. "left" / "right" in hints are the user's real hands.

Keys: R clear the buffers (as after a restart), V rules on / off, Q / ESC quit.
Frames without any hand still go into the buffer (the model was trained that way) but are not
classified; the panel shows "no hands" then.
"""
import argparse
import time
from collections import deque

import cv2
import numpy as np

import app_config
import features
from app import DirectFrame, LatestFrame, hands_px
import verify
from classifier import landmarks_from_info
from cnn import load_stream
from collect import GRAY, GREEN, WHITE, YELLOW, open_camera, put
from config import CLASSES
from perception import draw_pose, make_tracker

WINDOW = "1D-CNN live"
PANEL_W = 400
ORANGE = (0, 140, 255)
HEAD_H = 112          # title, verdict and hints above the bars
BAR_BG = (55, 55, 55)
BAR = (150, 150, 150)
KEY_ESC = 27


def draw_panel(canvas: np.ndarray, x0: int, probs: np.ndarray | None, status: str,
               verdict: tuple | None = None) -> None:
    """Right panel: top class in large text and the rules' verdict, then one bar per class,
    then a status line. verdict: (passed, [(rule, distance, above), ...]) from LiveVerifier,
    or None when rules are off."""
    h = canvas.shape[0]
    if probs is None:
        put(canvas, "no hands", (x0 + 14, 46), 1.1, GRAY, 2)
    else:
        top = int(np.argmax(probs))
        passed, detail = verdict if verdict is not None else (None, [])
        color = ORANGE if passed is False else GREEN
        put(canvas, f"{CLASSES[top]} {probs[top]:.0%}", (x0 + 14, 46), 1.1, color, 2)
        if verdict is not None:
            if passed is None:
                put(canvas, "no rules for this class", (x0 + 14, 74), 0.5, GRAY)
            else:
                n_ok = sum(d == 0 for _, d, _ in detail)
                put(canvas, f"{'OK' if passed else 'CHECK'}  rules {n_ok}/{len(detail)}", (x0 + 14, 74), 0.6, color, 2)
                worst = sorted((x for x in detail if x[1] > 0), key=lambda x: -x[1])[:2]
                for j, (rule, _, above) in enumerate(worst):
                    put(canvas, verify.hint(rule.feature, above), (x0 + 14, 94 + j * 18), 0.45, ORANGE)

    row_h = min(23, (h - HEAD_H - 34) // len(CLASSES))
    bar_x0, bar_x1 = x0 + 108, x0 + PANEL_W - 58
    for i, name in enumerate(CLASSES):
        y = HEAD_H + i * row_h
        p = 0.0 if probs is None else float(probs[i])
        is_top = probs is not None and i == int(np.argmax(probs))
        color = GREEN if is_top else BAR
        put(canvas, name, (x0 + 14, y + row_h - 8), 0.45, WHITE if probs is not None else GRAY)
        cv2.rectangle(canvas, (bar_x0, y + 3), (bar_x1, y + row_h - 3), BAR_BG, -1)
        if p > 0:
            cv2.rectangle(canvas, (bar_x0, y + 3), (bar_x0 + int((bar_x1 - bar_x0) * p), y + row_h - 3), color, -1)
        put(canvas, f"{p:4.0%}", (bar_x1 + 6, y + row_h - 8), 0.42, color if is_top else GRAY)

    put(canvas, status, (x0 + 14, h - 14), 0.42, YELLOW)


def main():
    ap = argparse.ArgumentParser(description="Live preview of a trained 1D-CNN")
    ap.add_argument("--tracker", default="mediapipe", choices=app_config.TRACKERS,
                    help="hand landmarks: MediaPipe or WiLoR-mini")
    ap.add_argument("--model", default=None, help="1D-CNN model file (default: config/app.yaml)")
    ap.add_argument("--force", action="store_true",
                    help="run even if the model was trained on other landmarks than --tracker gives")
    ap.add_argument("--rules", default=None,
                    help="rules file from verify.py --save (default: config/app.yaml; '' = none)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()

    cfg = app_config.load_app_config()
    model_path = args.model or app_config.default_model(cfg, args.tracker, "cnn")
    stream = load_stream(model_path)
    warning = app_config.check_model_landmarks(landmarks_from_info(stream.info), args.tracker, args.force)
    if warning:
        print(warning)
    rules_path = app_config.default_rules(cfg, args.tracker) if args.rules is None else (args.rules or None)
    rules_path, note = app_config.pick_rules(rules_path, args.tracker)
    if note:
        print(note)
    print(f"tracker {args.tracker}, model {app_config.shown(model_path)}, rules {app_config.shown(rules_path)}")
    checker = verify.LiveVerifier(verify.load_specs(rules_path)) if rules_path else None
    rules_on = checker is not None
    tracker = make_tracker(args.tracker)
    cam = open_camera(args.camera, args.width, args.height)
    # WiLoR is slower than the camera: read the camera on a thread, keep only the newest frame
    cap = LatestFrame(cam) if args.tracker == "wilor" else DirectFrame(cam)
    t_start = time.monotonic()
    frame_times = deque(maxlen=30)
    infer_ms = deque(maxlen=30)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame, t_cap = cap.read()
            if not ok:
                continue
            t = int((t_cap - t_start) * 1000)
            frame_times.append(t)
            size = (frame.shape[1], frame.shape[0])
            pose = tracker.detect(frame, t)
            x = features.normalize(pose, size)
            if checker is not None and pose.num_hands:
                checker.push(hands_px(pose, size), t)

            if pose.num_hands == 0:
                stream.push(x, t)
                probs = None
            else:
                t0 = time.perf_counter()
                probs = stream.predict_proba(x, t)
                infer_ms.append((time.perf_counter() - t0) * 1000)

            view = cv2.flip(frame, 1)             # mirror for display only, like collect.py
            draw_pose(view, pose, mirrored=True)
            h, w = view.shape[:2]
            canvas = np.full((h, w + PANEL_W, 3), 30, np.uint8)
            canvas[:, :w] = view
            fps = (len(frame_times) - 1) * 1000 / max(frame_times[-1] - frame_times[0], 1)
            ms = f"{np.mean(infer_ms):.1f} ms" if infer_ms else "-"
            status = f"{fps:4.1f} FPS  model {ms}  W={stream.window_ms}ms  rules {'on' if rules_on else 'off'}  R V Q"
            verdict = None
            if rules_on and probs is not None:
                verdict = checker.verify(CLASSES[int(np.argmax(probs))])
            draw_panel(canvas, w, probs, status, verdict)

            cv2.imshow(WINDOW, canvas)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), ord("Q"), KEY_ESC):
                break
            if k in (ord("r"), ord("R")):
                stream.reset()
                if checker is not None:
                    checker.reset()
            if k in (ord("v"), ord("V")) and checker is not None:
                rules_on = not rules_on
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
