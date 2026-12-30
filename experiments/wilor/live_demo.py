# WiLoR-mini on the webcam: hand boxes (and keypoints) drawn live, with timings, to judge latency.
"""
Run from the repo root (needs WiLoR-mini, README section 1):
    python experiments/wilor/live_demo.py

Keys:
    ESC / Q   quit
    P         pipeline: full (detector + WiLoR keypoints) / box (detector only)
    K         keypoints on / off (full mode)
    M         mirror the display on / off (the model always sees the raw frame)

Panel:
    det     hand detector (YOLO) time per frame
    pose    WiLoR keypoint time per frame (all hands together)
    fps     frames shown per second
    lag     capture -> shown, measured on this PC: camera exposure and USB transfer
            (usually a few tens of ms) are not included
The camera is read on its own thread that keeps only the newest frame, so a slow model
skips frames instead of falling further and further behind.
"""
import argparse
import sys
import threading
import time

import cv2
import numpy as np
import torch

BOX_COLOR = {1: (60, 60, 255), 0: (255, 140, 40)}       # BGR: right red, left blue
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


class LatestFrame:
    """Reads the camera on a background thread; get() returns the newest (frame, capture time)."""

    def __init__(self, index: int, width: int, height: int):
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        for backend in backends:
            self.cap = cv2.VideoCapture(index, backend)
            if self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, frame = self.cap.read()
                if ok:
                    break
            self.cap.release()
        else:
            raise SystemExit(f"Cannot open camera {index}")
        self.frame, self.t, self.n = frame, time.perf_counter(), 1
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.t, self.n = frame, time.perf_counter(), self.n + 1

    def get(self):
        with self.lock:
            return self.frame, self.t, self.n

    def close(self):
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()


def detect(pipe, img: np.ndarray, conf: float):
    """(boxes (n, 4) xyxy, is_right (n,), score (n,)) from WiLoR-mini's hand detector."""
    det = pipe.hand_detector(img, conf=conf, verbose=False)[0]
    b = det.boxes
    return (b.xyxy.cpu().numpy().astype(np.float64), b.cls.cpu().numpy().astype(int),
            b.conf.cpu().numpy())


def draw(view, boxes, is_right, score, keypoints, mirror: bool):
    w = view.shape[1]
    fx = (lambda x: w - 1 - x) if mirror else (lambda x: x)
    for i in range(len(boxes)):
        col = BOX_COLOR[int(is_right[i])]
        x0, y0, x1, y1 = boxes[i]
        x0, x1 = sorted((fx(x0), fx(x1)))
        cv2.rectangle(view, (int(x0), int(y0)), (int(x1), int(y1)), col, 2)
        text = f"{'R' if is_right[i] else 'L'} {score[i]:.2f}"
        cv2.putText(view, text, (int(x0), int(y0) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        if keypoints is not None:
            k = [(int(fx(x)), int(y)) for x, y in keypoints[i]]
            for a, c in EDGES:
                cv2.line(view, k[a], k[c], col, 2)
            for p in k:
                cv2.circle(view, p, 3, (255, 255, 255), -1)


def panel(view, lines):
    h = 22 * len(lines) + 10
    cv2.rectangle(view, (0, 0), (260, h), (0, 0, 0), -1)
    for i, s in enumerate(lines):
        cv2.putText(view, s, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--conf", type=float, default=0.3, help="hand detector threshold (WiLoR-mini default 0.3)")
    ap.add_argument("--cpu", action="store_true", help="run on CPU even if CUDA is available")
    ap.add_argument("--fp32", action="store_true", help="float32 instead of float16 (CUDA)")
    args = ap.parse_args()

    from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline
    cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device("cuda" if cuda else "cpu")
    dtype = torch.float16 if cuda and not args.fp32 else torch.float32
    if not cuda and not args.cpu:
        print("CUDA not available (power saving mode?): running on CPU, expect it to be slow")
    print(f"loading WiLoR-mini on {device} ({dtype}) ...")
    pipe = WiLorHandPose3dEstimationPipeline(device=device, dtype=dtype, verbose=False)
    gpu = torch.cuda.get_device_name(0) if cuda else "CPU"

    cam = LatestFrame(args.camera, args.width, args.height)
    full, show_kp, mirror = True, True, True
    last_n = 0
    t_det = t_pose = 0.0
    shown = []                                         # display times, for fps
    lags = []
    win = "WiLoR-mini live"
    # Without WINDOW_NORMAL, imshow makes a fixed-size (autosize) window that does not scale when
    # maximised; KEEPRATIO keeps the 4:3 picture undistorted.
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(win, args.width, args.height)
    try:
        while True:
            frame, t_cap, n = cam.get()
            if n == last_n:                            # no new frame yet
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
                continue
            last_n = n
            # BGR as read: the WiLoR model flips channels itself and ultralytics expects BGR numpy
            # images. (The WiLoR-mini README passes RGB; on our videos BGR detects more and jitters less.)
            img = frame

            t0 = time.perf_counter()
            boxes, is_right, score = detect(pipe, img, args.conf)
            if cuda:
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            keypoints = None
            if full and len(boxes):
                out = pipe.predict_with_bboxes(img, boxes, is_right.astype(float).tolist())
                keypoints = [o["wilor_preds"]["pred_keypoints_2d"][0] for o in out]
            t2 = time.perf_counter()
            t_det = 0.9 * t_det + 0.1 * (t1 - t0) if t_det else t1 - t0
            t_pose = 0.9 * t_pose + 0.1 * (t2 - t1) if full and len(boxes) else 0.0

            view = cv2.flip(frame, 1) if mirror else frame.copy()
            draw(view, boxes, is_right, score, keypoints if show_kp else None, mirror)
            now = time.perf_counter()
            shown = [t for t in shown if now - t < 1.0] + [now]
            lags = (lags + [now - t_cap])[-30:]
            panel(view, [
                f"{gpu}",
                f"mode {'full' if full else 'box'}   hands {len(boxes)}",
                f"det  {1000 * t_det:5.1f} ms",
                f"pose {1000 * t_pose:5.1f} ms" if full else "pose  off",
                f"fps  {len(shown):5d}",
                f"lag  {1000 * np.mean(lags):5.1f} ms",
                "P mode  K keypoints  M mirror  Q quit",
            ])
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("p"):
                full = not full
            elif key == ord("k"):
                show_kp = not show_kp
            elif key == ord("m"):
                mirror = not mirror
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
