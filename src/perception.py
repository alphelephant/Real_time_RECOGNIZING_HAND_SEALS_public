# MediaPipe hand landmark extraction: image -> HandPose (two hands, consistent left/right handling).
"""
Convention for the whole project: frames go to HandTracker exactly as the camera gives them
(NOT mirrored), and everything stored (video, landmarks) is in that camera view.
Left / right is MediaPipe's handedness label, used as-is. If it gives both hands the same
label, only the more confident hand is kept (a HandPose holds one left and one right hand).
"""
from pathlib import Path

import cv2
import numpy as np

from config import HAND_LANDMARKER_PATH
from schema import HandPose

# MediaPipe's HandLandmarksConnections.HAND_CONNECTIONS, written out so that draw_pose works
# without importing mediapipe (it is imported only by HandTracker).
HAND_CONNECTIONS = [(0, 1), (0, 5), (0, 17), (1, 2), (2, 3), (3, 4), (5, 6), (5, 9), (6, 7), (7, 8), (9, 10),
                    (9, 13), (10, 11), (11, 12), (13, 14), (13, 17), (14, 15), (15, 16), (17, 18), (18, 19),
                    (19, 20)]


class HandTracker:
    """Wraps MediaPipe HandLandmarker in VIDEO mode (tracks hands across frames)."""

    def __init__(
        self,
        model_path: Path = HAND_LANDMARKER_PATH,
        num_hands: int = 2,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        from mediapipe.tasks.python import BaseOptions, vision
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray, t_ms: int) -> HandPose:
        """Detect hands in a BGR camera frame (not mirrored). t_ms is kept as-is in the returned HandPose."""
        import mediapipe as mp
        # MediaPipe requires strictly increasing timestamps.
        ts = max(int(t_ms), self._last_ts + 1)
        self._last_ts = ts
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect_for_video(image, ts)

        hands = []
        for lms, world, handed in zip(result.hand_landmarks, result.hand_world_landmarks, result.handedness):
            hands.append({
                "side": handed[0].category_name,  # "Left" / "Right"
                "score": float(handed[0].score),
                "lm": np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32),
                "world": np.array([[p.x, p.y, p.z] for p in world], dtype=np.float32),
            })

        # MediaPipe's labels are trusted. Same label twice: the more confident hand wins the slot.
        hands.sort(key=lambda h: h["score"])
        pose = HandPose(t_ms=int(t_ms))
        for h in hands:
            if h["side"] == "Left":
                pose.left, pose.left_world, pose.left_score = h["lm"], h["world"], h["score"]
            else:
                pose.right, pose.right_world, pose.right_score = h["lm"], h["world"], h["score"]
        return pose

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_tracker(kind: str):
    """Live hand tracker by name (config.LANDMARK_SOURCES): "mediapipe" -> HandTracker,
    "wilor" -> perception_wilor.WiLoRTracker. Both have detect(frame_bgr, t_ms) and close()."""
    if kind == "wilor":
        from perception_wilor import WiLoRTracker     # torch + WiLoR-mini only when used
        return WiLoRTracker()
    if kind != "mediapipe":
        raise ValueError(f"Unknown tracker {kind!r}")
    if not HAND_LANDMARKER_PATH.exists():
        raise SystemExit(f"Model file not found: {HAND_LANDMARKER_PATH}")
    return HandTracker()


LEFT_COLOR = (0, 165, 255)   # orange (BGR)
RIGHT_COLOR = (255, 200, 0)  # cyan-ish


def draw_pose(image: np.ndarray, pose: HandPose, mirrored: bool = False) -> None:
    """Draw both hands' skeletons on image in place. Left = orange, right = cyan.

    mirrored=True: image is the horizontally flipped camera frame (display only), so x is flipped too.
    """
    h, w = image.shape[:2]
    for lm, color, tag in ((pose.left, LEFT_COLOR, "L"), (pose.right, RIGHT_COLOR, "R")):
        if lm is None:
            continue
        pts = [(int(((1 - x) if mirrored else x) * w), int(y * h)) for x, y, _ in lm]
        for a, b in HAND_CONNECTIONS:
            cv2.line(image, pts[a], pts[b], color, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(image, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(image, tag, (pts[0][0] - 8, pts[0][1] + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
