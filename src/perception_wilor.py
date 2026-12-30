# WiLoR-mini hand landmark extraction: image -> HandPose, a drop-in for perception.HandTracker.
"""
Needs WiLoR-mini and torch (README section 1). The landmarks follow schema.HandPose, the same conversion that
src/extract_wilor.py uses for data/landmarks_wilor/ (so models trained on
those files see the same numbers live):

    x, y   pred_keypoints_2d / (image width, height)
    z      (Z_j - Z_wrist) * f / Z_wrist / width: depth relative to the wrist, in x units
           (Z = camera-space depth of pred_keypoints_3d + pred_cam_t_full, f = scaled_focal_length)
    world  pred_keypoints_3d - wrist, metres
    score  hand detector confidence

Left / right is the detector's class (on the raw, not mirrored, frame). Several boxes of one
side: the most confident is kept. Frames go in as BGR, as the camera gives them: the WiLoR model
flips the channels itself and ultralytics reads numpy images as BGR (the WiLoR-mini README's RGB
is wrong for this model).
"""
import os

import numpy as np

from schema import HandPose

DETECTOR_CONF = 0.3          # WiLoR-mini's default


def load_pipeline(device: str | None = None, fp16: bool = True):
    """WiLoR-mini pipeline (detector + WiLoR) on CUDA if available."""
    # torch >= 2.6 loads with weights_only=True by default, which fails on the hand detector
    # (ultralytics 8.1.34 pickles the whole model into detector.pt). Both files come from the
    # WiLoR-mini Hugging Face repo; this only changes calls that do not pass weights_only, and
    # older torch ignores it. Needed for RTX 50xx, whose torch (>= 2.7, cu128) is newer.
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch
    from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" and fp16 else torch.float32
    return WiLorHandPose3dEstimationPipeline(device=torch.device(device), dtype=dtype, verbose=False)


def convert(pred: dict, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """One hand's wilor_preds -> (image landmarks (21, 3), world landmarks (21, 3)), float32."""
    kp2d = pred["pred_keypoints_2d"][0].astype(np.float64)
    kp3d = pred["pred_keypoints_3d"][0].astype(np.float64)
    cam = pred["pred_cam_t_full"][0].astype(np.float64)
    f = float(np.asarray(pred["scaled_focal_length"]).reshape(-1)[0])
    z_cam = kp3d[:, 2] + cam[2]
    image = np.column_stack([kp2d[:, 0] / w, kp2d[:, 1] / h, (z_cam - z_cam[0]) * f / z_cam[0] / w])
    world = kp3d - kp3d[0]
    return image.astype(np.float32), world.astype(np.float32)


def detect_boxes(pipe, img: np.ndarray, conf: float = DETECTOR_CONF):
    """Every detector box: (cls (n,) 0 left / 1 right, conf (n,), xyxy (n, 4) pixels)."""
    det = pipe.hand_detector(img, conf=conf, verbose=False)[0].boxes
    return (det.cls.cpu().numpy().astype(int), det.conf.cpu().numpy().astype(np.float64),
            det.xyxy.cpu().numpy().astype(np.float64))


def frame_hands(pipe, img: np.ndarray, conf: float = DETECTOR_CONF):
    """Detector + WiLoR on one BGR frame.

    Returns (hands, boxes): hands maps side (0 left, 1 right) -> (image, world, score), one
    per side (the most confident box); boxes = detect_boxes() output, before that choice.
    """
    cls, score, xyxy = detect_boxes(pipe, img, conf)
    keep = [int(np.flatnonzero(cls == side)[np.argmax(score[cls == side])])
            for side in (0, 1) if (cls == side).any()]
    hands = {}
    if keep:
        out = pipe.predict_with_bboxes(img, xyxy[keep], cls[keep].astype(float).tolist())
        h, w = img.shape[:2]
        for k, o in zip(keep, out):
            image, world = convert(o["wilor_preds"], w, h)
            hands[int(cls[k])] = (image, world, float(score[k]))
    return hands, (cls, score, xyxy)


class WiLoRTracker:
    """Same interface as perception.HandTracker: detect(frame_bgr, t_ms) -> HandPose, close().

    Every frame is estimated on its own (no tracking between frames, unlike MediaPipe's VIDEO mode).
    """

    def __init__(self, device: str | None = None, fp16: bool = True, conf: float = DETECTOR_CONF):
        self.pipe = load_pipeline(device, fp16)
        self.conf = conf

    def detect(self, frame_bgr: np.ndarray, t_ms: int) -> HandPose:
        hands, _ = frame_hands(self.pipe, frame_bgr, self.conf)
        pose = HandPose(t_ms=int(t_ms))
        for side, (image, world, score) in hands.items():
            if side == 1:
                pose.right, pose.right_world, pose.right_score = image, world, score
            else:
                pose.left, pose.left_world, pose.left_score = image, world, score
        return pose

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
