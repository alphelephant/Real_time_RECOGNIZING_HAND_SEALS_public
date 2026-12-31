"""Share of held-seal frames in which both hands were found, per person and tracker (report, Table I).

    python experiments/evaluation/hand_detection.py

Writes results/hand_detection.csv. Needs only numpy.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEALS = {"rat", "ox", "tiger", "hare", "dragon", "snake", "horse", "ram", "monkey", "bird", "dog", "boar"}


def both_hands(path: Path) -> np.ndarray:
    with np.load(path) as z:
        return ~(np.isnan(z["left"]).any((1, 2)) | np.isnan(z["right"]).any((1, 2)))


count = defaultdict(lambda: np.zeros(5, int))       # takes, frames, held frames, both hands: MediaPipe, WiLoR
for label_file in sorted((ROOT / "data/labels").glob("*.csv")):
    stem = label_file.stem
    with np.load(ROOT / "data/landmarks" / f"{stem}.npz") as z:
        t = z["t_ms"]
    held = np.zeros(len(t), bool)
    with label_file.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["label"] in SEALS:
                held |= (t >= int(r["start_ms"])) & (t < int(r["end_ms"]))
    found = [int((both_hands(ROOT / "data" / d / f"{stem}.npz") & held).sum()) for d in ("landmarks", "landmarks_wilor")]
    for key in (stem.split("_")[0], "all"):
        count[key] += [1, len(t), held.sum(), *found]

out = ROOT / "results/hand_detection.csv"
out.parent.mkdir(exist_ok=True)
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["person", "takes", "frames", "held_seal_frames", "mediapipe_both_hands", "wilor_both_hands"])
    for p in sorted(count, key=lambda p: (p == "all", p)):
        takes, frames, n, mp, wl = count[p]
        w.writerow([p, takes, frames, n, f"{mp / n:.3f}", f"{wl / n:.3f}"])
print(out.read_text(encoding="utf-8"))
