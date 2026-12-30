# Compare MediaPipe (data/landmarks) and WiLoR (data/landmarks_wilor) landmarks on the same takes.
"""
Needs only numpy. Run from the repo root:
    python experiments/wilor/compare_landmarks.py [--md out.md]

Every take in --wilor that also has a MediaPipe file and a label file is compared.
"held" frames = frames labelled with the take's own item, minus IGNORE_MS at each end of the segment
(the same margin as dataset.ignore_mask), i.e. the hands are holding the seal still.

Metrics (per item, then grouped):
    both      fraction of held frames with both hands
    none      fraction of held frames with no hand
    order     among held frames with both hands, fraction where the right hand's wrist is to the right
              of the left hand's wrist in the image. The video is not mirrored, so the person's right hand
              normally appears on the image's left: a high value suggests swapped handedness
              (only a hint: in seals where the hands cross, it can be legitimately high)
    dup       (WiLoR only) fraction of held frames where the detector found two boxes of the same side
              and none of the other: two hands seen, one dropped by the one-per-side rule
    jitter    median |x[t+1] - 2 x[t] + x[t-1]| over joints, in units of palm length (wrist to middle-finger
              base), on held frames: noise on a hand that should be still. Same frames for both sources
    agree     median distance between the two sources' joints for the same hand, palm lengths
              (sanity check of the conversion; large only if the models disagree)
    z ratio   median |z| of WiLoR / median |z| of MediaPipe (both in x units): is the depth on a similar scale
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
IGNORE_MS = 300
WRIST, MIDDLE_BASE = 0, 9
OVERLAP = ["tiger", "ram", "snake", "boar", "monkey"]


def load_segments(path: Path):
    with open(path, newline="") as f:
        return [(int(r["start_ms"]), int(r["end_ms"]), r["label"]) for r in csv.DictReader(f)]


def held_mask(t: np.ndarray, segments, item: str) -> np.ndarray:
    m = np.zeros(len(t), bool)
    for s, e, lab in segments:
        if lab == item:
            m |= (t >= s + IGNORE_MS) & (t < e - IGNORE_MS)
    return m


def pixels(arr: np.ndarray, w: int, h: int) -> np.ndarray:
    return arr.astype(np.float64) * np.array([w, h, w])


def palm(hand: np.ndarray) -> np.ndarray:
    """(N, 21, 3) pixels -> (N,) palm length from x, y."""
    return np.linalg.norm(hand[:, MIDDLE_BASE, :2] - hand[:, WRIST, :2], axis=1)


def jitter(hand: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-frame second-difference magnitude (palm lengths) for frames t with t-1, t, t+1 all in mask and present."""
    ok = mask & ~np.isnan(hand[:, 0, 0])
    idx = np.flatnonzero(ok[1:-1] & ok[:-2] & ok[2:]) + 1
    if not len(idx):
        return np.array([])
    acc = hand[idx + 1, :, :2] - 2 * hand[idx, :, :2] + hand[idx - 1, :, :2]
    return np.median(np.linalg.norm(acc, axis=2), axis=1) / palm(hand[idx])


def take_stats(stem: str, mp_dir: Path, wl_dir: Path, labels_dir: Path, diag_dir: Path):
    item = stem.split("_")[1]
    segs = load_segments(labels_dir / f"{stem}.csv")
    src = {}
    for name, d in (("mp", mp_dir), ("wl", wl_dir)):
        with np.load(d / f"{stem}.npz") as z:
            meta = json.loads(str(z["meta"]))
            w, h = meta["image_w"], meta["image_h"]
            src[name] = {"t": z["t_ms"], "L": pixels(z["left"], w, h), "R": pixels(z["right"], w, h),
                         "Lz": z["left"][:, :, 2], "Rz": z["right"][:, :, 2]}
    t = src["mp"]["t"]
    assert np.array_equal(t, src["wl"]["t"]), stem
    held = held_mask(t, segs, item)
    if not held.any():
        return None
    st = {"item": item, "stem": stem, "n": int(held.sum())}
    for name, s in src.items():
        hasL, hasR = ~np.isnan(s["L"][:, 0, 0]), ~np.isnan(s["R"][:, 0, 0])
        both = held & hasL & hasR
        st[f"{name}_both"] = both.sum()
        st[f"{name}_none"] = (held & ~hasL & ~hasR).sum()
        st[f"{name}_order"] = (s["R"][both, WRIST, 0] > s["L"][both, WRIST, 0]).sum()
        st[f"{name}_jit"] = np.concatenate([jitter(s["L"], held), jitter(s["R"], held)])
    # agreement and z scale on frames where both sources have the same hand
    agree, zr_mp, zr_wl = [], [], []
    for side in ("L", "R"):
        a, b = src["mp"][side], src["wl"][side]
        ok = held & ~np.isnan(a[:, 0, 0]) & ~np.isnan(b[:, 0, 0])
        if ok.any():
            d = np.linalg.norm(a[ok, :, :2] - b[ok, :, :2], axis=2).mean(axis=1) / palm(a[ok])
            agree.append(d)
            zr_mp.append(np.abs(src["mp"][side + "z"][ok, 1:]).ravel())
            zr_wl.append(np.abs(src["wl"][side + "z"][ok, 1:]).ravel())
    st["agree"] = np.concatenate(agree) if agree else np.array([])
    st["z_mp"] = np.concatenate(zr_mp) if zr_mp else np.array([])
    st["z_wl"] = np.concatenate(zr_wl) if zr_wl else np.array([])
    diag = diag_dir / f"{stem}.npz"
    st["dup"] = 0
    if diag.exists():
        with np.load(diag) as z:
            fr, cls = z["frame"], z["cls"]
        for i in np.flatnonzero(held):
            c = cls[fr == i]
            if len(c) >= 2 and len(set(c.tolist())) == 1:
                st["dup"] += 1
    return st


def summarise(rows: list[dict]) -> dict:
    n = sum(r["n"] for r in rows)
    out = {"takes": len(rows), "frames": n}
    for s in ("mp", "wl"):
        both = sum(r[f"{s}_both"] for r in rows)
        out[f"{s}_both"] = both / n
        out[f"{s}_none"] = sum(r[f"{s}_none"] for r in rows) / n
        out[f"{s}_order"] = sum(r[f"{s}_order"] for r in rows) / both if both else np.nan
        j = np.concatenate([r[f"{s}_jit"] for r in rows])
        out[f"{s}_jit"] = float(np.median(j)) if len(j) else np.nan
    out["dup"] = sum(r["dup"] for r in rows) / n
    a = np.concatenate([r["agree"] for r in rows])
    out["agree"] = float(np.median(a)) if len(a) else np.nan
    zm, zw = np.concatenate([r["z_mp"] for r in rows]), np.concatenate([r["z_wl"] for r in rows])
    out["z_ratio"] = float(np.median(zw) / np.median(zm)) if len(zm) else np.nan
    return out


COLS = [("takes", "takes", "{:d}"), ("frames", "held frames", "{:d}"),
        ("mp_both", "both MP", "{:.0%}"), ("wl_both", "both WiLoR", "{:.0%}"),
        ("mp_none", "none MP", "{:.0%}"), ("wl_none", "none WiLoR", "{:.0%}"),
        ("mp_order", "order MP", "{:.0%}"), ("wl_order", "order WiLoR", "{:.0%}"), ("dup", "dup WiLoR", "{:.0%}"),
        ("mp_jit", "jitter MP", "{:.3f}"), ("wl_jit", "jitter WiLoR", "{:.3f}"),
        ("agree", "agree", "{:.2f}"), ("z_ratio", "z ratio", "{:.2f}")]


def table(groups: dict[str, dict]) -> str:
    head = "| group | " + " | ".join(c[1] for c in COLS) + " |"
    sep = "|-" * (len(COLS) + 1) + "|"
    lines = [head, sep]
    for g, s in groups.items():
        cells = []
        for key, _, fmt in COLS:
            v = s[key]
            cells.append("–" if isinstance(v, float) and np.isnan(v) else fmt.format(v))
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mp", type=Path, default=ROOT / "data" / "landmarks")
    ap.add_argument("--wilor", type=Path, default=ROOT / "data" / "landmarks_wilor")
    ap.add_argument("--labels", type=Path, default=ROOT / "data" / "labels")
    ap.add_argument("--diag", type=Path, default=Path(__file__).resolve().parent / "diag")
    ap.add_argument("--md", type=Path, help="also write the tables to this markdown file")
    args = ap.parse_args()

    rows = []
    for p in sorted(args.wilor.glob("*.npz")):
        if (args.mp / p.name).exists() and (args.labels / f"{p.stem}.csv").exists():
            r = take_stats(p.stem, args.mp, args.wilor, args.labels, args.diag)
            if r is not None:
                rows.append(r)
    by_item = defaultdict(list)
    for r in rows:
        by_item[r["item"]].append(r)
    by_person = defaultdict(list)
    for r in rows:
        by_person[r["stem"].split("_")[0]].append(r)
    overlap = [r for r in rows if r["item"] in OVERLAP]
    rest = [r for r in rows if r["item"] not in OVERLAP]

    groups = {}
    if overlap:
        groups["**overlap seals**"] = summarise(overlap)
    if rest:
        groups["**other items**"] = summarise(rest)
    groups["**all**"] = summarise(rows)
    for p, rs in sorted(by_person.items()):
        groups[f"all, {p}"] = summarise(rs)
    order = OVERLAP + sorted(k for k in by_item if k not in OVERLAP)
    for k in order:
        if k in by_item:
            groups[k] = summarise(by_item[k])
    text = table(groups)
    print(text)
    if args.md:
        args.md.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
