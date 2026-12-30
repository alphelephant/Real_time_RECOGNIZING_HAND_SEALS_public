# WiLoR landmarks for recorded takes: data/raw/<stem>.mp4 -> data/landmarks_wilor/<stem>.npz.
"""
Run from the repo root, e.g. for one person:

    python src/extract_wilor.py --persons p02

collect.py records with MediaPipe and writes data/raw/<stem>.mp4 + data/landmarks/<stem>.npz;
this script then makes the WiLoR version of every take. The output has the same keys as the
MediaPipe file (t_ms, meta, left, right, left_world, right_world, left_score, right_score;
NaN = no hand), and t_ms is copied from it, so data/labels/<stem>.csv applies unchanged.
The conversion is src/perception_wilor.py's, the same as the live WiLoRTracker uses.

A take is skipped when its output exists and matches the MediaPipe file (same t_ms), so running
it again only does new or re-recorded takes; --overwrite redoes everything.

Speed (two hands): ~60-150 ms/frame per worker on a laptop RTX 4050; ~1.1 s/frame on the CPU
(--cpu), i.e. about 1.5-2 hours for one person's 45 takes. RTX 50xx (sm_120) needs torch
2.7.1 cu128 instead of 2.5.1 cu121 (README section 1); the GPU check below says so.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # src/, also in spawned workers
import perception_wilor  # noqa: E402
from config import LANDMARKS_DIR, RAW_DIR, ROOT  # noqa: E402

OUT_DIR = ROOT / "data" / "landmarks_wilor"

_pipe = None
_args = None


def _init(args):
    """Worker initialiser: load WiLoR-mini once per process."""
    global _pipe, _args
    _args = args
    _pipe = perception_wilor.load_pipeline("cpu" if args.cpu else None, fp16=not args.fp32)


def up_to_date(stem: str, out_dir: Path) -> bool:
    """The output exists and was made from the current recording (same frame times)."""
    out = out_dir / f"{stem}.npz"
    if not out.exists():
        return False
    with np.load(out) as a, np.load(LANDMARKS_DIR / f"{stem}.npz") as b:
        return np.array_equal(a["t_ms"], b["t_ms"])


def process(stem: str) -> str:
    import cv2
    import torch
    args = _args
    out_dir = Path(args.out)
    with np.load(LANDMARKS_DIR / f"{stem}.npz") as z:
        t_ms = z["t_ms"].copy()
        meta = json.loads(str(z["meta"]))
    n = len(t_ms)
    arr = {name: np.full((n, 21, 3), np.nan, np.float32) for name in ("left", "right", "left_world", "right_world")}
    arr["left_score"] = np.full(n, np.nan, np.float32)
    arr["right_score"] = np.full(n, np.nan, np.float32)
    d_frame, d_cls, d_conf, d_xyxy, d_ms = [], [], [], [], []

    cap = cv2.VideoCapture(str(RAW_DIR / f"{stem}.mp4"))
    i = 0
    t0 = time.perf_counter()
    while i < n:
        ok, frame = cap.read()
        if not ok:
            break
        img = frame if args.color == "bgr" else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = time.perf_counter()
        hands, (cls, conf, xyxy) = perception_wilor.frame_hands(_pipe, img, args.conf)
        d_ms.append(1000 * (time.perf_counter() - ts))
        for side, (image, world, score) in hands.items():
            name = "right" if side == 1 else "left"
            arr[name][i], arr[f"{name}_world"][i], arr[f"{name}_score"][i] = image, world, score
        d_frame.extend([i] * len(cls))
        d_cls.extend(cls.tolist())
        d_conf.extend(conf.tolist())
        d_xyxy.extend(xyxy.tolist())
        i += 1
    cap.release()
    if i != n:
        return f"{stem}: ERROR video has {i} frames, landmark file has {n}; not saved"

    cuda = torch.cuda.is_available() and not args.cpu
    meta.pop("mediapipe", None)
    meta.update({"landmarks": "wilor-mini", "detector_conf": args.conf, "color": args.color,
                 "dtype": "float16" if cuda and not args.fp32 else "float32",
                 "device": torch.cuda.get_device_name(0) if cuda else "cpu"})
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem}.npz"
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(tmp, t_ms=t_ms, meta=json.dumps(meta), **arr)
    os.replace(tmp, out_path)
    if args.diag:
        Path(args.diag).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(args.diag) / f"{stem}.npz", frame=np.array(d_frame, np.int32),
                            cls=np.array(d_cls, np.int8), conf=np.array(d_conf, np.float32),
                            xyxy=np.array(d_xyxy, np.float32).reshape(-1, 4), ms=np.array(d_ms, np.float32))
    both = np.mean(~np.isnan(arr["left"][:, 0, 0]) & ~np.isnan(arr["right"][:, 0, 0]))
    return f"{stem}: {n} frames, {time.perf_counter() - t0:.0f} s, both hands in {both:.0%} of frames"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--persons", nargs="+", help="e.g. p02 p03 (default: every take in data/raw)")
    ap.add_argument("--stems", nargs="*", help="only these takes, e.g. p02_rat_front_01")
    ap.add_argument("--workers", type=int, default=None,
                    help="processes, each with its own model (default 3 on the GPU, 1 on the CPU)")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU (slow; for GPUs torch 2.5 does not support)")
    ap.add_argument("--overwrite", action="store_true", help="redo takes whose output is up to date")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--diag", type=Path, default=None, help="also save every detector box per frame here")
    ap.add_argument("--conf", type=float, default=perception_wilor.DETECTOR_CONF, help="hand detector threshold")
    ap.add_argument("--color", choices=["bgr", "rgb"], default="bgr", help=argparse.SUPPRESS)  # rgb: experiments only
    ap.add_argument("--fp32", action="store_true", help="float32 on the GPU instead of float16")
    args = ap.parse_args()

    import torch
    if not args.cpu and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available (no NVIDIA GPU, power-saving mode, or a CPU build of torch). "
                         "Use --cpu to run on the CPU (about 1 s per frame).")
    if not args.cpu:
        # A GPU runs if the build has its architecture or an older one of the same major version
        # (e.g. sm_89 runs sm_86 code); a newer major (RTX 50xx: sm_120 vs at most sm_90) does not.
        major, minor = torch.cuda.get_device_capability(0)
        built = [tuple(map(int, (a[3:-1], a[-1]))) for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
        if not any(m == major and n <= minor for m, n in built):
            raise SystemExit(f"{torch.cuda.get_device_name(0)} (sm_{major}{minor}) is not supported by this torch "
                             f"build ({torch.__version__}, {', '.join(torch.cuda.get_arch_list())}). "
                             f"RTX 50xx needs torch 2.7.1 cu128 (README section 1); or use --cpu.")
    if args.workers is None:
        args.workers = 1 if args.cpu else 3

    if args.stems:
        stems = args.stems
    else:
        stems = sorted(p.stem for p in RAW_DIR.glob("*.mp4")
                       if args.persons is None or p.stem.split("_")[0] in args.persons)
    no_mp = [s for s in stems if not (LANDMARKS_DIR / f"{s}.npz").exists()]
    no_video = [s for s in stems if not (RAW_DIR / f"{s}.mp4").exists()]
    for s in no_mp:
        print(f"{s}: no data/landmarks/{s}.npz (t_ms comes from it), skipped")
    for s in no_video:
        print(f"{s}: no data/raw/{s}.mp4, skipped")
    stems = [s for s in stems if s not in no_mp and s not in no_video]
    todo = [s for s in stems if args.overwrite or not up_to_date(s, args.out)]
    if len(todo) < len(stems):
        print(f"{len(stems) - len(todo)} takes already up to date (use --overwrite to redo them)")
    if not todo:
        return
    device = "CPU" if args.cpu else torch.cuda.get_device_name(0)
    print(f"{len(todo)} takes on {device}, {args.workers} worker(s), output {args.out}", flush=True)

    t0 = time.perf_counter()
    if args.workers <= 1:
        _init(args)
        for k, s in enumerate(todo, 1):
            print(f"[{k}/{len(todo)}] {process(s)}", flush=True)
    else:
        with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
            for k, msg in enumerate(pool.imap_unordered(process, todo), 1):
                print(f"[{k}/{len(todo)}] {msg}", flush=True)
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
