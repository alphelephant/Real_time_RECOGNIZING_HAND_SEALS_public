"""Leave-one-person-out test of the 1D-CNN (report, Table III).

WiLoR and MediaPipe landmarks, 0.5 s window and single frame, 5 test persons, 3 seeds = 60 models.
Each model is trained on the other four persons for 5 epochs with the settings of its tracker's demo model.
All models of a seed and window are trained together in one process (cnn.fit_many).

    python experiments/evaluation/leave_one_person_out.py             # about 3 minutes on an RTX 4050 laptop
    python experiments/evaluation/leave_one_person_out.py --seeds 0

Writes results/leave_one_person_out.csv (one row per model) and prints the mean and standard deviation
over persons.
"""
import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import cnn  # noqa: E402
from config import LANDMARK_SOURCES  # noqa: E402

PERSONS = ["p01", "p02", "p03", "p04", "p06"]        # p05 recorded only 3 takes
WINDOWS = {"0.5 s": 500, "single frame": 50}
EPOCHS = 5
BASE = cnn.TrainConfig(negatives=2, negative_modes="keep_first,keep_second,far,swap", side_lone_ignore=1,
                       drop_hand_prob=0.0, epochs=EPOCHS)
CONFIGS = {"mediapipe": BASE, "wilor": replace(BASE, lone_sources="all", two_hand_seals="all", lone_whole=1)}   # the order affects the random draws
METRICS = ("macro_f1", "accuracy", "transition_errors")


def prepare(seed: int) -> dict:
    """{(input, tracker, test person): (training windows, test windows)}"""
    data = {}
    for tracker, cfg in CONFIGS.items():
        cfg = replace(cfg, seed=seed)
        seqs = cnn._load(cfg, PERSONS, LANDMARK_SOURCES[tracker])
        for name, ms in WINDOWS.items():
            c = replace(cfg, window_ms=ms)
            for p in PERSONS:
                train = cnn._windows(seqs, [q for q in PERSONS if q != p], c, True)
                test = cnn.build_windows(cnn._chosen(seqs, [p], c, False, cnn.ANGLES), ms, c.hz)
                assert p not in set(train.person) and set(test.person) == {p}
                data[name, tracker, p] = train, test
    return data


def score(model, test, device: str) -> dict:
    pred = cnn.predict_windows(model.to(device), test, device).argmax(1)
    ok = ~test.ignore
    same = cnn.merge_transition(pred) == cnn.merge_transition(test.y)        # 15 classes
    return {"macro_f1": cnn.macro_f1(test.y, pred, test.ignore), "accuracy": float(same[ok].mean()),
            "transition_errors": cnn.seal_fp_on_transition(test.y, pred, test.ignore), "frames": int(ok.sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--out", type=Path, default=ROOT / "results/leave_one_person_out.csv")
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available; use --device cpu")

    rows = []
    with ThreadPoolExecutor(1) as pool:                 # the next seed's data is prepared while the GPU trains
        waiting = [pool.submit(prepare, s) for s in args.seeds[:1]]
        for i, seed in enumerate(args.seeds):
            data = waiting.pop().result()
            if i + 1 < len(args.seeds):
                waiting.append(pool.submit(prepare, args.seeds[i + 1]))
            for name, ms in WINDOWS.items():
                keys = [k for k in data if k[0] == name]
                models, _ = cnn.fit_many([data[k][0] for k in keys], replace(BASE, seed=seed, window_ms=ms), EPOCHS,
                                         args.device, seed=seed)
                for k, model in zip(keys, models):
                    rows.append({"tracker": k[1], "input": name, "test_person": k[2], "seed": seed,
                                 **score(model, data[k][1], args.device)})
                print(f"seed {seed}, {name}: {len(keys)} models done", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    for tracker in CONFIGS:
        for name in WINDOWS:
            text = []
            for m in METRICS:
                v = [np.mean([r[m] for r in rows if (r["tracker"], r["input"], r["test_person"]) == (tracker, name, p)])
                     for p in PERSONS]
                text.append(f"{m} {np.mean(v):.3f} +- {np.std(v, ddof=1):.3f}")
            print(f"{tracker:9s} {name:12s} " + ", ".join(text))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
