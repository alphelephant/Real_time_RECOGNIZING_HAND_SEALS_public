"""Leave-one-person-out simulation of the coaching score (report, Sec. V-C).

For each test person, the verifier rules, placement ranges and hand shape ranges are fitted on the
other persons' takes; the test person's held seal frames are then scored like the app does
(median features of the last 400 ms), with the classifier probability fixed at 1. Three inputs:

    correct   the recorded hands
    up        the right hand moved up by one palm length
    apart     the right hand moved one palm length further from the left hand

It also prints the near-miss table (report, Table III): share of frames scoring 75 or more, without
and with the worst-rule term and the hand shape cap, on frames changed by verify.near_misses().
These are scored frame by frame (no 400 ms median).

Usage (in the project environment):
    python experiments/coaching/simulate_coaching.py

Needs only numpy and PyYAML; takes a few minutes on a CPU.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
ap.add_argument("--persons", default="p01,p02,p03,p04,p06")
ap.add_argument("--landmarks", default="landmarks_wilor")
args = ap.parse_args()
sys.path.insert(0, str(args.repo.resolve() / "src"))

import coach   # noqa: E402
import verify  # noqa: E402
from config import SEALS  # noqa: E402

ANGLES = ("front", "left", "right")
CONDITIONS = ("correct", "up", "apart")
NAMES = verify.feature_names()
COL = {n: i for i, n in enumerate(NAMES)}


def perturb(hands, how):
    """(N, 2, 21, 3) pixels -> changed copy."""
    h = hands.copy()
    if how == "correct":
        return h
    with np.errstate(invalid="ignore"):
        palm = np.linalg.norm(h[:, :, 9, :2] - h[:, :, verify.WRIST, :2], axis=2).mean(1)  # NaN unless both
        both = ~np.isnan(palm)
        if how == "up":
            h[both, 1, :, 1] -= palm[both][:, None]
        else:
            d = h[both, 1][:, verify.PALM, :2].mean(1) - h[both, 0][:, verify.PALM, :2].mean(1)
            n = np.linalg.norm(d, axis=1, keepdims=True)
            d = np.where(n > 1e-6, d / np.maximum(n, 1e-6), np.array([1.0, 0.0]))
            h[both, 1, :, :2] += (d * palm[both][:, None])[:, None, :]
    return h


def detail(spec, med):
    """The same (detail, values) as LiveVerifier.verify() / values()."""
    if spec is None or not spec.rules:
        return [], []
    values = [float(med[COL[r.feature]]) for r in spec.rules]
    return [(r, float(r.outside(np.array([v]))[0]), bool(v > r.hi))
            for r, v in zip(spec.rules, values)], values


def score_take(take, how, rules, place, shape):
    """Scores of the take's held frames (perturbed inputs: only frames with both hands)."""
    hands = perturb(take.hands, how)
    seen = ~np.isnan(take.hands[:, :, verify.WRIST, 0])
    feats = verify.frame_features(hands)[0]
    any_hand = seen.any(1)
    wanted = verify.held(take) & (seen.all(1) if how != "correct" else True)
    out = []
    for i in np.flatnonzero(wanted):
        window = any_hand & (take.t_ms >= take.t_ms[i] - coach.VERIFIER_WINDOW_MS) & (take.t_ms <= take.t_ms[i])
        with np.errstate(all="ignore"):
            med = np.nanmedian(feats[window], axis=0)
        seal = take.item
        d, v = detail(rules.get(seal), med)
        extra = [None if s.get(seal) is None else detail(s[seal], med) for s in (place, shape)]
        s = coach.score(d, v, 1.0, *extra)
        if s is not None:
            out.append(s.total)
    return out


def run(takes, rules, place, shape, result):
    for t in takes:
        if t.item in SEALS:
            for how in CONDITIONS:
                result[how][t.item] += score_take(t, how, rules, place, shape)


SAMPLES = (("correct seal", None), ("one finger wrong", "finger"), ("fingertip lifted", "lift"),
           ("one hand turned", "rotate"), ("hand of another seal", "swap"))


def near_miss_run(takes, rules, place, shape, result, seed=0):
    """Fills result[(sample, "before" / "after")] with the frame scores of the test person's takes."""
    rng = np.random.default_rng(seed)
    w_worst = coach.W_WORST
    for t in takes:
        if t.item not in SEALS:
            continue
        donors = verify.donor_pool(takes, t.item)
        for label, mode in SAMPLES:
            hands = t.hands[verify.held(t)] if mode is None else verify.near_misses(t, mode, rng, donors)
            if not len(hands):
                continue
            for med in verify.frame_features(hands)[0]:
                d, v = detail(rules.get(t.item), med)
                extra = [None if x.get(t.item) is None else detail(x[t.item], med) for x in (place, shape)]
                for when in ("before", "after"):
                    coach.W_WORST = 0.0 if when == "before" else w_worst
                    s = coach.score(d, v, 1.0, extra[0], None if when == "before" else extra[1])
                    if s is not None:
                        result[label, when].append(s.total)
    coach.W_WORST = w_worst


def near_miss_table(result):
    print("\n== near misses, share scoring >=75 (leave one person out)")
    print(f"{'sample':24s}{'frames':>8s}{'before':>9s}{'after':>9s}")
    for label, _ in SAMPLES:
        b, a = (np.round(result[label, w]) for w in ("before", "after"))
        print(f"{label:24s}{len(a):8d}{np.mean(b >= 75):9.1%}{np.mean(a >= 75):9.1%}")


def table(title, result):
    print(f"\n== {title}")
    print(f"{'input':10s}{'frames':>8s}{'>=85':>8s}{'>=75':>8s}")
    for how in CONDITIONS:
        s = np.round(np.concatenate([np.array(v) for v in result[how].values()]))
        print(f"{how:10s}{len(s):8d}{np.mean(s >= 85):8.1%}{np.mean(s >= 75):8.1%}")
    print("share >=85 by seal: " + " ".join(f"{h:>8s}" for h in CONDITIONS))
    for seal in SEALS:
        row = [np.round(result[h][seal]) for h in CONDITIONS]
        print(f"{seal:20s}" + " ".join(f"{np.mean(r >= 85):8.0%}" if len(r) else "       -" for r in row))


def main():
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    persons = args.persons.split(",")
    takes = verify.load_takes(persons, args.repo / "data" / args.landmarks,
                              args.repo / "data" / "labels")
    per_seal = verify.load_per_seal(args.repo / "config" / "verify_rules.yaml")

    held_out = {h: defaultdict(list) for h in CONDITIONS}
    near = defaultdict(list)
    for test in persons:
        train = [t for t in takes if t.person != test]
        rules, _ = verify.fit_specs(train, ANGLES, log=lambda *_: None, margin=2.0, per_seal=per_seal)
        tested = [t for t in takes if t.person == test]
        place, shape = coach.fit_placement(train), coach.fit_shape(train)
        run(tested, rules, place, shape, held_out)
        near_miss_run(tested, rules, place, shape, near)
        print(f"done: test person {test}", flush=True)
    table("leave one person out, rules fitted with the current code", held_out)
    near_miss_table(near)

    suffix = "_wilor" if args.landmarks.endswith("wilor") else ""
    models = args.repo / "models"
    shipped = [verify.load_specs(models / f"seal_{kind}{suffix}.yaml") for kind in ("rules", "placement", "shape")]
    same = {h: defaultdict(list) for h in CONDITIONS}
    run(takes, *shipped, same)
    table("rule files in the repo (used by the app; NOT held out)", same)


if __name__ == "__main__":
    main()
