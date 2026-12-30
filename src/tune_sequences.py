# FSM parameter sweep on the recorded jutsu (data/sequences). Report only: never writes config/.
"""
Runs eval_sequences.py's replay for many SealTracker / JutsuMatcher settings and ranks them.
The classifier's probabilities and the coach scores do not depend on these settings, so they are
computed once per take; each setting then only reruns tracker -> matcher -> judge.

Honest numbers: every person's takes are classified by a model trained WITHOUT that person
(--models-dir with cnn_<tracker>_no_<person>.pt), and the setting is chosen leave-one-person-out:
pick the best setting on the other persons, count it on the held-out one. "chosen on all"
(best on every take) is shown too, but it is tuned on the takes it is counted on.

    python src/tune_sequences.py --tracker wilor --models-dir path/to/lopo
    python src/tune_sequences.py --tracker mediapipe --models-dir path/to/lopo --out reports/tune_mediapipe.csv

Ranking (higher is better, in this order): jutsu passed - false jutsu (another jutsu fired),
then fewer extra + wrong seals, then shorter time. A setting that passes more by also firing
jutsu that were not performed does not win. There are no recordings of "no jutsu at all" yet, so
false triggers outside a jutsu are NOT measured: lenient settings look better here than live.
"""
import argparse
import csv
import itertools
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import app_config
import coach
from classifier import load_classifier
from eval_sequences import LANDMARK_DIRS, Scorer, align, poses_of
from jutsu import JutsuMatcher
from tracker import SealTracker, TrackerConfig

GRID = {
    "enter": [0.5, 0.6, 0.7],
    "exit": [0.3, 0.4, 0.5],
    "min_hold_ms": [100, 150, 200, 300],
    "release_ms": [100, 150, 250],
    "timeout_ms": [3000, 4000, 5000, 6000],
}


def cache_take(path: Path, clf, scorer: Scorer) -> dict:
    """Per-frame probabilities and coach scores of one take (independent of the FSM settings)."""
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        poses = poses_of(z)
    size = (meta["image_w"], meta["image_h"])
    clf.reset()
    scorer.reset()
    scorer.history.keep_ms = 10 ** 9                      # keep the whole take
    probs = []
    for pose in poses:
        p = clf.predict_proba(pose, size)
        scorer.push(clf, pose, size, p, pose.t_ms)
        probs.append(p)
    return {"stem": path.stem, "person": meta["person"], "jutsu_id": meta.get("jutsu_id", meta["item"]),
            "jutsu": meta["jutsu"], "expected": meta["seals"], "mistake": meta.get("mistake"),
            "t": [p.t_ms for p in poses], "probs": probs,
            "scores": list(scorer.history._frames), "classes": clf.classes}


def run_take(take: dict, cfg: TrackerConfig, table: dict, timeout_ms: int) -> dict:
    """eval_sequences.replay on cached probabilities, for one setting."""
    seals = SealTracker(cfg, classes=take["classes"])
    matcher = JutsuMatcher(table, timeout_ms=timeout_ms)
    history = coach.ScoreHistory(keep_ms=10 ** 9)
    history._frames = take["scores"]                      # read only: best() over the cached frames
    judge = coach.JutsuJudge(history)
    events, verdicts = [], []
    for t, probs in zip(take["t"], take["probs"]):
        matcher.keep_alive(seals.last_held_ms)
        matcher.expire(t)
        ev = seals.update(probs, t)
        decided = []
        if ev is not None:
            if judge.pending is not None:
                decided.append(judge.update(t, seals.last_held_ms, force=True))
            events.append(ev)
            result = matcher.push(ev)
            if result is not None:
                judge.start(result)
        decided.append(judge.update(t, seals.last_held_ms))
        verdicts += filter(None, decided)
    if judge.pending is not None and take["t"]:
        verdicts.append(judge.update(take["t"][-1], seals.last_held_ms, force=True))
    ops = Counter(k for k, _, _ in align(take["expected"], [e.seal for e in events]))
    hit = [v for v in verdicts if v[0].jutsu == take["jutsu"]]
    passed = any(v[1].passed for v in hit)
    return {"pass": passed, "fired": bool(hit), "false": sum(v[0].jutsu != take["jutsu"] for v in verdicts),
            "extra": ops["extra"], "wrong": ops["wrong"], "missed": ops["missed"],
            "time_s": min(v[0].duration_ms for v in hit) / 1000 if hit else None}


def settings() -> list[dict]:
    keys = list(GRID)
    out = []
    for values in itertools.product(*GRID.values()):
        s = dict(zip(keys, values))
        if s["exit"] < s["enter"]:
            out.append(s)
    return out


def total(rows: list[dict]) -> dict:
    times = [r["time_s"] for r in rows if r["time_s"] is not None]
    return {"n": len(rows), "pass": sum(r["pass"] for r in rows), "false": sum(r["false"] for r in rows),
            "extra": sum(r["extra"] for r in rows), "wrong": sum(r["wrong"] for r in rows),
            "missed": sum(r["missed"] for r in rows), "time_s": round(float(np.mean(times)), 2) if times else None}


def rank_key(t: dict) -> tuple:
    return (t["pass"] - t["false"], -(t["extra"] + t["wrong"]), -(t["time_s"] or 99))


def label(s: dict) -> str:
    return (f"enter {s['enter']:.1f} exit {s['exit']:.1f} hold {s['min_hold_ms']:3d} "
            f"release {s['release_ms']:3d} timeout {s['timeout_ms']}")


def show(name: str, t: dict) -> str:
    return (f"{name:34s} pass {t['pass']:3d}/{t['n']:<3d} false jutsu {t['false']:3d}  extra {t['extra']:3d}  "
            f"wrong {t['wrong']:3d}  missed {t['missed']:3d}  avg time {t['time_s'] if t['time_s'] is not None else '-'}s")


def main():
    ap = argparse.ArgumentParser(description="FSM parameter sweep on the recorded jutsu (report only)")
    ap.add_argument("--tracker", choices=list(LANDMARK_DIRS), default="wilor")
    ap.add_argument("--kind", default="cnn")
    ap.add_argument("--models-dir", type=Path, required=True,
                    help="folder with cnn_<tracker>_no_<person>.pt for every person in the recordings")
    ap.add_argument("--rules", type=Path, default=None, help="verifier rules (default: config/app.yaml)")
    ap.add_argument("--out", type=Path, default=None, help="CSV of every setting (default reports/tune_<tracker>.csv)")
    args = ap.parse_args()

    cfg = app_config.load_app_config()
    rules, note = app_config.pick_rules(args.rules or app_config.default_rules(cfg, args.tracker), args.tracker)
    if note:
        print(note)
    scorer = Scorer(rules)
    paths = sorted(LANDMARK_DIRS[args.tracker].glob("*.npz"))
    persons = sorted({p.stem.split("_")[0] for p in paths})
    takes = []
    for person in persons:
        model = args.models_dir / f"cnn_{args.tracker}_no_{person}.pt"
        if not model.exists():
            raise SystemExit(f"missing {model}: every person needs a model trained without them")
        clf = load_classifier(args.kind, model)
        trained_on = torch.load(model, map_location="cpu", weights_only=False).get("extra", {}).get("persons", [])
        if person in trained_on:
            raise SystemExit(f"{model} was trained on {person}")
        takes += [cache_take(p, clf, scorer) for p in paths if p.stem.startswith(person + "_")]
    takes = [t for t in takes if not t["mistake"]]       # deliberate mistakes: for score.yaml, see eval_sequences.py
    table = JutsuMatcher.from_yaml().table
    default_t = TrackerConfig.from_yaml()
    default = {**asdict(default_t), "timeout_ms": JutsuMatcher.from_yaml().timeout_ms}
    print(f"{len(takes)} takes of {', '.join(persons)}, {args.tracker}, rules {app_config.shown(rules)}, "
          f"{len(table)} jutsu in the table")

    grid = settings()
    if default not in grid:
        grid.append(default)
    results = []                                          # (setting, per-take rows)
    for s in grid:
        cfg_t = TrackerConfig(enter=s["enter"], exit=s["exit"], min_hold_ms=s["min_hold_ms"], release_ms=s["release_ms"])
        results.append((s, [run_take(t, cfg_t, table, s["timeout_ms"]) for t in takes]))

    def best_on(keep) -> tuple[dict, dict]:
        scored = [(s, total([r for t, r in zip(takes, rows) if keep(t)])) for s, rows in results]
        return max(scored, key=lambda x: rank_key(x[1]))

    dflt_rows = next(rows for s, rows in results if s == default)
    print(f"\ncurrent config: {label(default)}")
    print(show("  all takes", total(dflt_rows)))
    s_all, t_all = best_on(lambda t: True)
    print(f"\nchosen on all takes (optimistic): {label(s_all)}")
    print(show("  all takes", t_all))

    print("\nleave-one-person-out: chosen on the other persons, counted on the held-out one")
    held_rows, picks = [], []
    for person in persons:
        s, _ = best_on(lambda t: t["person"] != person)
        picks.append(s)
        rows = next(r for ss, r in results if ss == s)
        mine = [r for t, r in zip(takes, rows) if t["person"] == person]
        held_rows += mine
        d_mine = [r for t, r in zip(takes, dflt_rows) if t["person"] == person]
        print(f"  {person}: {label(s)}")
        print(show(f"    tuned   ({person} held out)", total(mine)))
        print(show(f"    current ({person})", total(d_mine)))
    print(show("  ALL held-out, tuned", total(held_rows)))
    print(show("  ALL, current config", total(dflt_rows)))
    for key in GRID:
        vals = Counter(s[key] for s in picks)
        print(f"  {key:12s} picked per fold: {dict(vals)}")

    print("\nper jutsu (current -> chosen on all):")
    best_rows = next(r for s, r in results if s == s_all)
    by = defaultdict(lambda: ([], []))
    for t, a, b in zip(takes, dflt_rows, best_rows):
        by[t["jutsu_id"]][0].append(a)
        by[t["jutsu_id"]][1].append(b)
    for jid, (a, b) in by.items():
        print(f"  {jid:14s} {sum(r['pass'] for r in a):2d}/{len(a)} -> {sum(r['pass'] for r in b):2d}/{len(b)}")

    print("\nhow much each setting matters (best total pass - false over the grid, the others free):")
    for key in GRID:
        line = []
        for v in GRID[key]:
            sub = [total(rows) for s, rows in results if s[key] == v]
            line.append(f"{v}: {max(x['pass'] - x['false'] for x in sub)}")
        print(f"  {key:12s} " + "  ".join(line))

    out = args.out or Path(__file__).resolve().parent.parent / "reports" / f"tune_{args.tracker}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(GRID) + ["pass", "n", "false", "extra", "wrong", "missed", "time_s"]
                   + [f"pass_{p}" for p in persons])
        for s, rows in sorted(results, key=lambda x: rank_key(total(x[1])), reverse=True):
            t = total(rows)
            w.writerow([s[k] for k in GRID] + [t[k] for k in ("pass", "n", "false", "extra", "wrong", "missed", "time_s")]
                       + [sum(r["pass"] for tk, r in zip(takes, rows) if tk["person"] == p) for p in persons])
    print(f"\nsaved {app_config.shown(out)} ({len(results)} settings)")


if __name__ == "__main__":
    main()
