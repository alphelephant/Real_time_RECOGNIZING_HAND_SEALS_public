# System-level test: replays the recorded jutsu (record_sequence.py) through classifier + tracker + matcher.
"""
Every frame goes through exactly what app.py's normal mode does live (classifier.predict_proba ->
verifier score -> SealTracker.update -> JutsuMatcher.push -> coach.JutsuJudge, same order, same
config files), only the camera and the hand landmarks are replaced by the recording. So the result
is what the demo would have shown.

    python src/eval_sequences.py --tracker wilor                  # model and rules from config/app.yaml
    python src/eval_sequences.py --tracker mediapipe
    python src/eval_sequences.py --tracker wilor --model path/to/other.pt --persons p04
    python src/eval_sequences.py --tracker wilor --timeline       # also every seal's times and score

Per take:
    jutsu      PASS: the recorded jutsu fired and its score (coach.jutsu_score) reached coach.PASS_SCORE (the
               effect plays); LOW: it fired but scored too low (結印失敗); FAIL: it never fired.
               A trailing + means another jutsu fired too.
    seals      the confirmed seals, aligned with the jutsu's seal order (edit distance):
               missed (never confirmed), wrong (another seal in its place), extra (one too many)
    time       first seal's hold start -> jutsu fired
    score      the jutsu's score as the app shows it: its seals' mean (each its best stretch) and its
               speed, weighted as config/score.yaml (coach.jutsu_score); the JSON has both parts

Time marks of every confirmed seal (ms from the start of the recording), saved with --out
(default reports/sequence_eval/<tracker>_<model>.json and .csv, one CSV row per seal):
    start      its hold started (top class with p >= enter)
    confirm    min_hold_ms later: the seal event
    release    last frame it was still held (p >= exit)
    gap        previous seal's release -> this seal's confirm (over timeout_ms the matcher has
               already cleared the sequence when this seal arrives)
    score      coach score of the seal (its best 300 ms from start to the next seal's start)
Deliberate mistakes (meta["mistake"], record_sequence.py) are reported apart: a mistake take
should NOT pass. Per take: caught by the score (LOW), caught earlier (FAIL: the jutsu never fired)
or slipped through (PASS). Then, for a range of pass marks, how many correct takes still pass and
how many mistakes are still let through: where the two are furthest apart is the score's best
pass mark (config/score.yaml grades: pass) on these recordings.
Note: a model trained on the same person is optimistic; pass a model trained without them.
The verifier rules come from every recorded person, so the scores are slightly optimistic too.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import app_config
import coach
import verify
from classifier import load_classifier
from config import SEALS
from jutsu import JutsuMatcher
from record_sequence import SEQ_DIR
from schema import HandPose
from tracker import SealTracker, TrackerConfig

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "reports" / "sequence_eval"

SEAL_ZH = dict(zip(SEALS, "子丑寅卯辰巳午未申酉戌亥"))
LANDMARK_DIRS = {"mediapipe": SEQ_DIR / "landmarks", "wilor": SEQ_DIR / "landmarks_wilor"}


def poses_of(z) -> list[HandPose]:
    """Landmark file -> HandPose per frame (NaN rows = hand not seen)."""
    def hand(name, i):
        v = z[name][i]
        return None if np.isnan(v).any() else v
    def score(name, i):
        v = float(z[name][i])
        return None if np.isnan(v) else v
    return [HandPose(int(t), hand("left", i), hand("right", i), hand("left_world", i), hand("right_world", i),
                     score("left_score", i), score("right_score", i)) for i, t in enumerate(z["t_ms"])]


def hands_px(pose: HandPose, size: tuple[int, int]) -> np.ndarray:
    """(2, 21, 3) hands in pixels for verify.LiveVerifier, as app.hands_px (not imported: app.py needs a camera stack)."""
    unit = np.array([size[0], size[1], size[0]], dtype=np.float64)
    return np.stack([np.full((21, 3), np.nan) if lm is None else lm * unit for lm in (pose.left, pose.right)])


class Scorer:
    """app.py's normal-mode scoring: every frame, the coach score of the top class into a ScoreHistory."""

    def __init__(self, rules_path: Path | None):
        window = coach.VERIFIER_WINDOW_MS                 # config/score.yaml, as app.py
        def live(path):
            return verify.LiveVerifier(verify.load_specs(path), window)
        self.checker = live(rules_path) if rules_path else None
        self.placer = self.former = None                  # placement and hand shape ranges, if made
        if self.checker is not None and coach.placement_path(rules_path).exists():
            self.placer = live(coach.placement_path(rules_path))
        if self.checker is not None and coach.shape_path(rules_path).exists():
            self.former = live(coach.shape_path(rules_path))
        self.history = coach.ScoreHistory()

    def reset(self) -> None:
        for v in (self.checker, self.placer, self.former):
            if v is not None:
                v.reset()
        self.history.reset()

    def push(self, clf, pose: HandPose, size: tuple[int, int], probs: np.ndarray | None, t: int) -> None:
        if self.checker is None:
            return
        if pose.num_hands:
            self.checker.push(hands_px(pose, size), t)
            for extra in (self.placer, self.former):
                if extra is not None:
                    extra.push(hands_px(pose, size), t)
        if probs is None:
            return
        seal = clf.classes[int(np.argmax(probs))]
        if seal in SEALS:
            place, form = [None if v is None else (v.verify(seal)[1], v.values(seal))
                           for v in (self.placer, self.former)]
            score = coach.score(self.checker.verify(seal)[1], self.checker.values(seal),
                                probs[clf.classes.index(seal)], place, form)
            if score is not None:
                self.history.push(t, seal, score.total)


def replay(clf, poses: list[HandPose], size: tuple[int, int], tracker_cfg: TrackerConfig, matcher: JutsuMatcher,
           scorer: Scorer | None = None):
    """app.py's per-frame loop on recorded poses ->
    (all seal events, their release times, all fired jutsu results, verdicts [(result, coach.JutsuScore)])."""
    clf.reset()
    seals = SealTracker(tracker_cfg, classes=clf.classes)
    matcher.reset()
    scorer = scorer or Scorer(None)
    scorer.reset()
    judge = coach.JutsuJudge(scorer.history)
    events, released, results, verdicts = [], [], [], []
    for pose in poses:
        t = pose.t_ms
        probs = clf.predict_proba(pose, size)
        scorer.push(clf, pose, size, probs, t)
        matcher.keep_alive(seals.last_held_ms)
        matcher.expire(t)
        ev = seals.update(probs, t)
        decided = []
        if ev is not None:
            if judge.pending is not None:                 # moved on to a new seal: decide the last jutsu now
                decided.append(judge.update(t, seals.last_held_ms, force=True))
            events.append(ev)
            released.append(ev.confirm_ms)
            result = matcher.push(ev)
            if result is not None:
                results.append(result)
                judge.start(result)
        decided.append(judge.update(t, seals.last_held_ms))
        verdicts += filter(None, decided)
        if events and seals.last_held_ms is not None:     # last frame the newest seal was still held
            released[-1] = max(released[-1], seals.last_held_ms)
    if judge.pending is not None and poses:               # recording ended while the verdict was waiting
        verdicts.append(judge.update(poses[-1].t_ms, seals.last_held_ms, force=True))
    return events, released, results, verdicts


def align(expected: list[str], got: list[str]) -> list[tuple[str, str | None, str | None]]:
    """Edit-distance alignment: ("ok"|"wrong"|"missed"|"extra", expected seal, got seal)."""
    n, m = len(expected), len(got)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0], d[0, :] = range(n + 1), range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j - 1] + (expected[i - 1] != got[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1)
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (expected[i - 1] != got[j - 1]):
            ops.append(("ok" if expected[i - 1] == got[j - 1] else "wrong", expected[i - 1], got[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            ops.append(("missed", expected[i - 1], None))
            i -= 1
        else:
            ops.append(("extra", None, got[j - 1]))
            j -= 1
    return ops[::-1]


def evaluate_take(path: Path, clf, tracker_cfg: TrackerConfig, matcher: JutsuMatcher,
                  scorer: Scorer | None = None) -> dict:
    scorer = scorer or Scorer(None)
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        poses = poses_of(z)
    size = (meta["image_w"], meta["image_h"])
    events, released, results, verdicts = replay(clf, poses, size, tracker_cfg, matcher, scorer)
    got = [e.seal for e in events]
    ops = align(meta["seals"], got)
    fired = [r.jutsu for r in results]
    hit = [v for v in verdicts if v[0].jutsu == meta["jutsu"]]
    best = max(hit, key=lambda v: v[1].passed) if hit else None   # a passing one if any
    # Every seal's score: what the judge gave it inside a fired jutsu, else its own hold
    # (start .. next seal's start, as JutsuJudge measures it).
    judged = {(e.seal, e.start_ms): s for result, js in verdicts for e, s in zip(result.events, js.seals)}
    ends = [e.start_ms for e in events[1:]] + [poses[-1].t_ms if poses else 0]
    timeline, prev_release = [], None
    for e, rel, end in zip(events, released, ends):
        sc = judged.get((e.seal, e.start_ms), scorer.history.best(e.seal, e.start_ms, end))
        timeline.append({"seal": e.seal, "start_ms": e.start_ms, "confirm_ms": e.confirm_ms, "release_ms": rel,
                         "hold_ms": rel - e.start_ms, "gap_ms": None if prev_release is None else e.confirm_ms - prev_release,
                         "prob": round(float(e.prob), 3), "score": None if sc is None else round(sc, 1)})
        prev_release = rel
    mistake = meta.get("mistake")
    marked = [s["score"] for s in timeline if mistake and s["seal"] == mistake.get("seal") and s["score"] is not None]
    return {"stem": path.stem, "person": meta["person"], "jutsu_id": meta.get("jutsu_id", meta["item"]),
            "mistake": mistake, "mistake_seal_score": max(marked) if marked else None,
            "jutsu": meta["jutsu"], "expected": meta["seals"], "got": got, "ops": ops, "fired": fired,
            "fired_ok": best is not None, "ok": best is not None and best[1].passed,
            "only": best is not None and len(fired) == 1,
            "time_s": best[0].duration_ms / 1000 if best else None,
            "score": None if best is None or best[1].total is None else round(best[1].total, 1),
            "pose_score": None if best is None or best[1].pose is None else round(best[1].pose, 1),
            "speed_score": None if best is None else round(best[1].speed, 1),
            "length_s": round(poses[-1].t_ms / 1000, 2) if poses else 0, "seals": timeline}


def zh(seals: list[str]) -> str:
    return "".join(SEAL_ZH[s] for s in seals) or "-"


def mark_of(r: dict) -> str:
    mark = "PASS" if r["ok"] else ("LOW" if r["fired_ok"] else "FAIL")
    return mark + ("+" if r["fired_ok"] and not r["only"] else "")


def timeouts(r: dict, timeout_ms: int) -> list[str]:
    """Seals confirmed more than timeout_ms after the previous one was let go (sequence cleared)."""
    return [SEAL_ZH[s["seal"]] for s in r["seals"] if s["gap_ms"] is not None and s["gap_ms"] > timeout_ms]


def report(rows: list[dict], timeout_ms: int = 3000, timeline: bool = False) -> None:
    print(f"\n{'take':32s} {'jutsu':5s} {'time':>6s} {'score':>5s}  expected -> confirmed seals   (problems)")
    for r in rows:
        probs = [f"{k} {SEAL_ZH[e] if e else ''}{'→' + SEAL_ZH[g] if k == 'wrong' else ''}{SEAL_ZH[g] if k == 'extra' else ''}"
                 for k, e, g in r["ops"] if k != "ok"]
        late = timeouts(r, timeout_ms)
        if late and not r["fired_ok"]:
            probs.append("timed out before " + "".join(late))
        other = [f for f in r["fired"] if f != r["jutsu"]]
        t = f"{r['time_s']:5.1f}s" if r["time_s"] is not None else "     -"
        sc = f"{r['score']:5.0f}" if r["score"] is not None else "    -"
        print(f"{r['stem']:32s} {mark_of(r):5s} {t} {sc}  {zh(r['expected'])} -> {zh(r['got'])}   "
              f"{', '.join(probs)}{'  also fired ' + ','.join(other) if other else ''}")
        if timeline:
            for s in r["seals"]:
                gap = "" if s["gap_ms"] is None else f"gap {s['gap_ms'] / 1000:4.1f}s"
                score = "-" if s["score"] is None else f"{s['score']:.0f}"
                print(f"    {SEAL_ZH[s['seal']]} {s['seal']:7s} start {s['start_ms'] / 1000:5.2f}  confirm "
                      f"{s['confirm_ms'] / 1000:5.2f}  release {s['release_ms'] / 1000:5.2f}  hold "
                      f"{s['hold_ms'] / 1000:4.1f}s  {gap:10s} score {score}")

    print(f"\n{'jutsu':14s} {'pass':>6s} {'fired':>6s} {'seals ok':>9s} {'missed':>7s} {'wrong':>6s} {'extra':>6s} "
          f"{'avg time':>9s} {'avg score':>9s}")
    def line(name, rs):
        c = Counter(k for r in rs for k, _, _ in r["ops"])
        n_exp = sum(len(r["expected"]) for r in rs)
        times = [r["time_s"] for r in rs if r["time_s"] is not None]
        scores = [r["score"] for r in rs if r["score"] is not None]
        print(f"{name:14s} {sum(r['ok'] for r in rs):>3d}/{len(rs):<2d} {sum(r['fired_ok'] for r in rs):>3d}/{len(rs):<2d} "
              f"{c['ok']:>4d}/{n_exp:<4d} {c['missed']:>7d} {c['wrong']:>6d} {c['extra']:>6d} "
              f"{f'{np.mean(times):.1f}s' if times else '-':>9s} {f'{np.mean(scores):.0f}' if scores else '-':>9s}")
    for jid in dict.fromkeys(r["jutsu_id"] for r in rows):
        line(jid, [r for r in rows if r["jutsu_id"] == jid])
    line("ALL", rows)
    gaps = [s["gap_ms"] for r in rows for s in r["seals"] if s["gap_ms"] is not None]
    if gaps:
        print(f"gap between seals (release -> next confirm): median {np.median(gaps) / 1000:.1f}s, "
              f"max {max(gaps) / 1000:.1f}s, over the {timeout_ms / 1000:g}s timeout: {sum(g > timeout_ms for g in gaps)}")

    trouble = Counter()
    for r in rows:
        for k, e, g in r["ops"]:
            if k == "missed":
                trouble[f"{e} missed"] += 1
            elif k == "wrong":
                trouble[f"{e} -> {g}"] += 1
            elif k == "extra":
                trouble[f"extra {g}"] += 1
    if trouble:
        print("most common problems: " + ", ".join(f"{k} ({v})" for k, v in trouble.most_common(8)))


MARKS = list(range(50, 100, 5))


def separation(correct: list[dict], mistakes: list[dict], marks: list[int] = MARKS) -> list[dict]:
    """For each pass mark: correct takes that would pass, mistake takes that would still pass.
    Only takes whose jutsu fired can pass at all; a fired jutsu without a score passes (as the app)."""
    def passing(rows, mark):
        return sum(r["fired_ok"] and (r["score"] is None or round(r["score"]) >= mark) for r in rows)
    return [{"mark": m, "correct": passing(correct, m), "mistakes": passing(mistakes, m),
             "gap": passing(correct, m) / max(len(correct), 1) - passing(mistakes, m) / max(len(mistakes), 1)}
            for m in marks]


def report_mistakes(correct: list[dict], mistakes: list[dict]) -> None:
    print(f"\nDELIBERATE MISTAKES ({len(mistakes)} takes): should NOT pass")
    print(f"{'take':40s} {'result':8s} {'score':>5s} {'seal':>5s}  mistake")
    for r in mistakes:
        m = r["mistake"]
        res = "slipped" if r["ok"] else ("caught" if r["fired_ok"] else "no fire")
        sc = f"{r['score']:5.0f}" if r["score"] is not None else "    -"
        ss = f"{r['mistake_seal_score']:5.0f}" if r["mistake_seal_score"] is not None else "    -"
        where = SEAL_ZH[m["seal"]] if m.get("seal") else "術"
        print(f"{r['stem']:40s} {res:8s} {sc} {ss}  {where} {m['say']}")
    n = len(mistakes)
    print(f"slipped through (PASS) {sum(r['ok'] for r in mistakes)}/{n}, caught by the score (LOW) "
          f"{sum(r['fired_ok'] and not r['ok'] for r in mistakes)}/{n}, jutsu never fired {sum(not r['fired_ok'] for r in mistakes)}/{n}")
    by = defaultdict(list)
    for r in mistakes:
        by[r["mistake"]["id"]].append(r)
    print("per mistake (slipped / takes): " + ", ".join(f"{k} {sum(r['ok'] for r in v)}/{len(v)}" for k, v in by.items()))

    sep = separation(correct, mistakes)
    print(f"\npass mark (config/score.yaml grades: pass, now {coach.PASS_SCORE}) -> correct still passing / mistakes still passing")
    for row in sep:
        flag = "  <- now" if row["mark"] == coach.PASS_SCORE else ""
        print(f"  {row['mark']:3d}: correct {row['correct']:3d}/{len(correct):<3d} mistakes {row['mistakes']:3d}/{n:<3d}"
              f"  gap {row['gap']:+.2f}{flag}")
    best = max(sep, key=lambda r: (round(r["gap"], 6), -abs(r["mark"] - coach.PASS_SCORE)))
    print(f"widest gap at {best['mark']} (correct {best['correct']}/{len(correct)}, mistakes {best['mistakes']}/{n})")
    fired_ok = [r["score"] for r in correct if r["fired_ok"] and r["score"] is not None]
    fired_bad = [r["score"] for r in mistakes if r["fired_ok"] and r["score"] is not None]
    if fired_ok and fired_bad:
        print(f"jutsu score when it fired: correct median {np.median(fired_ok):.0f} (min {min(fired_ok):.0f}), "
              f"mistakes median {np.median(fired_bad):.0f} (max {max(fired_bad):.0f})")


def save(rows: list[dict], out: Path, info: dict) -> None:
    """out.json: everything; out.csv: one row per confirmed seal with its time marks and score."""
    out.parent.mkdir(parents=True, exist_ok=True)
    plain = [{**r, "ops": [list(o) for o in r["ops"]]} for r in rows]
    out.with_suffix(".json").write_text(json.dumps({**info, "takes": plain}, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    cols = ["stem", "person", "jutsu_id", "mistake", "result", "take_score", "n", "seal", "start_ms", "confirm_ms",
            "release_ms", "hold_ms", "gap_ms", "prob", "score"]
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            for n, s in enumerate(r["seals"], 1):
                w.writerow({"stem": r["stem"], "person": r["person"], "jutsu_id": r["jutsu_id"],
                            "mistake": (r["mistake"] or {}).get("id", ""), "result": mark_of(r),
                            "take_score": r["score"], "n": n, **s})


def main():
    ap = argparse.ArgumentParser(description="Replay recorded jutsu through the whole pipeline")
    ap.add_argument("--tracker", choices=list(LANDMARK_DIRS), default="wilor", help="which recorded landmarks")
    ap.add_argument("--kind", default="cnn")
    ap.add_argument("--model", type=Path, default=None, help="default: config/app.yaml for --tracker / --kind")
    ap.add_argument("--persons", nargs="*", default=None)
    ap.add_argument("--rules", type=Path, default=None,
                    help="verifier rules for the scores (default: config/app.yaml; '' = no scores, every jutsu passes)")
    ap.add_argument("--timeline", action="store_true", help="print every seal's time marks and score")
    ap.add_argument("--out", type=Path, default=None,
                    help="results without suffix (default reports/sequence_eval/<tracker>_<model>)")
    args = ap.parse_args()

    cfg = app_config.load_app_config()
    model = args.model or app_config.default_model(cfg, args.tracker, args.kind)
    clf = load_classifier(args.kind, model)
    if clf.landmarks and clf.landmarks != args.tracker:
        raise SystemExit(f"{model} was trained on {clf.landmarks} landmarks, not {args.tracker}")
    takes = sorted(LANDMARK_DIRS[args.tracker].glob("*.npz"))
    if args.persons:
        takes = [p for p in takes if p.stem.split("_")[0] in args.persons]
    if not takes:
        raise SystemExit(f"no recordings in {LANDMARK_DIRS[args.tracker]}")
    rules = app_config.default_rules(cfg, args.tracker) if args.rules is None else (args.rules if str(args.rules) else None)
    rules, note = app_config.pick_rules(rules, args.tracker)
    if note:
        print(note)
    tracker_cfg, matcher = TrackerConfig.from_yaml(), JutsuMatcher.from_yaml()
    print(f"{len(takes)} takes, {args.tracker} landmarks, model {model}, rules {app_config.shown(rules)}, "
          f"tracker {tracker_cfg}, timeout {matcher.timeout_ms} ms, pass score {coach.PASS_SCORE}")
    scorer = Scorer(rules)
    rows = [evaluate_take(p, clf, tracker_cfg, matcher, scorer) for p in takes]
    correct = [r for r in rows if not r["mistake"]]
    mistakes = [r for r in rows if r["mistake"]]
    if correct:
        report(correct, matcher.timeout_ms, args.timeline)
    if mistakes:
        report_mistakes(correct, mistakes)
    out = args.out or OUT_DIR / f"{args.tracker}_{Path(model).stem}"
    save(rows, out, {"tracker": args.tracker, "model": str(model), "rules": str(rules) if rules else None,
                     "tracker_config": vars(tracker_cfg), "timeout_ms": matcher.timeout_ms,
                     "pass_score": coach.PASS_SCORE})
    print(f"saved {app_config.shown(out.with_suffix('.json'))} and .csv")


if __name__ == "__main__":
    main()
