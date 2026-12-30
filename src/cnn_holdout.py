# Fast 1D-CNN comparison without cross-validation: several settings trained at once (one process,
# one stack of models on the GPU), epoch count chosen on fixed validation persons, plus final models.
"""
Each --variant is one model: a name, then key=value pairs on top of --base. Keys are TrainConfig
fields (cnn.py) plus:
    landmarks=mediapipe|wilor     which data (config.LANDMARK_SOURCES; default wilor)
    train=p01,p02                 training persons (default --train)
    epochs=N                      fixed epoch count: no choosing, no scores (a final model)
    save=models/x.pt              save the model (needs epochs=N)

A variant without epochs=N is compared:
    round 1  trained for cfg.epochs epochs; macro-F1 on the --val persons after every epoch
             -> best epoch count
    round 2  trained again for its best epoch count, then scored on the --val persons
             (cnn.evaluate: F1 all / front / side, transition and one-hand false seals,
             tiger <-> ram)
Variants with epochs=N are trained in round 1 alongside the others and saved.

The validation persons may also be training persons (e.g. --train p01,p02,p03,p04 --val
p01,p06): faster, but the scores of p01 are then optimistic. Use them to compare settings with
each other, not as the expected score on a new person.

All variants share the training hyperparameters (window, model size, lr, batch, epochs,
transition, class weights, seed), because they are trained as one stack (cnn.fit_many);
they may differ in everything about the data (landmarks, augmentation, negatives, ignore rules).
Each data setting is loaded once.

Example (see document/資料檢查與訓練計畫 2026-12-13.md):
    python src/cnn_holdout.py --train p01,p02,p03,p04 --val p01,p06 \
        --base negatives=2 negative_modes=keep_first,keep_second,far,swap side_lone_ignore=1 drop_hand_prob=0 \
        --variant "MP: landmarks=mediapipe" \
        --variant "B1: lone_sources=all two_hand_seals=all" \
        --out "document/1D-CNN 結果/1214_holdout_s0.json"
"""
import argparse
import json
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
import torch

import cnn
from config import LANDMARK_SOURCES, ROOT

SHARED = ("window_ms", "hz", "channels", "layers", "kernel", "dropout", "epochs", "batch", "lr",
          "weight_decay", "transition", "class_weight_power", "seed")
LOAD_KEYS = ("augment_copies", "seed", "drop_hand_prob", "impute", "impute_max_age_ms", "impute_near",
             "impute_flag", "lone_whole")
EXTRA_KEYS = ("landmarks", "train", "epochs", "save")


@dataclass
class Variant:
    name: str
    cfg: cnn.TrainConfig
    landmarks: str
    train: list[str]
    fixed_epochs: int | None = None
    save: Path | None = None


def parse_pairs(text: str) -> dict[str, str]:
    out = {}
    for item in text.split():
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"expected key=value, got {item!r}")
        out[key.replace("-", "_")] = value
    return out


def make_config(base: cnn.TrainConfig, pairs: dict[str, str]) -> cnn.TrainConfig:
    types = {f.name: type(getattr(base, f.name)) for f in fields(base)}
    unknown = set(pairs) - set(types)
    if unknown:
        raise SystemExit(f"unknown settings {sorted(unknown)}; TrainConfig has {sorted(types)}")
    return replace(base, **{k: types[k](v) for k, v in pairs.items()})


def parse_variant(text: str, base: cnn.TrainConfig, train: list[str]) -> Variant:
    name, sep, rest = text.partition(":")
    if not sep or not name.strip():
        raise SystemExit(f'--variant must look like "NAME: key=value ...", got {text!r}')
    pairs = parse_pairs(rest)
    extra = {k: pairs.pop(k) for k in EXTRA_KEYS if k in pairs}
    landmarks = extra.get("landmarks", "wilor")
    if landmarks not in LANDMARK_SOURCES:
        raise SystemExit(f"{name}: landmarks must be one of {list(LANDMARK_SOURCES)}")
    epochs = int(extra["epochs"]) if "epochs" in extra else None
    save = Path(extra["save"]) if "save" in extra else None
    if save is not None and epochs is None:
        raise SystemExit(f"{name}: save= needs epochs=N (a compared variant is not a final model)")
    return Variant(name.strip(), make_config(base, pairs), landmarks,
                   extra["train"].split(",") if "train" in extra else list(train), epochs, save)


def check_shared(variants: list[Variant]) -> None:
    first = variants[0]
    for v in variants[1:]:
        diff = [k for k in SHARED if getattr(v.cfg, k) != getattr(first.cfg, k)]
        if diff:
            raise SystemExit(f"{v.name} differs from {first.name} in {diff}: these are shared by the stack "
                             f"(put them in --base)")


def load_all(variants: list[Variant], val: list[str], log=print) -> dict:
    """Sequences per (landmarks, data settings), each loaded once, for every person needed."""
    groups: dict[tuple, set] = {}
    for v in variants:
        key = (v.landmarks, *(getattr(v.cfg, k) for k in LOAD_KEYS))
        groups.setdefault(key, set()).update(v.train + ([] if v.fixed_epochs else val))
    data = {}
    for key, persons in groups.items():
        t0 = time.time()
        v = next(v for v in variants if (v.landmarks, *(getattr(v.cfg, k) for k in LOAD_KEYS)) == key)
        data[key] = cnn._load(v.cfg, sorted(persons), LANDMARK_SOURCES[v.landmarks])
        log(f"loaded {v.landmarks} {dict(zip(LOAD_KEYS, key[1:]))} for {sorted(persons)}: "
            f"{len(data[key])} takes, {time.time() - t0:.0f} s")
    return data


def seqs_of(data: dict, v: Variant) -> list:
    return data[(v.landmarks, *(getattr(v.cfg, k) for k in LOAD_KEYS))]


def run(variants: list[Variant], val: list[str], device: str, log=print) -> dict:
    check_shared(variants)
    shared = variants[0].cfg
    data = load_all(variants, val, log)
    compared = [v for v in variants if v.fixed_epochs is None]

    # Round 1: every variant at once; compared ones get validation curves.
    t0 = time.time()
    trains = [cnn._windows(seqs_of(data, v), v.train, v.cfg, True) for v in variants]
    vals = [None if v.fixed_epochs else cnn._windows(seqs_of(data, v), val, v.cfg, False) for v in variants]
    log("round 1: " + ", ".join(f"{v.name} {len(w.y)} windows" for v, w in zip(variants, trains)))
    models, curves = cnn.fit_many(trains, shared, [v.fixed_epochs or shared.epochs for v in variants], device,
                                  vals=vals, seed=shared.seed)
    del trains, vals
    log(f"round 1 done in {time.time() - t0:.0f} s")

    results = {}
    for v, model, curve in zip(variants, models, curves):
        if v.fixed_epochs:
            info = {"persons": sorted(v.train), "epochs": v.fixed_epochs,
                    "landmarks_dir": LANDMARK_SOURCES[v.landmarks].name, "landmarks": v.landmarks}
            path = v.save if v.save is None or v.save.is_absolute() else ROOT / v.save
            if path is not None:
                cnn.save_model(path, model, v.cfg, extra=info)
                log(f"{v.name}: saved {path}")
            results[v.name] = {"final": True, "landmarks": v.landmarks, "train": sorted(v.train),
                               "epochs": v.fixed_epochs, "saved": str(v.save) if v.save else None,
                               "config": asdict(v.cfg)}
        else:
            best = int(np.argmax(curve)) + 1
            log(f"{v.name}: best val F1 {max(curve):.3f} at epoch {best}")
            results[v.name] = {"final": False, "landmarks": v.landmarks, "train": sorted(v.train), "val": val,
                               "best_epoch": best, "val_f1_best": float(max(curve)),
                               "val_curve": [float(c) for c in curve], "config": asdict(v.cfg)}
    del models
    if device == "cuda":
        torch.cuda.empty_cache()

    # Round 2: the compared variants again, each for its best epoch count, then scored.
    if compared:
        t0 = time.time()
        trains = [cnn._windows(seqs_of(data, v), v.train, v.cfg, True) for v in compared]
        models, _ = cnn.fit_many(trains, shared, [results[v.name]["best_epoch"] for v in compared], device,
                                 seed=shared.seed)
        del trains
        for v, model in zip(compared, models):
            scores, _ = cnn.evaluate(model, seqs_of(data, v), val, v.cfg, device)
            results[v.name]["scores"] = scores
        log(f"round 2 done in {time.time() - t0:.0f} s")
    return results


def table(results: dict) -> str:
    cols = [("best_epoch", "epochs", "{:d}"), ("macro_f1", "F1", "{:.3f}"), ("macro_f1_front", "F1 front", "{:.3f}"),
            ("macro_f1_side", "F1 side", "{:.3f}"), ("seal_fp_on_transition_front", "trans FP front", "{:.0%}"),
            ("tiger_as_ram", "tiger→ram", "{:.0%}"), ("ram_as_tiger", "ram→tiger", "{:.0%}")]
    whole = ["tiger", "ram", "boar"]
    lone = list(cnn.NEGATIVE_MODES)
    compared = [r for r in results.values() if not r["final"]]
    persons = list(compared[0]["scores"].get("per_person", {})) if compared else []
    head = (["variant"] + [c[1] for c in cols] + [f"F1 front {p}" for p in persons]
            + [f"1-hand {k}" for k in whole] + [f"lone {k}" for k in lone])
    lines = ["| " + " | ".join(head) + " |", "|" + "-|" * len(head)]
    for name, r in results.items():
        if r["final"]:
            continue
        s = {**r["scores"], "best_epoch": r["best_epoch"]}
        cells = [name]
        for key, _, fmt in cols:
            v = s[key]
            cells.append("–" if isinstance(v, float) and np.isnan(v) else fmt.format(v))
        cells += [f"{s['per_person'][p]['macro_f1_front']:.3f}" for p in persons]
        cells += [f"{s['one_hand_whole_fp_front'].get(k, float('nan')):.0%}" for k in whole]
        cells += [f"{s['lone_hand_fp_front'].get(k, float('nan')):.0%}" for k in lone]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="p01,p02,p03,p04", help="default training persons")
    ap.add_argument("--val", default="p01,p06", help="persons the epoch count is chosen on and scored on")
    ap.add_argument("--base", default="", help="TrainConfig settings every variant starts from (key=value ...)")
    ap.add_argument("--variant", action="append", required=True, help='"NAME: key=value ..." (repeat)')
    ap.add_argument("--out", type=Path, required=True, help="result JSON")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available (laptop in power-saving mode?). Use --device cpu to train on the CPU.")

    base = make_config(cnn.TrainConfig(), parse_pairs(args.base))
    train, val = args.train.split(","), args.val.split(",")
    variants = [parse_variant(t, base, train) for t in args.variant]
    if len({v.name for v in variants}) != len(variants):
        raise SystemExit("variant names must be different")
    print(f"device {args.device}, train {train}, val {val}, {len(variants)} variants", flush=True)

    t0 = time.time()
    results = run(variants, val, args.device, log=lambda m: print(m, flush=True))
    out = {"train": train, "val": val, "base": asdict(base), "seconds": round(time.time() - t0, 1),
           "variants": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    text = table(results)
    if text.count("\n") > 1:
        print(text)
    print(f"saved {args.out} ({out['seconds']} s)")


if __name__ == "__main__":
    main()
