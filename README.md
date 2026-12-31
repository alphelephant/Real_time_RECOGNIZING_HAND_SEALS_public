# Real-time Hand Seal Recognition

Recognizes the twelve ninja hand seals from *Naruto* with a single webcam, matches seal sequences to
techniques (jutsu) with visual effects, and coaches the user on how to correct a seal.

Final project of Group 16, Introduction to Machine Learning (11510CS460200), National Tsing Hua University.

```
webcam -> hand landmarks (WiLoR or MediaPipe) -> 125-value feature vector -> 1D-CNN (last 0.5 s)
       -> seal tracker -> jutsu matcher -> effect, score and coaching hints
```

- **12 seals** plus V-sign and thumbs up, **21 jutsu** with their own effects
- **Coaching mode**: a 0–100 score per seal, correction hints, and an animated guide hand
- **Two hand trackers**: WiLoR (more accurate, needs an NVIDIA GPU) and MediaPipe (runs on a CPU)

## Results

All results are on people the classifier was not trained on.

| | WiLoR | MediaPipe |
|-|-|-|
| Both hands found in held-seal frames | **97.7%** | 64.0% |
| Seal classification, macro-F1 (leave-one-person-out, 5 persons, 3 seeds) | **0.854 ± 0.051** | 0.804 ± 0.055 |
| Complete jutsu: correct jutsu recognized | **40 / 61** | 26 / 61 |
| Complete jutsu: recognized and score of at least 75 | **26 / 61** | 13 / 61 |
| Deliberate mistakes rejected | 15 / 20 | 17 / 20 |
| Live speed (RTX 4050 laptop) | 10.3 FPS | **30.0 FPS** |

± is the standard deviation over persons. A mistake also counts as rejected when the jutsu is not recognized
at all, so the last-but-one row does not mean that MediaPipe judges mistakes better. The first row does not
involve the classifier. The scoring rules were fitted on data that includes the tested persons, so the
jutsu results may be optimistic. The numbers behind every table are in [results/](results/README.md).

## 1. Installation

Python 3.10 and git are required. The environment takes about 8 GB. **Run the steps in this order**; a single
`pip install -r` does not work (the reason is explained in `requirements-wilor.txt`).

```
conda create -n seals -c conda-forge python=3.10
conda activate seals
```

Install PyTorch first. Choose **one** line for your computer:

```
# NVIDIA GPU up to RTX 40 series
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
# NVIDIA RTX 50 series
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
# Mac (Apple Silicon; not tested by us)
python -m pip install torch==2.5.1 torchvision==0.20.1
```

Then, on every computer:

```
python -m pip install --no-build-isolation git+https://github.com/mattloper/chumpy@580566eafc9ac68b2614b64d6f7aaa84eebb70da
python -m pip install -r requirements-wilor.txt
python -m pip install --no-deps git+https://github.com/warmshao/WiLoR-mini@ebec42f94c389070cdd7dda6fd1bf0b4a659c960
python -m pip install --no-deps mediapipe==1.2.3
```

Check the installation:

```
python src/app.py --check
python -m pytest -q tests
```

The first command should end with `check OK`. `pip check` reports a missing `opencv-contrib-python` and the
torch version required by wilor-mini; both are expected.

## 2. Run the demo

```
python src/app.py                   # MediaPipe, no GPU needed
python src/app.py --tracker wilor   # WiLoR, needs an NVIDIA GPU; downloads about 2.5 GB the first time
```

| Key | Action |
|-|-|
| `C` | Coaching mode: choose a seal and practise it (`J` in its menu: practise a whole jutsu) |
| `V` | Switch between the full and the compact layout |
| `t` | Preview the effect of the next jutsu |
| `R` | Reset |
| `Q` / `Esc` | Quit |

For example, seal Ox, Hare, Monkey for Chidori (雷遁·千鳥). All jutsu are listed in `config/jutsu.yaml`.
A jutsu succeeds when its total score is at least 75:
`0.65 × weakest seal + 0.35 × speed`. See [docs/coaching.md](docs/coaching.md) (Chinese) for the details.

## 3. Reproduce the results

The recorded landmarks and labels are in this repository, so no webcam or video is needed. Run everything from
the repository root. Training uses an NVIDIA GPU by default.

**Hand detection** (a few seconds):

```
python experiments/evaluation/hand_detection.py
```

**Seal classification**, leave-one-person-out (60 models, about 3 minutes on an RTX 4050 laptop):

```
python experiments/evaluation/leave_one_person_out.py
```

**Coaching score simulation** (a few minutes on a CPU):

```
python experiments/coaching/simulate_coaching.py
```

**End-to-end jutsu recognition.** First train one classifier per tested person, without that person's data.
For WiLoR:

```
python src/cnn_holdout.py --base "negatives=2 negative_modes=keep_first,keep_second,far,swap side_lone_ignore=1 drop_hand_prob=0 lone_sources=all two_hand_seals=all lone_whole=1" --variant "p01: landmarks=wilor train=p02,p03,p04,p06 epochs=5 save=reports/heldout/cnn_wilor_no_p01.pt" --variant "p02: landmarks=wilor train=p01,p03,p04,p06 epochs=5 save=reports/heldout/cnn_wilor_no_p02.pt" --variant "p03: landmarks=wilor train=p01,p02,p04,p06 epochs=5 save=reports/heldout/cnn_wilor_no_p03.pt" --variant "p04: landmarks=wilor train=p01,p02,p03,p06 epochs=5 save=reports/heldout/cnn_wilor_no_p04.pt" --out reports/heldout/train_wilor.json
```

Then replay each person's recordings with the matching model (repeat for `p02`, `p03` and `p04`):

```
python src/eval_sequences.py --tracker wilor --persons p01 --model reports/heldout/cnn_wilor_no_p01.pt --out reports/heldout/eval_wilor_p01
```

For MediaPipe, replace `wilor` with `mediapipe` everywhere and remove
`lone_sources=all two_hand_seals=all lone_whole=1` from `--base`.

Retrained models are not bit-for-bit identical, so the numbers can differ slightly from the ones above.

**Train the demo model again** (saved to a new file, so the original is kept):

```
python src/cnn_holdout.py --base "negatives=2 negative_modes=keep_first,keep_second,far,swap side_lone_ignore=1 drop_hand_prob=0 lone_sources=all two_hand_seals=all lone_whole=1" --variant "final: landmarks=wilor train=p01,p02,p03,p04,p06 epochs=5 save=models/cnn_wilor_new.pt" --out reports/final_wilor.json
```

## 4. Data

| Folder | Content |
|-|-|
| `data/landmarks/`, `data/landmarks_wilor/` | Hand landmarks of 198 single-seal takes (26,174 frames), from MediaPipe and WiLoR |
| `data/labels/` | Segments of each take: start, end, label |
| `data/sequences/` | Landmarks of 81 complete jutsu: 61 correct, 20 with a deliberate mistake |

Files are named `<person>_<seal>_<angle>_<take>`. There are six participants: p01–p04 recorded 45 takes each,
p05 recorded 3 (not used for training), and p06 recorded 15 front-view takes.
**Raw videos are not included because they show the participants' faces.**

## 5. Repository structure

```
root/
├── src/
│   │  ── Preprocessing ──
│   ├── perception.py               # MediaPipe: image -> landmarks of both hands
│   ├── perception_wilor.py         # WiLoR: image -> landmarks of both hands
│   ├── features.py                 # landmarks -> feature vector; augmentation
│   ├── impute.py                   # fills in a hand that the tracker lost
│   │
│   │  ── Training data ──
│   ├── collect.py                  # recording and labeling tool for single seals
│   ├── record_sequence.py          # recording tool for complete jutsu
│   ├── extract_wilor.py            # recorded videos -> data/landmarks_wilor/
│   ├── extract_wilor_sequences.py  # the same for data/sequences/
│   ├── labels.py                   # label files and automatic segmentation
│   ├── dataset.py                  # landmarks + labels -> training data
│   │
│   │  ── Classifier ──
│   ├── classifier.py               # common interface of the classifiers
│   ├── cnn.py                      # 1D-CNN: model, training, evaluation
│   ├── cnn_holdout.py              # trains several models at once, held-out tests
│   ├── cnn_live.py                 # live view of the class probabilities
│   │
│   │  ── Sequence logic and scoring ──
│   ├── tracker.py                  # frame probabilities -> seals
│   ├── jutsu.py                    # seals -> jutsu
│   ├── verify.py                   # pose rules and hints for each seal
│   ├── coach.py                    # scores of seals and jutsu
│   ├── guide.py                    # animated guide hands
│   ├── lesson.py                   # jutsu lessons in coaching mode
│   │
│   │  ── Evaluation ──
│   ├── eval_sequences.py           # end-to-end test on recorded jutsu
│   ├── tune_sequences.py           # parameter study of the tracker and matcher
│   │
│   │  ── Application ──
│   ├── app.py                      # real-time demo
│   ├── app_config.py               # default models and rules of the demo
│   ├── effects.py                  # visual effects and text
│   └── config.py, schema.py        # shared paths, class list, and data types
│
├── config/                         # settings; no code change needed
│   ├── app.yaml                    # default model and rules for each tracker
│   ├── jutsu.yaml                  # jutsu -> order of seals
│   ├── score.yaml                  # scoring: pass mark, speed, strictness
│   ├── tracker.yaml                # thresholds, hold time, timeout
│   ├── verify_rules.yaml           # how the pose rules are made
│   ├── recording_script.yaml       # what to record: single seals
│   └── sequence_script.yaml        # what to record: jutsu and mistakes
│
├── data/                           # see section 4
│   ├── landmarks/                  # MediaPipe landmarks (.npz)
│   ├── landmarks_wilor/            # WiLoR landmarks (.npz)
│   ├── labels/                     # start_ms, end_ms, label (.csv)
│   └── sequences/                  # landmarks of complete jutsu
│
├── models/                         # trained classifiers and scoring rules
│
├── experiments/
│   ├── evaluation/                 # hand detection and leave-one-person-out tests
│   ├── coaching/                   # simulation of the coaching score
│   └── wilor/                      # comparison of WiLoR and MediaPipe
│
├── results/                        # result files for each table of the report
│
├── docs/                           # guides in Chinese
│   ├── coaching.md                 # coaching mode and scoring
│   └── guide_zh.md                 # recording, extraction, and demo
│
├── assets/seal_guide/              # example photo of each seal
│
├── tests/                          # unit tests
│
└── requirements-wilor.txt          # package versions (see section 1)
```

## 6. Record new data

```
python src/collect.py --person p07               # record and label single seals
python src/extract_wilor.py --persons p07        # WiLoR landmarks from the recorded videos
```

The recording steps, keys, and options are described in [docs/guide_zh.md](docs/guide_zh.md) (Chinese).

## License and third-party components

This repository is a course project for academic, non-commercial use. No open-source license is granted for our
code, models, or data.

WiLoR, MANO, and Ultralytics are not included. Users must install or download them separately and follow their
licenses:

- [WiLoR](https://github.com/rolpotamias/WiLoR): CC BY-NC-ND 4.0
- [WiLoR-mini](https://github.com/warmshao/WiLoR-mini)
- [MANO](https://mano.is.tue.mpg.de/license.html): MANO license
- [Ultralytics](https://github.com/ultralytics/ultralytics): AGPL-3.0

`models/hand_landmarker.task` is from [Google MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache-2.0).

We used Claude, an AI assistant, to help write and debug the code.
