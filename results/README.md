# Results

The numbers behind the tables of the report. Commands are run from the repository root.

| File | Report | Made by |
|-|-|-|
| `hand_detection.csv` | Table I | `python experiments/evaluation/hand_detection.py` |
| `classification_p06.json`, `confusion_matrix_p06.png` | Table II, Fig. 2 | one model trained on p01–p04 and tested on p06 (same setup as the p06 rows of Table III) |
| `leave_one_person_out.csv` | Table III | `python experiments/evaluation/leave_one_person_out.py` |
| `coaching_simulation.txt` | Table IV | `python experiments/coaching/simulate_coaching.py` |
| `end_to_end.csv` | Tables V and VI | `src/cnn_holdout.py`, then `src/eval_sequences.py` (section 3 of the main README) |

- `leave_one_person_out.csv` has one row per model. Table III averages the three seeds of each person, then
  gives the mean and standard deviation over the five persons.
- `end_to_end.csv` has one row per recorded jutsu. An empty `mistake` means a correct take.
- Training on a GPU is not exactly repeatable. In a second run of all 60 models of Table III, the averages
  changed by at most about 0.01.
- Table II is a single, separately trained model, so it differs from the p06 rows of Table III (random
  initial weights and shuffling).
