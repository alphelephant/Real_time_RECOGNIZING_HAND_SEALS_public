# WiLoR landmarks for the jutsu recordings of record_sequence.py: extract_wilor.py on data/sequences/.
"""
Same tool, same options as extract_wilor.py (README section 6), only other folders:
    data/sequences/raw/<stem>.mp4 + data/sequences/landmarks/<stem>.npz -> data/sequences/landmarks_wilor/<stem>.npz

    python src/extract_wilor_sequences.py --persons p04
    python src/extract_wilor_sequences.py --persons p04 --cpu

Runs with one worker (the folder change does not reach extra worker processes). Its messages
still say data/raw and data/landmarks: read them as data/sequences/raw and .../landmarks.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import extract_wilor  # noqa: E402
from record_sequence import SEQ_DIR, SEQ_LANDMARKS_DIR, SEQ_RAW_DIR  # noqa: E402

if __name__ == "__main__":
    extract_wilor.RAW_DIR = SEQ_RAW_DIR
    extract_wilor.LANDMARKS_DIR = SEQ_LANDMARKS_DIR
    extract_wilor.OUT_DIR = SEQ_DIR / "landmarks_wilor"
    argv = sys.argv[1:]
    if "--workers" in argv:
        i = argv.index("--workers")
        del argv[i:i + 2]
    sys.argv = [sys.argv[0], *argv, "--workers", "1"]
    extract_wilor.main()
