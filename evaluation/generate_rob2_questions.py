"""Generate RoB2 questions per difficulty level, spread over the RoB2 source documents."""

import argparse
import math
from pathlib import Path

from question_gen import run

ROOT = Path(__file__).resolve().parent.parent
PARSED_DIR = ROOT / "data" / "parsed_rob2"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-level", type=int, default=15, help="approx. questions per level")
    args = ap.parse_args()
    n_docs = len(list(PARSED_DIR.glob("*.json"))) or 1
    run(
        "RoB2 (Cochrane Risk of Bias 2.0)",
        PARSED_DIR,
        ROOT / "evaluation" / "datasets" / "questions_rob2_extended.csv",
        math.ceil(args.per_level / n_docs),
    )
