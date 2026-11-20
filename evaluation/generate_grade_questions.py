"""Generate 1 question per GRADE PDF per difficulty level (34 PDFs x 3 = 102)."""

import argparse
from pathlib import Path

from question_gen import run

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", nargs="*", help="PDF ids to process, e.g. 9 10 21_1")
    ap.add_argument("--per-doc", type=int, default=1, help="questions per PDF per level")
    args = ap.parse_args()
    run(
        "GRADE",
        ROOT / "data" / "parsed_grade",
        ROOT / "evaluation" / "datasets" / "questions_grade_extended.csv",
        args.per_doc,
        args.docs,
    )
