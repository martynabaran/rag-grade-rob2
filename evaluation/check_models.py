"""
evaluation/check_models.py - which models of the registry does OpenRouter still serve, and at what price?

OpenRouter retires models regularly (check e.g. google/gemini-2.5-flash, the chatbot's default), and a
retired id only fails in the middle of a run. Run this BEFORE generate_answers.py / the notebooks:

    python evaluation/check_models.py                 # default generators, default judge, EVAL_MODEL_NAME
    python evaluation/check_models.py --all           # the whole registry as well
    python evaluation/check_models.py --search gemini flash lite      # find ids (all words must match)
    python evaluation/check_models.py google/gemini-3.1-flash-lite qwen/qwen3-235b-a22b-2507   # any ids

The list comes from the public https://openrouter.ai/api/v1/models endpoint (no key needed).
Prices are USD per 1M tokens (input / output); models with "thinking" also bill the hidden
reasoning tokens as output, so the real cost of a reasoning model is higher than the list price.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

URL = "https://openrouter.ai/api/v1/models"


def fetch_models() -> dict[str, dict]:
    req = urllib.request.Request(URL, headers={"User-Agent": "rag-grade-rob2-check"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)["data"]
    return {m["id"]: m for m in data}


def price(m: dict) -> str:
    p = m.get("pricing") or {}
    try:
        return f"${float(p['prompt']) * 1e6:.3g} / ${float(p['completion']) * 1e6:.3g}"
    except (KeyError, TypeError, ValueError):
        return "n/a"


def report(ids: list[str], catalog: dict[str, dict], label: str) -> int:
    print(f"\n{label}")
    missing = 0
    for mid in dict.fromkeys(ids):
        m = catalog.get(mid)
        if m:
            print(f"  OK       {mid:48s} {price(m):>18s}  ctx {m.get('context_length', '?')}")
        else:
            missing += 1
            vendor, _, name = mid.partition("/")
            stem = name.split("-")[0]
            near = [i for i in catalog if i.startswith(vendor + "/") and stem in i][:4]
            print(f"  MISSING  {mid:48s} -> similar: {', '.join(near) or 'none'}")
    return missing


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="extra model ids to check")
    ap.add_argument("--all", action="store_true", help="also check the full registries")
    ap.add_argument("--search", nargs="+", metavar="WORD", help="list ids containing all the words")
    args = ap.parse_args()

    catalog = fetch_models()
    print(f"{len(catalog)} models listed by OpenRouter")

    if args.search:
        words = [w.lower() for w in args.search]
        for mid, m in sorted(catalog.items()):
            if all(w in mid.lower() for w in words):
                print(f"  {mid:55s} {price(m):>18s}")
        return

    from evaluation.models import ALL_GENERATOR_MODELS, ALL_JUDGE_MODELS, GENERATOR_MODELS, JUDGE_MODELS

    bad = report([m.id for m in GENERATOR_MODELS], catalog, "Default generators (GENERATOR_MODELS)")
    bad += report([m.id for m in JUDGE_MODELS], catalog, "Default judge(s) (JUDGE_MODELS)")
    env_judges = [t.strip() for t in os.getenv("EVAL_JUDGE_MODELS", "").split(",") if "/" in t]
    if env_judges:
        bad += report(env_judges, catalog, "Judges from EVAL_JUDGE_MODELS")
    eval_model = os.getenv("EVAL_MODEL_NAME", "openai/gpt-4.1-mini")
    bad += report([eval_model], catalog, "Metrics model (EVAL_MODEL_NAME)")
    if args.ids:
        bad += report(args.ids, catalog, "Requested ids")
    if args.all:
        report([m.id for m in ALL_GENERATOR_MODELS], catalog, "Full generator registry")
        report([m.id for m in ALL_JUDGE_MODELS], catalog, "Previous judges")
    print("\n" + ("All checked models are available." if not bad else f"{bad} model(s) MISSING - replace them before the run."))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()