"""
evaluation/generate_answers.py - generate chatbot answers for MANY generator models.

For every (dataset, model) pair the RAG pipeline of the production chatbot (same FAISS index, same
system prompt, k=5) answers every question of the dataset. Answers and the retrieved contexts are
cached to

    evaluation/results/answers/<dataset>/<model-slug>.csv

so that automated_evaluation_extended.ipynb and llm_judge.ipynb score exactly the same answers.
The run is resumable: questions that already have an answer are skipped, and a model that fails
repeatedly (wrong id, no credit, rate limit) is skipped instead of aborting the whole run.

Datasets (evaluation/common.py, built by evaluation/datasets/build_eval_datasets.py):
  grade_screening   17 expert questions (A/B/C)          rob2_expert           65 expert questions
  grade_testset_sample / grade_testset_full  ("02. Test questions")
  grade_feedback    chat turns of the GRADE meeting: answered WITH the conversation history
                    (the original assistant answers are replayed as history), no reference answers

Usage (from the repository root):
  python evaluation/generate_answers.py                          # stage 1: screening + RoB2, all models
  python evaluation/generate_answers.py --datasets grade_testset_sample --models large,medium
  python evaluation/generate_answers.py --datasets grade_feedback --models google/gemini-3.1-flash-lite
  python evaluation/generate_answers.py --datasets grade_screening --n-per-group 2 --models google/gemini-3.1-flash-lite   # smoke test
  EVAL_GEN_MODELS=open EVAL_DATASETS=rob2_expert python evaluation/generate_answers.py

Requires OPENROUTER_API_KEY in the environment or .env.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from evaluation.common import (  # noqa: E402
    DATASETS, Dataset, answers_path, build_chat_llm, load_dataset, select_datasets,
)
from evaluation.models import GENERATOR_MODELS, select_models, slug  # noqa: E402

TOP_K = 5
ABORT_AFTER_FAILURES = 5   # failures before a model is given up on (when it has produced nothing yet)


def _load_index(ds: Dataset):
    from langchain_community.vectorstores import FAISS

    from rag_core import get_embeddings

    return FAISS.load_local(
        ds.cfg.index_dir, get_embeddings(), allow_dangerous_deserialization=True
    )


def _answer_one(row: dict, index, llm, ds: Dataset) -> tuple[str, list[str]]:
    """qa: plain RAG (rag_answer). conversation: the production path with history, relevance guard."""
    if ds.kind == "conversation":
        from rag_core import rag_answer_with_sources

        history = json.loads(row["history_json"]) if row.get("history_json") else []
        answer, contexts, _ = rag_answer_with_sources(
            row["question"], index, llm, k=TOP_K,
            system_prompt=ds.cfg.system_prompt, history=history,
        )
        return answer, contexts
    from rag_core import rag_answer

    return rag_answer(row["question"], index, llm, k=TOP_K, system_prompt=ds.cfg.system_prompt)


def generate_for_model(ds: Dataset, df: pd.DataFrame, index, model_id: str, workers: int) -> int:
    """Fill the answer cache of one model. Returns the number of new answers."""
    path = answers_path(ds, slug(model_id))
    path.parent.mkdir(parents=True, exist_ok=True)

    done: dict[str, dict] = {}
    if path.exists():
        old = pd.read_csv(path)
        done = {r["id"]: r.to_dict() for _, r in old.iterrows() if str(r.get("chatbot_answer", "")).strip()}

    todo = df[~df["id"].isin(done)]
    if todo.empty:
        print(f"  [{ds.name}/{slug(model_id)}] cached ({len(done)} answers)")
        return 0

    llm = build_chat_llm(model_id)
    rows = dict(done)
    failures = 0
    new = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_answer_one, row.to_dict(), index, llm, ds): row for _, row in todo.iterrows()
        }
        for fut in as_completed(futures):
            row = futures[fut]
            try:
                answer, contexts = fut.result()
                if not str(answer).strip():
                    raise ValueError("empty answer")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"    ! {slug(model_id)}: {type(exc).__name__}: {str(exc)[:120]}")
                if failures >= ABORT_AFTER_FAILURES and new == 0:
                    print(f"  [{ds.name}/{slug(model_id)}] giving up - check the model id / credit")
                    for f in futures:
                        f.cancel()
                    break
                continue
            rec = row.to_dict()
            rec.update(
                generator_model=model_id,
                chatbot_answer=answer,
                retrieved_contexts=json.dumps(contexts, ensure_ascii=False),
            )
            rows[row["id"]] = rec
            new += 1

    if rows:
        out = pd.DataFrame(list(rows.values()))
        out["generator_model"] = model_id
        order = {q: i for i, q in enumerate(df["id"])}  # keep the dataset order
        out = out.sort_values("id", key=lambda s: s.map(order)).reset_index(drop=True)
        out.to_csv(path, index=False)
    missing = len(df) - len(rows)
    print(
        f"  [{ds.name}/{slug(model_id)}] +{new} new, {len(rows)}/{len(df)} total"
        + (f", {missing} missing" if missing else "")
        + f" ({time.time() - t0:.0f}s)"
    )
    return new


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=None, help="ids and/or tier / family / access (small, llama, open, ...)")
    ap.add_argument("--datasets", default=None, help=f"comma-separated, from: {', '.join(DATASETS)}")
    ap.add_argument("--n-per-group", type=int, default=None, help="only the first N questions per group")
    ap.add_argument("--workers", type=int, default=int(os.getenv("EVAL_WORKERS", "8")))
    args = ap.parse_args()

    if not os.getenv("OPENROUTER_API_KEY"):
        sys.exit("OPENROUTER_API_KEY is not set")
    if args.models:
        os.environ["EVAL_GEN_MODELS"] = args.models
    if args.datasets:
        os.environ["EVAL_DATASETS"] = args.datasets
    models = select_models(GENERATOR_MODELS, "EVAL_GEN_MODELS")
    datasets = select_datasets()
    print(f"{len(models)} model(s): " + ", ".join(slug(m.id) for m in models))

    indices: dict[str, object] = {}
    for ds in datasets:
        df = load_dataset(ds, args.n_per_group)
        print(f"\n== {ds.name}: {len(df)} {'turns' if ds.kind == 'conversation' else 'questions'} ==")
        if ds.domain not in indices:
            indices[ds.domain] = _load_index(ds)
        for spec in models:
            generate_for_model(ds, df, indices[ds.domain], spec.id, args.workers)


if __name__ == "__main__":
    main()
