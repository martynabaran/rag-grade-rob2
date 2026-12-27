"""
evaluation/benchmark_price_accuracy.py - which model makes most sense for its price?

Every model answers the expert questions (grade_screening + rob2_expert) through the PRODUCTION
pipeline (rag_answer_with_sources: source priority, relevance threshold, [NO_ANSWER] rule), and the
cost billed by OpenRouter, the token counts and the latency of each answer are recorded. The default
judges then score the answers against the expert reference.

The conflict check and the intent check run on their own fixed models, so their cost does not depend
on the model being compared and they are left out.

Usage (from the repository root, needs OPENROUTER_API_KEY; resumable):
  python evaluation/benchmark_price_accuracy.py
  python evaluation/benchmark_price_accuracy.py --models openai/gpt-oss-120b mistralai/mistral-nemo
Output: evaluation/results/benchmark/{answers,judgements,summary}.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from langchain_community.vectorstores import FAISS  # noqa: E402

from evaluation.common import DATASETS, RESULTS_DIR, build_chat_llm, load_dataset  # noqa: E402
from evaluation.judge import CRITERIA_REF, build_prompt, judge_prompt_answer  # noqa: E402
from evaluation.models import JUDGE_MODELS, family_of  # noqa: E402
from rag_core import FALLBACK_NOTICE, build_llm, get_embeddings, rag_answer_with_sources  # noqa: E402

OUT = RESULTS_DIR / "benchmark"
BENCHMARK_DATASETS = ["grade_screening", "rob2_expert"]
MODELS = [
    "meta-llama/llama-3.1-8b-instruct",
    "mistralai/mistral-nemo",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "openai/gpt-4.1-nano",
    "mistralai/mistral-small-3.2-24b-instruct",
    "qwen/qwen3-235b-a22b-2507",
]


class Recorder:
    """Wraps a chat model and adds up cost and tokens of its calls (one per question)."""

    def __init__(self, llm):
        self.llm = llm
        self.cost = self.input_tokens = self.output_tokens = 0

    def invoke(self, prompt):
        response = self.llm.invoke(prompt)
        usage = response.response_metadata.get("token_usage") or {}
        self.cost += usage.get("cost") or 0
        self.input_tokens += usage.get("prompt_tokens") or 0
        self.output_tokens += usage.get("completion_tokens") or 0
        return response


def answer_one(model: str, llm, index, ds, row: dict) -> dict:
    recorder = Recorder(llm)
    start = time.time()
    try:
        answer, contexts, _ = rag_answer_with_sources(
            row["question"], index, recorder,
            system_prompt=ds.cfg.system_prompt, domain=ds.domain,
        )
        error = "" if answer.strip() else "empty answer"
    except Exception as exc:  # noqa: BLE001
        answer, contexts, error = "", [], f"{type(exc).__name__}: {str(exc)[:200]}"
    return {
        "dataset": ds.name, "id": row["id"], "group": row["group"], "question": row["question"],
        "expected_response": row["expected_response"], "generator_model": model,
        "chatbot_answer": answer, "retrieved_contexts": json.dumps(contexts, ensure_ascii=False),
        "seconds": round(time.time() - start, 2), "cost_usd": recorder.cost,
        "input_tokens": recorder.input_tokens, "output_tokens": recorder.output_tokens,
        "fallback": answer.startswith(FALLBACK_NOTICE), "error": error,
    }


def generate(models: list[str], workers: int) -> pd.DataFrame:
    path = OUT / "answers.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not done.empty:
        done = done[done["error"].isna() | (done["error"] == "")]  # retry failures
    have = set() if done.empty else set(zip(done["generator_model"], done["dataset"], done["id"]))
    indices: dict[str, FAISS] = {}
    for model in models:
        llm = build_llm(model)
        llm.extra_body = {**(llm.extra_body or {}), "usage": {"include": True}}
        for name in BENCHMARK_DATASETS:
            ds = DATASETS[name]
            if ds.domain not in indices:
                indices[ds.domain] = FAISS.load_local(
                    ds.cfg.index_dir, get_embeddings(), allow_dangerous_deserialization=True
                )
            rows = [r for r in load_dataset(ds).to_dict("records") if (model, name, r["id"]) not in have]
            if not rows:
                continue
            with ThreadPoolExecutor(workers) as pool:
                new = list(pool.map(lambda r: answer_one(model, llm, indices[ds.domain], ds, r), rows))
            done = pd.concat([done, pd.DataFrame(new)], ignore_index=True)
            done.to_csv(path, index=False)
            print(f"{model} / {name}: {len(new)} answers, {sum(bool(r['error']) for r in new)} errors", flush=True)
    return done[done["generator_model"].isin(models)]


def judge(answers: pd.DataFrame, workers: int) -> pd.DataFrame:
    path = OUT / "judgements.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not done.empty:
        done = done.dropna(subset=CRITERIA_REF)
    keys = ["generator_model", "judge_model", "dataset", "id"]
    have = set() if done.empty else set(done[keys].itertuples(index=False, name=None))
    judges = {spec.id: build_chat_llm(spec.id) for spec in JUDGE_MODELS}
    tasks = [
        (row, judge_id)
        for row in answers[answers["error"].fillna("") == ""].to_dict("records")
        for judge_id in judges
        if (row["generator_model"], judge_id, row["dataset"], row["id"]) not in have
    ]
    print(f"{len(tasks)} judgements to run", flush=True)

    def work(task):
        row, judge_id = task
        ds = DATASETS[row["dataset"]]
        item = SimpleNamespace(**{**row, "retrieved_contexts": json.loads(row["retrieved_contexts"])})
        scores = judge_prompt_answer(build_prompt(item, ds.cfg.label, ds.kind), judges[judge_id], CRITERIA_REF)
        return {
            "generator_model": row["generator_model"], "judge_model": judge_id,
            "dataset": row["dataset"], "id": row["id"],
            "same_family": family_of(row["generator_model"]) == family_of(judge_id), **scores,
        }

    with ThreadPoolExecutor(workers) as pool:
        new = []
        for i, result in enumerate(pool.map(work, tasks), 1):
            new.append(result)
            if i % 100 == 0 or i == len(tasks):
                pd.concat([done, pd.DataFrame(new)], ignore_index=True).to_csv(path, index=False)
                print(f"  {i}/{len(tasks)}", flush=True)
    return pd.concat([done, pd.DataFrame(new)], ignore_index=True)


def summarise(answers: pd.DataFrame, judgements: pd.DataFrame) -> pd.DataFrame:
    scored = judgements[~judgements["same_family"].astype(bool)].dropna(subset=CRITERIA_REF).copy()
    scored["score"] = scored[CRITERIA_REF].mean(axis=1)
    per_question = scored.groupby(["generator_model", "dataset", "id"])["score"].mean()
    by_dataset = per_question.groupby(["generator_model", "dataset"]).mean().unstack("dataset")
    ok = answers[answers["error"].fillna("") == ""].groupby("generator_model")
    out = pd.DataFrame({
        "score_grade": by_dataset.get("grade_screening"),
        "score_rob2": by_dataset.get("rob2_expert"),
        "score_all": per_question.groupby("generator_model").mean(),
        "usd_per_1000_questions": ok["cost_usd"].mean() * 1000,
        "median_seconds": ok["seconds"].median(),
        "p90_seconds": ok["seconds"].quantile(0.9),
        "answered": ok.size(),
        "failed": answers[answers["error"].fillna("") != ""].groupby("generator_model").size(),
    }).fillna({"failed": 0})
    return out.sort_values("score_all", ascending=False).round(3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    answers = generate(args.models, args.workers)
    table = summarise(answers, judge(answers, args.workers))
    table.to_csv(OUT / "summary.csv", index_label="model")
    print(table.to_string())


if __name__ == "__main__":
    main()
