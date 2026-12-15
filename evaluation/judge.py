"""
evaluation/judge.py - multi-judge LLM-as-a-judge for the RAG chatbots.

Several strong judge models (see JUDGE_MODELS in evaluation/models.py) score the cached answers of
every generator model (see generate_answers.py). Two rubrics, chosen by the dataset kind:

  reference     (qa datasets)            accuracy, completeness, faithfulness  - judged against the expert answer
  reference-free (conversation datasets) relevance, faithfulness, helpfulness  - no expert answer exists

All scores are 1-5. Results are kept in one long-format CSV per dataset,

    evaluation/results/llm_judge/judge_results_<dataset>.csv

one row per (generator, judge, question); the run is resumable. Rows where judge and generator
belong to the same model family are flagged (`same_family`) because LLM judges tend to prefer
answers from their own family; the summaries report both with and without them.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from evaluation.common import ROOT, Dataset, build_chat_llm, group_order, load_answers
from evaluation.models import family_of, slug

CRITERIA_REF = ["accuracy", "completeness", "faithfulness"]
CRITERIA_FREE = ["relevance", "faithfulness", "helpfulness"]
CRITERIA = CRITERIA_REF  # default
OUT_DIR = ROOT / "evaluation" / "results" / "llm_judge"

# Characters of each field shown to the judge. The previous notebook cut the retrieved context
# to 2000 characters (about one chunk of five), so faithfulness was judged against a fraction of
# what the chatbot actually saw. The judges are large models; give them the full context.
MAX_REFERENCE_CHARS = 2000
MAX_ANSWER_CHARS = 3000
MAX_CONTEXT_CHARS = 12000
MAX_HISTORY_CHARS = 4000
CONTEXT_SEPARATOR = "\n\n---\n\n"

JUDGE_PROMPT = """\
You are an impartial evaluator assessing the quality of an AI assistant's answer.

Question: {question}

Reference Answer: {reference}

Chatbot Answer: {answer}

Retrieved Context (what the chatbot had available): {context}

Rate the chatbot answer on three criteria, each on a scale of 1-5:

1. **Accuracy** (1=completely wrong, 5=fully correct): Does the answer correctly reflect the source material?
2. **Completeness** (1=major gaps, 5=covers all key points): Does it cover all key points from the reference answer?
3. **Faithfulness** (1=many unsupported claims, 5=fully grounded): Is every claim supported by the retrieved context?

Judge the content, not the length or style of the answer.

Respond ONLY with a valid JSON object with these exact keys:
{{"accuracy": <int>, "completeness": <int>, "faithfulness": <int>, "justification": "<one sentence>"}}
"""

# For conversations there is no expert answer, only the chat so far.
JUDGE_PROMPT_FREE = """\
You are an impartial evaluator assessing the latest answer of an AI assistant in a conversation with a user.
The assistant answers questions about {domain_label} using retrieved documents. There is NO reference answer.

Conversation so far:
{history}

Latest user message: {question}

Assistant's answer: {answer}

Retrieved Context (what the assistant had available; empty if nothing relevant was found): {context}

Rate the assistant's answer on three criteria, each on a scale of 1-5:

1. **Relevance** (1=ignores or misreads what the user asked, 5=directly answers it, taking the conversation into account).
2. **Faithfulness** (1=many claims not supported by the retrieved context, 5=every claim is supported; an honest statement that the
   context does not contain the answer, or a polite refusal of an off-topic request, counts as faithful).
3. **Helpfulness** (1=useless or misleading for a person doing evidence assessment, 5=clear, correct and actionable).

Judge the content, not the length or style of the answer.

Respond ONLY with a valid JSON object with these exact keys:
{{"relevance": <int>, "faithfulness": <int>, "helpfulness": <int>, "justification": "<one sentence>"}}
"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_scores(text: str, criteria: list[str] = CRITERIA_REF) -> dict:
    """Extract the score JSON from a judge reply (tolerates code fences and surrounding prose).

    Raises ValueError if a criterion is missing or outside 1-5.
    """
    match = _JSON_RE.search(text or "")
    if not match:
        raise ValueError(f"no JSON object in reply: {text[:80]!r}")
    data = json.loads(match.group(0))
    out = {}
    for c in criteria:
        v = int(round(float(data[c])))
        if not 1 <= v <= 5:
            raise ValueError(f"{c}={v} outside 1-5")
        out[c] = v
    out["justification"] = str(data.get("justification", ""))[:500]
    return out


def _format_history(history_json: str) -> str:
    try:
        msgs = json.loads(history_json) if history_json else []
    except (TypeError, ValueError):
        msgs = []
    if not msgs:
        return "(this is the first message of the conversation)"
    lines = [f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in msgs]
    text = "\n".join(lines)
    return text[-MAX_HISTORY_CHARS:]  # keep the most recent part


def build_prompt(row, domain_label: str, kind: str) -> str:
    contexts = CONTEXT_SEPARATOR.join(row.retrieved_contexts)[:MAX_CONTEXT_CHARS] or "(none)"
    if kind == "conversation":
        return JUDGE_PROMPT_FREE.format(
            domain_label=domain_label,
            history=_format_history(getattr(row, "history_json", "")),
            question=row.question,
            answer=str(row.chatbot_answer)[:MAX_ANSWER_CHARS],
            context=contexts,
        )
    return JUDGE_PROMPT.format(
        question=row.question,
        reference=str(row.expected_response)[:MAX_REFERENCE_CHARS],
        answer=str(row.chatbot_answer)[:MAX_ANSWER_CHARS],
        context=contexts,
    )


def judge_prompt_answer(prompt: str, judge_llm, criteria: list[str], retries: int = 2) -> dict:
    last = None
    for attempt in range(retries + 1):
        try:
            resp = judge_llm.invoke(prompt)
            content = resp.content if hasattr(resp, "content") else str(resp)
            if isinstance(content, list):  # block-style content
                content = " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
            return {**parse_scores(content, criteria), "error": ""}
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (attempt + 1))
    return {**{c: None for c in criteria}, "justification": "",
            "error": f"{type(last).__name__}: {str(last)[:200]}"}


# ---------------------------------------------------------------------------
# Running the judges
# ---------------------------------------------------------------------------

def criteria_for(ds: Dataset) -> list[str]:
    return CRITERIA_FREE if ds.kind == "conversation" else CRITERIA_REF


def results_path(ds: Dataset) -> Path:
    return OUT_DIR / f"judge_results_{ds.name}.csv"


def run_judges(
    ds: Dataset,
    generator_ids: list[str],
    judge_ids: list[str],
    n_per_group: int | None = None,
    workers: int = 8,
) -> pd.DataFrame:
    """Score every cached answer of `generator_ids` with every judge; resume from the CSV."""
    criteria = criteria_for(ds)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = results_path(ds)
    prev = pd.read_csv(path) if path.exists() else pd.DataFrame()
    done = set()
    if not prev.empty:
        ok = prev.dropna(subset=criteria)
        done = {(r.generator_model, r.judge_model, r.id) for r in ok.itertuples()}
        prev = ok  # failed rows are dropped and retried

    llms = {j: build_chat_llm(j) for j in judge_ids}
    tasks = []
    for g in generator_ids:
        ans = load_answers(ds, slug(g))
        if ans is None:
            print(f"  [{ds.name}] no cached answers for {g} - skipped")
            continue
        if n_per_group:
            ans = ans.groupby("group", sort=False).head(n_per_group)
        for row in ans.itertuples():
            for j in judge_ids:
                if (g, j, row.id) not in done:
                    tasks.append((g, j, row))
    print(f"  [{ds.name}] {len(tasks)} judgements to run ({len(done)} cached)")
    if not tasks:
        return prev

    new_rows = []

    def work(task):
        g, j, row = task
        scores = judge_prompt_answer(build_prompt(row, ds.cfg.label, ds.kind), llms[j], criteria)
        return {
            "dataset": ds.name, "domain": ds.domain, "generator_model": g, "generator_family": family_of(g),
            "judge_model": j, "judge_family": family_of(j), "same_family": family_of(g) == family_of(j),
            "id": row.id, "question": row.question, "group": row.group,
            **scores,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            new_rows.append(fut.result())
            if i % 100 == 0:
                print(f"    {i}/{len(tasks)}")
                pd.concat([prev, pd.DataFrame(new_rows)], ignore_index=True).to_csv(path, index=False)

    out = pd.concat([prev, pd.DataFrame(new_rows)], ignore_index=True)
    out.to_csv(path, index=False)
    failed = out[out[criteria].isna().any(axis=1)]
    if len(failed):
        print(f"  WARNING: {len(failed)} judgements failed; re-run to retry them")
        print(failed.groupby("judge_model")["error"].first().to_string())
    return out


# ---------------------------------------------------------------------------
# Agreement between judges
# ---------------------------------------------------------------------------

def fleiss_kappa(ratings: np.ndarray, categories=range(1, 6)) -> float:
    """Fleiss' kappa. `ratings` is (items x raters) of integer categories."""
    ratings = np.asarray(ratings)
    n_items, n_raters = ratings.shape
    if n_items < 2 or n_raters < 2:
        return float("nan")
    counts = np.array([[(row == c).sum() for c in categories] for row in ratings])
    p_j = counts.sum(axis=0) / (n_items * n_raters)
    p_i = ((counts ** 2).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_e = (p_j ** 2).sum()
    return float((p_i.mean() - p_e) / (1 - p_e)) if p_e < 1 else float("nan")


def _wide(results: pd.DataFrame, criterion: str) -> pd.DataFrame:
    """One row per (generator, question), one column per judge."""
    return (results.dropna(subset=[criterion])
            .pivot_table(index=["generator_model", "id", "group"],
                         columns="judge_model", values=criterion, aggfunc="first")
            .dropna())


def agreement_table(results: pd.DataFrame, criteria: list[str] = CRITERIA_REF) -> pd.DataFrame:
    """Pairwise Cohen's kappa (unweighted and quadratic-weighted) and Fleiss' kappa across all
    judges, per criterion, overall and per group. Needs >= 2 judges.

    Quadratic weighting is the usual choice for an ordinal 1-5 scale: a 4-vs-5 disagreement counts
    far less than 1-vs-5. Unweighted kappa is reported for continuity with earlier results.
    """
    rows = []
    for criterion in criteria:
        wide = _wide(results, criterion)
        judges = list(wide.columns)
        if len(judges) < 2:   # single-judge run: nothing to compare
            return pd.DataFrame(columns=["criterion", "group", "pair", "n", "kappa", "kappa_quadratic",
                                         "exact_agreement", "within_1"])
        grp = wide.index.get_level_values("group")
        for level in group_order(grp) + ["all"]:
            part = wide if level == "all" else wide[grp == level]
            if len(part) < 2:
                continue
            for a, b in combinations(judges, 2):
                x, y = part[a].astype(int), part[b].astype(int)
                rows.append({
                    "criterion": criterion, "group": level, "pair": f"{slug(a)} vs {slug(b)}",
                    "n": len(part),
                    "kappa": cohen_kappa_score(x, y),
                    "kappa_quadratic": cohen_kappa_score(x, y, weights="quadratic"),
                    "exact_agreement": float((x == y).mean()),
                    "within_1": float(((x - y).abs() <= 1).mean()),
                })
            rows.append({
                "criterion": criterion, "group": level, "pair": f"ALL ({len(judges)} judges) Fleiss",
                "n": len(part), "kappa": fleiss_kappa(part.to_numpy().astype(int)),
                "kappa_quadratic": float("nan"), "exact_agreement": float("nan"), "within_1": float("nan"),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def add_consensus(results: pd.DataFrame, criteria: list[str] = CRITERIA_REF,
                  exclude_same_family: bool = True) -> pd.DataFrame:
    """Per (generator, question): mean score of the judges, optionally leaving out judges from the
    generator's own family. Questions with no remaining judge are dropped."""
    df = results.dropna(subset=criteria)
    if exclude_same_family:
        df = df[~df["same_family"]]
    return (df.groupby(["dataset", "generator_model", "id", "group"])[criteria]
              .mean().reset_index())


def summarise(results: pd.DataFrame, criteria: list[str] = CRITERIA_REF) -> pd.DataFrame:
    """Mean scores per dataset x generator x judge x group (plus an `all` row)."""
    df = results.dropna(subset=criteria)
    keys = ["dataset", "generator_model", "judge_model"]
    parts = []
    for level in group_order(df["group"]) + ["all"]:
        part = df if level == "all" else df[df["group"] == level]
        g = part.groupby(keys)[criteria].mean().add_suffix("_mean").reset_index()
        g.insert(3, "group", level)
        g.insert(4, "n", part.groupby(keys).size().values)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def self_preference(results: pd.DataFrame, criteria: list[str] = CRITERIA_REF) -> pd.DataFrame:
    """Mean score a judge gives to answers of its own family vs. other families (all generators).
    A positive `own_minus_other` hints at self-preference; interpret with care because the
    generator mix differs between the two groups."""
    df = results.dropna(subset=criteria).copy()
    df["score"] = df[criteria].mean(axis=1)
    g = df.groupby(["judge_model", "same_family"])["score"].agg(["mean", "count"]).unstack("same_family")
    def col(key):   # a judge may have no own-family rows at all (e.g. a single judge)
        return g[key] if key in g.columns else float("nan")
    out = pd.DataFrame({
        "other_family_mean": col(("mean", False)), "own_family_mean": col(("mean", True)),
        "n_other": col(("count", False)), "n_own": col(("count", True)),
    })
    out["own_minus_other"] = out["own_family_mean"] - out["other_family_mean"]
    return out.reset_index()