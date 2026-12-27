"""
evaluation/common.py - shared helpers for the multi-model evaluation and the LLM judges:
domain configuration (index, system prompt, dataset), LLM construction and answer caching.

Datasets are described in DATASETS (built by evaluation/datasets/build_eval_datasets.py).
Does not import grade_rag.py / rob2_rag.py (those are notebook exports that build the chatbot
and launch a Gradio demo at import time).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.models import uses_temperature  # noqa: E402
from sources import GRADE_CACHE_DIR, ROB2_CACHE_DIR  # noqa: E402

ANSWERS_DIR = ROOT / "evaluation" / "results" / "answers"

GRADE_SYSTEM_PROMPT = (
    "You are an expert assistant specialising in the GRADE methodology for evidence-based "
    "healthcare guidelines. Answer the user's question based ONLY on the retrieved GRADE Book "
    "content below. Do not fabricate or speculate beyond what is in the context. "
    "If the context does not contain enough information, say so explicitly. "
    "Use precise GRADE terminology (certainty of evidence, rating down/up, domains, etc.)."
)

ROB2_SYSTEM_PROMPT = (
    "You are an expert assistant specialising in the Cochrane Risk of Bias tool 2.0 (RoB2). "
    "RoB2 assesses risk of bias in randomized trials across five domains: "
    "(1) randomization process, (2) deviations from intended interventions, "
    "(3) missing outcome data, (4) outcome measurement, (5) selection of the reported result. "
    "Answer the user's question based ONLY on the retrieved RoB2 content below. "
    "Do not fabricate or speculate beyond what is in the context. "
    "If the context does not contain enough information, say so explicitly. "
    "Use precise RoB2 terminology (signalling questions, bias judgments: Low/Some concerns/High, etc.)."
)


@dataclass(frozen=True)
class DomainCfg:
    name: str            # "GRADE" | "RoB2"
    index_dir: str
    system_prompt: str
    label: str           # used in the judge prompt


DOMAINS: dict[str, DomainCfg] = {
    "GRADE": DomainCfg("GRADE", GRADE_CACHE_DIR, GRADE_SYSTEM_PROMPT, "the GRADE methodology (GRADE Book)"),
    "RoB2": DomainCfg("RoB2", ROB2_CACHE_DIR, ROB2_SYSTEM_PROMPT, "the Cochrane risk-of-bias tool RoB 2"),
}

DATASET_DIR = ROOT / "evaluation" / "datasets"
RESULTS_DIR = ROOT / "evaluation" / "results"


@dataclass(frozen=True)
class Dataset:
    name: str
    domain: str                 # key of DOMAINS
    path: Path
    kind: str                   # "qa" (reference answers) | "conversation" (chat turns, no reference)
    description: str
    sep: str = ","
    legacy: bool = False        # generated datasets of the earlier evaluation (reviewed == yes only)
    drop_flag: str | None = None  # drop rows where this boolean column is true

    @property
    def cfg(self) -> DomainCfg:
        return DOMAINS[self.domain]

    @property
    def metrics_dir(self) -> Path:
        return RESULTS_DIR / self.name


DATASETS: dict[str, Dataset] = {d.name: d for d in [
    Dataset("grade_screening", "GRADE", DATASET_DIR / "grade_screening.csv", "qa",
            "17 expert screening questions (levels A/B/C) - all generator models"),
    Dataset("rob2_expert", "RoB2", DATASET_DIR / "rob2_expert.csv", "qa",
            "65 RoB 2 expert questions - all generator models"),
    Dataset("grade_testset_sample", "GRADE", DATASET_DIR / "grade_testset_sample.csv", "qa",
            "curated 117-question sample of '02. Test questions' (minus the 17 screening questions)",
            drop_flag="in_screening"),
    Dataset("grade_testset_full", "GRADE", DATASET_DIR / "grade_testset_full.csv", "qa",
            "all 979 questions of '02. Test questions' (minus the 17 screening questions)",
            drop_flag="in_screening"),
    Dataset("grade_feedback", "GRADE", DATASET_DIR / "grade_feedback_turns.csv", "conversation",
            "142 user turns of the GRADE-meeting chats (history replayed, no reference answers)"),
    # earlier, LLM-generated datasets (kept so that old results stay reproducible)
    Dataset("grade_generated", "GRADE", ROOT / "evaluation/datasets/questions_grade_extended.csv", "qa",
            "legacy generated GRADE questions", sep=";", legacy=True),
    Dataset("rob2_generated", "RoB2", ROOT / "evaluation/datasets/questions_rob2_extended.csv", "qa",
            "legacy generated RoB2 questions", sep=";", legacy=True),
]}

# Stage 1 = breadth (many models) on the expert questions; stage 2 / feedback are selected explicitly.
DEFAULT_DATASETS = ["grade_screening", "rob2_expert"]

_GROUP_ORDER = ["A", "B", "C", "easy", "medium", "hard", "Basic", "Intermediate", "Advanced",
                "ExpertStyled", "Unclassified", "opening question", "follow-up"]


def group_order(groups) -> list[str]:
    """Known difficulty groups in their natural order, other groups in order of appearance."""
    seen = list(dict.fromkeys(groups))
    known = [g for g in _GROUP_ORDER if g in seen]
    return known + [g for g in seen if g not in known]


def select_datasets(env_var: str = "EVAL_DATASETS") -> list[Dataset]:
    raw = os.getenv(env_var, "").strip()
    names = [t.strip() for t in raw.split(",") if t.strip()] or DEFAULT_DATASETS
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        raise KeyError(f"unknown dataset(s) {unknown}; available: {list(DATASETS)}")
    return [DATASETS[n] for n in names]


def load_dataset(ds: Dataset, n_per_group: int | None = None) -> pd.DataFrame:
    """Questions of a dataset in the common schema.

    qa:            id, question, expected_response, group, topic
    conversation:  id, conversation_id, turn_no, question, history_json, original_answer,
                   original_feedback, group
    `n_per_group` keeps only the first N rows of every group (quick test runs).
    """
    df = pd.read_csv(ds.path, sep=ds.sep)
    if ds.legacy:
        df = df[df["reviewed"].astype(str).str.lower() == "yes"].reset_index(drop=True)
        df = pd.DataFrame({
            "id": [f"{ds.name}_{i:03d}" for i in range(len(df))],
            "question": df["question"], "expected_response": df["expected_response"],
            "group": df["difficulty"], "topic": df["source_doc"],
        })
    if ds.drop_flag:
        df = df[~df[ds.drop_flag].astype(bool)].drop(columns=ds.drop_flag)
    if ds.kind == "conversation":
        df = df[df["question"].notna()].copy()
        df["original_feedback"] = df["original_feedback"].fillna("")
    if n_per_group:
        df = df.groupby("group", sort=False).head(n_per_group)
    return df.reset_index(drop=True)


def build_chat_llm(model_id: str, temperature: float = 0.0, **kwargs):
    """ChatOpenAI pointed at OpenRouter. Temperature is omitted for reasoning models."""
    from langchain_openai import ChatOpenAI

    params = dict(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        model=model_id,
        max_retries=3,
        timeout=180,
    )
    if uses_temperature(model_id):
        params["temperature"] = temperature
    params.update(kwargs)
    return ChatOpenAI(**params)


def answers_path(ds: Dataset, model_slug: str) -> Path:
    return ANSWERS_DIR / ds.name / f"{model_slug}.csv"


def load_answers(ds: Dataset, model_slug: str) -> pd.DataFrame | None:
    """Cached answers of one generator model (written by generate_answers.py), or None.

    `retrieved_contexts` is parsed back into a list[str].
    """
    path = answers_path(ds, model_slug)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["retrieved_contexts"] = df["retrieved_contexts"].apply(json.loads)
    return df
