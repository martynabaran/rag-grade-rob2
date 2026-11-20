"""Shared helpers for generating difficulty-labelled evaluation questions."""

import csv
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

from rag_core import build_llm, load_parsed_pdf_documents  # noqa: E402

LEVELS = ["easy", "medium", "hard"]
FIELDS = ["difficulty", "source_doc", "question", "expected_response", "reviewed"]
MAX_CONTEXT_CHARS = 14000

LEVEL_DEFINITIONS = {
    "easy": "single-concept recall answered by one passage of the document",
    "medium": "applying a rule or definition to a short scenario, or comparing two concepts",
    "hard": "an edge case, multi-step reasoning, or combining several passages of the document",
}

PROMPT = """You write evaluation questions for a RAG chatbot about {domain}.
Using ONLY the document text below, write {n} {level} question(s) with reference answers.

Difficulty "{level}": {definition}.

Rules:
- Each question must be answerable from the document alone and understandable without it
  (do not write "according to the text/document/paper").
- The reference answer must be complete, factual and 1-4 sentences long.
- Return ONLY a JSON list: [{{"question": "...", "expected_response": "..."}}]

Document ({doc}):
{text}
"""


def load_document_text(parsed_json: Path) -> str:
    docs = load_parsed_pdf_documents(parsed_json)
    text = "\n\n".join(d.page_content for d in docs)
    return text[:MAX_CONTEXT_CHARS]


def load_existing(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter=";"))


def save_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def _parse_json_list(raw: str) -> list[dict]:
    match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if not match:
        raise ValueError(f"no JSON list in reply: {raw[:200]!r}")
    return json.loads(match.group(0))


def generate(domain: str, doc: str, text: str, level: str, n: int, llm) -> list[dict]:
    prompt = PROMPT.format(
        domain=domain, n=n, level=level, definition=LEVEL_DEFINITIONS[level],
        doc=doc, text=text,
    )
    reply = llm.invoke(prompt)
    items = _parse_json_list(getattr(reply, "content", str(reply)))
    return [
        {
            "difficulty": level,
            "source_doc": doc,
            "question": str(it["question"]).strip(),
            "expected_response": str(it["expected_response"]).strip(),
            "reviewed": "no",
        }
        for it in items[:n]
        if it.get("question") and it.get("expected_response")
    ]


def get_llm():
    return build_llm(model_name=os.getenv("EVAL_MODEL_NAME", "google/gemini-2.5-flash"))


def run(domain: str, parsed_dir: Path, out_path: Path, per_doc: int,
        only: list[str] | None = None) -> None:
    llm = get_llm()
    rows = load_existing(out_path)
    done = {(r["source_doc"], r["difficulty"]) for r in rows}

    files = sorted(parsed_dir.glob("*.json"), key=lambda p: (len(p.stem), p.stem))
    if only:
        files = [f for f in files if f.stem in only]

    for f in files:
        doc = f"{f.stem}.pdf"
        text = load_document_text(f)
        for level in LEVELS:
            if (doc, level) in done:
                continue
            try:
                new = generate(domain, doc, text, level, per_doc, llm)
            except Exception as exc:
                print(f"  FAILED {doc} {level}: {exc}")
                continue
            rows.extend(new)
            save_rows(out_path, rows)
            print(f"  {doc} {level}: +{len(new)}")

    print(f"Wrote {len(rows)} rows to {out_path}")
