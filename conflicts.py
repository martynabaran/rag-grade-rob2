"""
conflicts.py — find contradictions between retrieved passages of different sources.

A second LLM call compares the passages. A finding is kept only if both quoted statements appear
literally in the passages they are attributed to and the two passages come from different sources,
so the checker cannot invent a disagreement out of nothing.
"""

import json
import os
import re

CONFLICT_MODEL = os.getenv("CONFLICT_MODEL", "qwen/qwen3-235b-a22b-2507")
CONFLICT_MARKER = "\n\n---\n⚠️ **Sources disagree**"
MAX_CONFLICTS = 3

PROMPT = """\
You check methodology guidance for contradictions. Below are passages from different sources.

{passages}

Question being answered: {question}

Find pairs of statements, from DIFFERENT sources, that are relevant to the question and cannot
both be followed: one says to do something the other says not to do, or they give different
rules, thresholds, numbers of levels or definitions for the same thing.

These are NOT contradictions: one passage being more detailed, covering a different situation
(another study design, another kind of outcome), using different wording for the same rule, or
saying nothing about a point.

Reply ONLY with JSON:
{{"conflicts": [{{"a": "S1", "quote_a": "<exact words from S1>", "b": "S2",
"quote_b": "<exact words from S2>", "explanation": "<one sentence>"}}]}}
Copy quotes exactly. If there is no contradiction, reply {{"conflicts": []}}."""


def _normalise(text: str) -> str:
    return re.sub(r"\W+", " ", text).strip().lower()


def parse_conflicts(reply: str, passages: list[dict]) -> list[dict]:
    """Validate the checker's reply. `passages` = [{"source", "title", "text"}, ...]."""
    match = re.search(r"\{.*\}", reply or "", re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group(0)).get("conflicts", [])
    except (json.JSONDecodeError, AttributeError):
        return []

    by_label = {f"S{i}": p for i, p in enumerate(passages, 1)}
    found = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        a, b = by_label.get(str(item.get("a"))), by_label.get(str(item.get("b")))
        quote_a, quote_b = str(item.get("quote_a", "")), str(item.get("quote_b", ""))
        if not a or not b or a["source"] == b["source"]:
            continue
        if len(_normalise(quote_a)) < 15 or len(_normalise(quote_b)) < 15:
            continue
        if _normalise(quote_a) not in _normalise(a["text"]):
            continue
        if _normalise(quote_b) not in _normalise(b["text"]):
            continue
        found.append({
            "a": a, "quote_a": " ".join(quote_a.split()),
            "b": b, "quote_b": " ".join(quote_b.split()),
            "explanation": str(item.get("explanation", "")).strip(),
        })
    return found[:MAX_CONFLICTS]


def find_conflicts(question: str, passages: list[dict], llm) -> list[dict]:
    """Contradictions among `passages`. Never raises: on error, no findings."""
    if len({p["source"] for p in passages}) < 2:
        return []
    block = "\n\n".join(f"[S{i}] {p['title']}\n{p['text']}" for i, p in enumerate(passages, 1))
    try:
        reply = str(llm.invoke(PROMPT.format(passages=block, question=question)).content)
    except Exception as exc:  # noqa: BLE001 - a failed check must not block the answer
        print(f"WARNING: conflict check failed: {exc}")
        return []
    return parse_conflicts(reply, passages)


def format_conflicts(conflicts: list[dict]) -> str:
    """Warning block appended to the answer (empty string if there is nothing to flag)."""
    if not conflicts:
        return ""
    lines = [CONFLICT_MARKER]
    for c in conflicts:
        lines.append(
            f"\n- {c['explanation']}\n"
            f"  - *{c['a']['title']}*: “{c['quote_a']}”\n"
            f"  - *{c['b']['title']}*: “{c['quote_b']}”"
        )
    lines.append("\nWhere they differ, the GRADE Book and current articles take precedence.")
    return "\n".join(lines)
