"""Source priority, fallback, conflict validation and redirects. No network or API key needed.

Run from the repository root: python -m pytest tests
"""

from types import SimpleNamespace

from langchain_core.documents import Document

import rag_core
from conflicts import parse_conflicts
from intent import classify
from sources import GRADE_BOOK_URL


class FakeLLM:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(content=self.replies.pop(0))


class FakeIndex:
    """Stands in for FAISS: fixed (source, status, distance) results."""

    def __init__(self, *rows):
        self.rows = [
            (Document(page_content=f"text of {src}", metadata={"source": src, "status": status}), dist)
            for src, status, dist in rows
        ]
        self.index = SimpleNamespace(ntotal=len(self.rows))

    def similarity_search_with_score(self, query, k):
        return list(self.rows[:k])


BOOK = (GRADE_BOOK_URL + "imprecision", "current", 0.80)
ARTICLE = ("34.pdf", "current", 0.78)
OLD = ("9.pdf", "partially_up_to_date", 0.50)


def ask(index, llm):
    return rag_core.rag_answer_with_sources("q", index, llm)


def test_primary_sources_answer_without_partial_ones():
    llm = FakeLLM("fine")
    answer, _, sources = ask(FakeIndex(OLD, ARTICLE, BOOK), llm)
    assert answer == "fine"
    assert "9.pdf" not in sources and len(llm.prompts) == 1


def test_book_outranks_a_slightly_closer_article():
    _, _, sources = ask(FakeIndex(ARTICLE, BOOK), FakeLLM("fine"))
    assert sources[0] == BOOK[0]


def test_fallback_to_partial_when_primary_has_no_answer():
    answer, _, sources = ask(FakeIndex(OLD, BOOK), FakeLLM("[NO_ANSWER] nothing", "found"))
    assert answer.startswith(rag_core.FALLBACK_NOTICE) and sources == ["9.pdf"]


def test_no_sources_when_neither_tier_answers():
    answer, _, sources = ask(FakeIndex(OLD, BOOK), FakeLLM("[NO_ANSWER] a", "[NO_ANSWER] b"))
    assert sources == [] and "[NO_ANSWER]" not in answer


def test_far_questions_do_not_reach_the_llm():
    llm = FakeLLM()
    assert ask(FakeIndex(("34.pdf", "current", 2.0)), llm)[2] == [] and not llm.prompts


PASSAGES = [
    {"source": "a", "title": "A", "text": "Always rate down two levels here."},
    {"source": "b", "title": "B", "text": "Never rate down two levels here."},
]


def reply(quote_a, quote_b, a="S1", b="S2"):
    return (f'{{"conflicts": [{{"a": "{a}", "quote_a": "{quote_a}", "b": "{b}", '
            f'"quote_b": "{quote_b}", "explanation": "differ"}}]}}')


def test_conflict_needs_real_quotes_from_two_sources():
    good = reply("Always rate down two levels", "Never rate down two levels")
    assert len(parse_conflicts(good, PASSAGES)) == 1
    assert parse_conflicts(reply("Always rate down three levels", "Never rate down two levels"), PASSAGES) == []
    assert parse_conflicts(reply("Always rate down two levels", "Always rate down two levels", b="S1"), PASSAGES) == []
    assert parse_conflicts("not json", PASSAGES) == []


def test_classifier_defaults_to_question():
    assert classify("q", [], FakeLLM("do_rob")) == "do_rob"
    assert classify("q", [], FakeLLM("no idea")) == "question"
    assert classify("q", [], FakeLLM()) == "question"  # the LLM call raises


def test_rob_abbreviation_is_spelled_out_for_search():
    for name in ("RoB 2", "RoB2", "rob-2", "RoB 2.0", "RoB"):
        assert rag_core.expand_abbreviations(f"domains of {name}?") == "domains of risk of bias?"
    assert rag_core.expand_abbreviations("how robust is it?") == "how robust is it?"
