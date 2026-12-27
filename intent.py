"""
intent.py — detect requests to PERFORM an assessment and redirect them to the dedicated tool.

The chatbots explain the GRADE and RoB 2 methodology; they do not rate a user's studies. When a
user wants the assessment done, the answer is a link to the tool built for it. Questions about
the methodology ("how is certainty of evidence rated?") are answered as usual.
"""

import os

ROB_TOOL_URL = "https://robster.app/"
CERTAINTY_TOOL_URL = "https://gradeai.med.up.pt/about/"

# Small, cheap model: it only has to pick one of three labels.
CLASSIFIER_MODEL = os.getenv("CLASSIFIER_MODEL", "mistralai/mistral-small-3.2-24b-instruct")

REDIRECTS = {
    "do_rob": (
        "This assistant explains the methodology but does not assess the risk of bias of your "
        f"studies. To carry out a risk of bias assessment, use **Robster**: {ROB_TOOL_URL}"
    ),
    "do_certainty": (
        "This assistant explains the methodology but does not rate the certainty of your "
        "evidence. To carry out a certainty of evidence assessment, use **GRADEai**: "
        f"{CERTAINTY_TOOL_URL}"
    ),
}

PROMPT = """\
Classify the LAST user message sent to a chatbot about evidence assessment methodology.

do_rob       - the user wants the chatbot to carry out, or wants a tool to carry out, a risk of bias
               assessment of a specific study or set of studies of theirs
               ("assess the risk of bias of this trial", "I want to do RoB for my review",
               "zrób ocenę ryzyka błędu dla tego badania").
do_certainty - the same, but for rating the certainty (quality) of a body of evidence
               ("rate the certainty of evidence for my meta-analysis", "I need to GRADE my results",
               "chcę ocenić pewność dowodów").
question     - everything else. This includes every question ABOUT the methodology, even "how do I
               assess ...?", "when should I rate down?", hypothetical examples used to understand a
               rule, and off-topic messages.

When in doubt, answer question.

Previous user messages:
{previous}

LAST user message: {question}

Reply with exactly one word: do_rob, do_certainty or question."""


def classify(question: str, previous: list[str], llm) -> str:
    """Return "do_rob", "do_certainty" or "question". Never raises: on error, "question"."""
    prompt = PROMPT.format(previous="\n".join(previous[-2:]) or "(none)", question=question)
    try:
        reply = str(llm.invoke(prompt).content).strip().lower()
    except Exception as exc:  # noqa: BLE001 - a failed check must not block the answer
        print(f"WARNING: intent check failed: {exc}")
        return "question"
    return next((label for label in REDIRECTS if reply.startswith(label)), "question")
