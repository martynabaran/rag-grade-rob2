"""
frontend/grade_ui.py — Gradio frontend for the GRADE chatbot.

All RAG and LLM work is delegated to the backend over HTTP.
Set BACKEND_URL in your environment (or .env):
  BACKEND_URL=http://localhost:8000

Run alone:  BACKEND_URL=http://localhost:8000 python frontend/grade_ui.py
Or together with the other UI: python frontend/app.py
"""

import os
import time
import uuid

import gradio as gr

import requests
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
DOMAIN = "GRADE"
# Browser-facing URL for source PDFs; override if the backend is reached via a private address.
FILES_URL = os.getenv("FILES_BASE_URL", f"{BACKEND_URL}/files").rstrip("/")
STATUS_PARTIAL = "partially_up_to_date"

# ---------------------------------------------------------------------------
# Fetch model list from backend at startup
# ---------------------------------------------------------------------------

try:
    _resp = requests.get(f"{BACKEND_URL}/models", timeout=5)
    _resp.raise_for_status()
    _meta = _resp.json()
    MODEL_LABELS = list(_meta["models"].keys())
    MODEL_DEFAULT = _meta["default"]
except Exception as exc:
    print(f"WARNING: could not reach backend at {BACKEND_URL}: {exc}")
    MODEL_LABELS = ["🦙 Llama 3.1 8B", "🌬️ Mistral Nemo", "🔷 Qwen3 235B", "🧠 GPT-OSS 120B"]
    MODEL_DEFAULT = "🧠 GPT-OSS 120B"

AUDIENCE_LABELS = [
    "🩺 Expert (clinician / researcher)",
    "📋 Interest holder (policy / guideline)",
    "👤 Layperson",
]
AUDIENCE_DEFAULT = "🩺 Expert (clinician / researcher)"

EXAMPLES = [
    "What are the four levels of certainty of evidence in GRADE?",
    "What are the five domains for rating down certainty of evidence?",
    "When can certainty of evidence be rated up?",
    "What is the difference between imprecision and inconsistency in GRADE?",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _format_sources(
    sources: list[str],
    source_statuses: dict[str, str],
    source_links: list[dict] | None = None,
) -> str:
    """Sources list shown under an answer.

    Each entry links to the ORIGINAL publication (title + DOI / publisher page) returned by the
    backend in `source_links`. Sources without a known original link fall back to the PDF
    served by the backend; the same fallback applies when talking to an older backend that
    does not return `source_links`.
    """
    if not sources:
        return ""
    info = {link["id"]: link for link in (source_links or [])}
    lines = ["\n\n---\n📚 **Sources:**"]
    for src in sources:
        link = info.get(src, {})
        title = link.get("title") or src
        url = link.get("url")
        if url:
            line = f"- 📄 [{title}]({url})"
        elif src.startswith("http"):
            line = f"- [{src}]({src})"
        elif src.endswith(".pdf"):
            line = f"- 📄 [{title}]({FILES_URL}/{DOMAIN}/{src})"
        else:
            line = f"- `{src}`"
        if source_statuses.get(src) == STATUS_PARTIAL:
            line += " ⚠️ *partially up-to-date (GRADE Living Map)*"
        lines.append(line)
    return "\n".join(lines)


def _ensure_backend_awake(max_wait: int = 180) -> bool:
    """Free Spaces sleep when idle; poll /health until the backend answers (wakes it)."""
    deadline = time.time() + max_wait
    while True:
        try:
            r = requests.get(f"{BACKEND_URL}/health", timeout=10)
            if r.ok and r.json().get("status") == "ok":
                return True
        except Exception:
            pass
        if time.time() >= deadline:
            return False
        time.sleep(5)


def _call_chat(
    question: str,
    audience: str,
    model: str,
    history: list[dict],
) -> tuple[str, list[str], dict[str, str], list[dict]]:
    payload = {
        "domain": DOMAIN,
        "question": question,
        "audience": audience,
        "model": model,
        "history": history,
    }
    if not _ensure_backend_awake():
        raise RuntimeError("the backend is still waking up, please try again in a minute")
    resp = requests.post(f"{BACKEND_URL}/chat", json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    return (
        data["answer"],
        data["sources"],
        data.get("source_statuses", {}),
        data.get("source_links", []),
    )


def _call_feedback(
    session_id: str,
    audience: str,
    model: str,
    question: str,
    answer: str,
    sources: list[str],
    rating: str,
    comment: str,
) -> None:
    try:
        requests.post(
            f"{BACKEND_URL}/feedback",
            json={
                "session_id": session_id,
                "domain": DOMAIN,
                "audience": audience,
                "model": model,
                "question": question,
                "answer": answer,
                "sources": sources,
                "rating": rating,
                "comment": comment,
            },
            timeout=10,
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

with gr.Blocks(title="GRADE Methodology Assistant", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 📗 GRADE Methodology Assistant\n"
        "Ask questions about the **GRADE** methodology — certainty of evidence, "
        "rating domains, evidence profiles, and more. "
        "Answers are grounded strictly in official GRADE Book documentation.\n\n"
        "**Hover over any assistant reply** to rate it 👍 / 👎."
    )

    session_id = gr.State(lambda: str(uuid.uuid4()))
    last_qa = gr.State(
        {
            "question": "",
            "answer": "",
            "sources": [],
            "source_statuses": {},
            "audience": AUDIENCE_DEFAULT,
            "model": MODEL_DEFAULT,
        }
    )

    with gr.Row():
        with gr.Column(scale=1):
            audience_radio = gr.Radio(
                choices=AUDIENCE_LABELS,
                value=AUDIENCE_DEFAULT,
                label="👥 Who are you?",
                info="Adapts language and level of detail.",
            )
        with gr.Column(scale=1):
            model_radio = gr.Radio(
                choices=MODEL_LABELS,
                value=MODEL_DEFAULT,
                label="🤖 Model",
                info="Changes apply from the next message.",
            )

    chatbot = gr.Chatbot(height=440, label="GRADE Assistant")

    with gr.Row():
        msg_box = gr.Textbox(
            placeholder="Type your question and press Enter…",
            show_label=False,
            scale=9,
            autofocus=True,
        )
        send_btn = gr.Button("Send ➤", variant="primary", scale=1, min_width=80)

    gr.Markdown("**Example questions** — click to fill the input box:")
    for _example in EXAMPLES:
        _btn = gr.Button(_example, size="sm", variant="secondary")
        _btn.click(fn=lambda e=_example: e, inputs=[], outputs=msg_box)

    comment_box = gr.Textbox(
        label="💬 Optional comment on the last reply",
        placeholder="Add a comment before clicking 👍 or 👎 on the message above…",
        lines=2,
    )
    feedback_status = gr.Markdown("")

    def respond(message, history, audience, model_label, sid, qa):
        if not message.strip():
            return history, "", qa
        try:
            answer, sources, source_statuses, source_links = _call_chat(
                message, audience, model_label, history
            )
        except Exception as exc:
            answer = f"⚠️ Backend error: {exc}"
            sources, source_statuses, source_links = [], {}, []

        full_answer = answer + _format_sources(sources, source_statuses, source_links)
        new_history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": full_answer},
        ]
        new_qa = {
            "question": message,
            "answer": answer,
            "sources": sources,
            "source_statuses": source_statuses,
            "audience": audience,
            "model": model_label,
        }
        return new_history, "", new_qa

    # Wake a sleeping backend as soon as the page opens.
    demo.load(lambda: _ensure_backend_awake(), None, None)

    for _trigger in (send_btn.click, msg_box.submit):
        _trigger(
            respond,
            inputs=[msg_box, chatbot, audience_radio, model_radio, session_id, last_qa],
            outputs=[chatbot, msg_box, last_qa],
        )

    def on_like(event: gr.LikeData, comment, sid, qa):
        rating = "up" if event.liked else "down"
        icon = "👍" if event.liked else "👎"
        if qa.get("question"):
            _call_feedback(
                session_id=sid,
                audience=qa.get("audience", ""),
                model=qa.get("model", ""),
                question=qa["question"],
                answer=qa["answer"],
                sources=qa.get("sources", []),
                rating=rating,
                comment=comment.strip(),
            )
            return gr.update(value=f"✅ {icon} saved — thank you!")
        return gr.update(value="")

    chatbot.like(
        on_like,
        inputs=[comment_box, session_id, last_qa],
        outputs=[feedback_status],
    )

if __name__ == "__main__":
    demo.launch()
