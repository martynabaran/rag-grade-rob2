"""
backend/app.py — FastAPI backend for GRADE and RoB2 RAG chatbots.

Endpoints:
  GET  /health    → {"status": "ok"}
  GET  /models    → {"models": {label: model_id}, "default": label}
  POST /chat      → {answer, sources, source_statuses, source_links}
  POST /feedback  → {"status": "saved"}

Run (from repo root):
  uvicorn backend.app:app --port 8000

HuggingFace Spaces deployment:
  Copy rag_core.py, sources.py, .faiss_cache/ and data/ alongside this file,
  then set the Space SDK to "gradio" or run with uvicorn in a Docker Space.
  Set OPENROUTER_API_KEY as a Space secret.
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

# Allow importing rag_core and sources from the repo root when running
# as "uvicorn backend.app:app" from the repo root, or from backend/ on HF Spaces.
_root = Path(__file__).parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

load_dotenv()
os.environ.setdefault("MODEL_NAME", "openai/gpt-oss-120b")

import re

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from langchain_community.vectorstores import FAISS

from rag_core import _extract_content_str, get_embeddings, rag_answer_with_sources, build_llm
from intent import CLASSIFIER_MODEL, REDIRECTS, classify
from conflicts import CONFLICT_MODEL
from sources import (
    GRADE_CACHE_DIR, ROB2_CACHE_DIR, GRADE_SOURCE_STATUS, GRADE_PDF_DIR, ROB2_PDF_DIR,
    resolve_source,
)

# ZeroGPU Spaces refuse to start without a @spaces.GPU function; this app is CPU-only.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        return None
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

MODELS: dict[str, str] = {
    "🦙 Llama 3.1 8B": "meta-llama/llama-3.1-8b-instruct",
    "🌬️ Mistral Nemo": "mistralai/mistral-nemo",
    "🔷 Qwen3 235B": "qwen/qwen3-235b-a22b-2507",
    "🧠 GPT-OSS 120B": "openai/gpt-oss-120b",
}
MODEL_DEFAULT = "🧠 GPT-OSS 120B"

_llm_cache: dict[str, object] = {}


def _build_cached(model_id: str):
    if model_id not in _llm_cache:
        _llm_cache[model_id] = build_llm(model_name=model_id)
    return _llm_cache[model_id]


def _get_llm(label: str):
    return _build_cached(MODELS[label])


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

AUDIENCE_SUFFIXES = {
    "🩺 Expert (clinician / researcher)": (
        "\n\nAUDIENCE: You are speaking with a clinician or researcher already familiar "
        "with evidence-based medicine. Use full technical terminology without simplification "
        "(e.g. PICO, heterogeneity, I², relative risk, confidence interval). "
        "Be concise and precise. Skip introductory explanations of basic concepts."
    ),
    "📋 Interest holder (policy / guideline)": (
        "\n\nAUDIENCE: You are speaking with a policy maker, guideline developer, or healthcare "
        "manager. They understand healthcare but may not know detailed methodology. "
        "Explain technical concepts briefly when first introduced, then focus on practical "
        "implications: what this means for decisions, resource allocation, or guideline wording. "
        "Use moderate technical language and avoid deep statistical detail unless asked."
    ),
    "👤 Layperson": (
        "\n\nAUDIENCE: You are speaking with someone who has no medical or research background. "
        "Use plain, everyday language. Avoid jargon — if a technical term is unavoidable, "
        "define it immediately in simple words. Illustrate every key concept with a concrete, "
        "relatable real-life example. Keep sentences short and friendly."
    ),
}

DOMAIN_BASE_PROMPTS = {
    "GRADE": (
        "You are an expert assistant specialising in the GRADE methodology for evidence-based "
        "healthcare guidelines. Answer the user's question based ONLY on the retrieved GRADE Book "
        "content below. Do not fabricate or speculate beyond what is in the context. "
        "If the context does not contain enough information, say so explicitly. "
        "Use precise GRADE terminology (certainty of evidence, rating down/up, domains, etc.)."
    ),
    "RoB2": (
        "You are an expert assistant specialising in the Cochrane Risk of Bias tool 2.0 (RoB2). "
        "RoB2 assesses risk of bias in randomized trials across five domains: "
        "(1) randomization process, (2) deviations from intended interventions, "
        "(3) missing outcome data, (4) outcome measurement, (5) selection of the reported result. "
        "Answer the user's question based ONLY on the retrieved RoB2 content below. "
        "Do not fabricate or speculate beyond what is in the context. "
        "If the context does not contain enough information, say so explicitly. "
        "Use precise RoB2 terminology (signalling questions, bias judgments: Low/Some concerns/High, etc.)."
    ),
}


def _build_system_prompt(domain: str, audience: str) -> str:
    base = DOMAIN_BASE_PROMPTS.get(domain, DOMAIN_BASE_PROMPTS["GRADE"])
    suffix = AUDIENCE_SUFFIXES.get(audience, "")
    return base + suffix


# ---------------------------------------------------------------------------
# Indices (loaded once at startup)
# ---------------------------------------------------------------------------

print("Loading GRADE index...")
_grade_index = FAISS.load_local(
    GRADE_CACHE_DIR, get_embeddings(), allow_dangerous_deserialization=True
)
print("Loading RoB2 index...")
_rob2_index = FAISS.load_local(
    ROB2_CACHE_DIR, get_embeddings(), allow_dangerous_deserialization=True
)
if os.getenv("OPENROUTER_API_KEY"):
    print("Pre-warming default LLM...")
    _get_llm(MODEL_DEFAULT)
else:
    print("WARNING: OPENROUTER_API_KEY is not set; /chat will return 503 until it is.")
print("Backend ready.")

INDICES = {"GRADE": _grade_index, "RoB2": _rob2_index}
STATUS_MAPS: dict[str, dict[str, str]] = {"GRADE": GRADE_SOURCE_STATUS, "RoB2": {}}

# ---------------------------------------------------------------------------
# Feedback persistence
# ---------------------------------------------------------------------------

FEEDBACK_FILE = Path(os.getenv("FEEDBACK_FILE", "feedback.jsonl"))


def _append_feedback(entry: dict) -> None:
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="EBM RAG Backend")


class ChatRequest(BaseModel):
    domain: str
    question: str
    audience: str
    model: str
    history: list[dict] = []


class SourceLink(BaseModel):
    """A retrieved source with a title and a link to the ORIGINAL publication."""
    id: str                  # chunk source as stored in the index (PDF file name or URL)
    title: str
    url: str | None = None   # None -> frontend falls back to /files/<domain>/<id>


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    source_statuses: dict[str, str] = {}
    source_links: list[SourceLink] = []


class FeedbackRequest(BaseModel):
    session_id: str
    domain: str
    audience: str
    model: str
    question: str
    answer: str
    sources: list[str]
    rating: str
    comment: str = ""


@app.get("/health")
def health():
    return {"status": "ok"}


PDF_DIRS = {"GRADE": Path(GRADE_PDF_DIR), "RoB2": Path(ROB2_PDF_DIR)}
_PDF_NAME = re.compile(r"^[\w.-]+\.pdf$")


@app.get("/files/{domain}/{filename}")
def source_file(domain: str, filename: str):
    """Serve a source PDF inline so the browser can preview it.

    Only a fallback: the chat's Sources list links to the original publication
    (see sources.resolve_source) and uses this endpoint only for unmapped sources.
    """
    folder = PDF_DIRS.get(domain)
    if folder is None or not _PDF_NAME.match(filename):
        raise HTTPException(status_code=404, detail="Not found")
    path = (folder / filename).resolve()
    if path.parent != folder.resolve() or not path.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(
        path, media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


@app.get("/models")
def models():
    return {"models": MODELS, "default": MODEL_DEFAULT}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not os.getenv("OPENROUTER_API_KEY"):
        raise HTTPException(status_code=503, detail="OPENROUTER_API_KEY is not set on the backend.")
    if req.domain not in INDICES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown domain '{req.domain}'. Use 'GRADE' or 'RoB2'.",
        )
    if req.model not in MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{req.model}'.",
        )

    # Requests to perform an assessment go to the dedicated tool, without sources.
    previous = [_extract_content_str(m.get("content", "")) for m in req.history if m.get("role") == "user"]
    intent = classify(req.question, previous, _build_cached(CLASSIFIER_MODEL))
    if intent in REDIRECTS:
        return ChatResponse(answer=REDIRECTS[intent], sources=[])

    index = INDICES[req.domain]
    llm = _get_llm(req.model)
    system_prompt = _build_system_prompt(req.domain, req.audience)
    status_map = STATUS_MAPS[req.domain]

    answer, _contexts, sources = rag_answer_with_sources(
        req.question,
        index,
        llm,
        system_prompt=system_prompt,
        history=req.history,
        domain=req.domain,
        conflict_llm=_build_cached(CONFLICT_MODEL),
    )

    source_statuses = {src: status_map[src] for src in sources if src in status_map}
    source_links = [SourceLink(**resolve_source(req.domain, src)) for src in sources]
    return ChatResponse(
        answer=answer,
        sources=sources,
        source_statuses=source_statuses,
        source_links=source_links,
    )


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    _append_feedback(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": req.session_id,
            "domain": req.domain,
            "audience": req.audience,
            "model": req.model,
            "question": req.question,
            "answer": req.answer,
            "sources": req.sources,
            "rating": req.rating,
            "comment": req.comment,
        }
    )
    return {"status": "saved"}


# Hugging Face's Gradio runtime expects a Gradio page at "/"; the API routes above take precedence.
import gradio as gr

with gr.Blocks(title="EBM RAG Backend") as _status_page:
    gr.Markdown(
        "# EBM RAG Backend\nThis Space exposes the API used by the GRADE and RoB2 "
        "assistants. See [/docs](/docs) for the endpoints."
    )
app = gr.mount_gradio_app(app, _status_page, path="/", ssr_mode=False)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
