# GRADE & RoB2 RAG Chatbots

Retrieval-Augmented Generation chatbots for two medical methodology domains:

- **GRADE** — methodology for rating certainty of evidence and developing healthcare guidelines
  (GRADE Book pages + GRADE guideline articles).
- **RoB2** — Cochrane Risk of Bias 2.0 tool for randomised trials.

Each chatbot answers strictly from a local FAISS index built from its sources. The project
includes a Gradio web app and an automated + human evaluation pipeline.

Project requirements, the work plan and audit findings are in [`docs/`](docs/README.md).

## Setup

Requirements: Python 3.10+, Gradio 6, Google Chrome (Selenium scraping of JS-rendered pages).

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # needed by automated_evaluation_extended.ipynb
cp .env.example .env   # set OPENROUTER_API_KEY
```

All LLM calls go through [OpenRouter](https://openrouter.ai); model names use the
`provider/model-name` format.

## Running the app

The app is split into a FastAPI **backend** (retrieval, LLM calls, feedback, source PDFs) and
a **frontend** with one independent Gradio UI per domain (`frontend/grade_ui.py` for GRADE,
`frontend/rob2_ui.py` for RoB2). The UIs only talk to the backend over HTTP (`BACKEND_URL`).

```bash
# Terminal 1 - backend (loads both FAISS indices from .faiss_cache/)
uvicorn backend.app:app --port 8010

# Terminal 2 - both UIs in one process: / (links), /grade, /rob2 on http://127.0.0.1:7860
BACKEND_URL=http://localhost:8010 python frontend/app.py

# ...or run a single UI on its own
BACKEND_URL=http://localhost:8010 python frontend/grade_ui.py
BACKEND_URL=http://localhost:8010 GRADIO_SERVER_PORT=7861 python frontend/rob2_ui.py
```

Install per service: `pip install -r backend/requirements.txt` (backend) or
`pip install -r frontend/requirements.txt` (frontend).

The backend serves the source PDFs at `/files/<domain>/<name>.pdf`, so the "Sources" list in
the UI links to a preview of each PDF. The links are built from `BACKEND_URL` (override with
`FILES_BASE_URL` if the browser must use a different address).

### Hugging Face Spaces

Two Spaces (the free tier allows two):

| Space | Contents | Settings |
|-------|----------|----------|
| `zuzaj/grade-rob2-backend` | `backend/app.py`, `backend/requirements.txt`, `rag_core.py`, `sources.py`, `.faiss_cache/`, `data/grade_pdfs/`, `data/rob2_pdfs/` (all in the Space root) | secret `OPENROUTER_API_KEY` |
| `zuzaj/GRADE` | `frontend/app.py`, `frontend/grade_ui.py`, `frontend/rob2_ui.py`, `frontend/requirements.txt` | variable `BACKEND_URL=https://zuzaj-grade-rob2-backend.hf.space` |

Deploy with `hf upload <space> <folder> . --repo-type space` (handles the larger files).
Notes:

- Free accounts can only run these Spaces on ZeroGPU hardware, which refuses to start an app
  without a `@spaces.GPU` function. `backend/app.py` and `frontend/app.py` therefore register
  an unused placeholder (skipped when the `spaces` package is not installed). The apps run on
  CPU. Importing `spaces` turns on ZeroGPU's CUDA emulation, which left the embedding model's
  weights all zero (every similarity score 1.0, random retrieval); `rag_core.get_embeddings()`
  therefore loads the model with `device="cpu"` explicitly.
- Both entry files start `uvicorn` themselves, and mount their Gradio pages with
  `ssr_mode=False` (SSR breaks mounted apps on Spaces).
- The backend starts without `OPENROUTER_API_KEY`; `/chat` returns 503 until it is set.
- Free Spaces have a temporary disk: `feedback.jsonl` is lost when the backend restarts.

`app.py` in the repo root is the previous single-process version, kept until the split is
verified.

## Running the notebooks

Run from the repository root, in this order:

1. `grade_rag.ipynb` — builds/loads the GRADE index, defines `ask_grade()` / `get_grade_contexts()`
2. `rob2_rag.ipynb` — builds/loads the RoB2 index, defines `ask_rob2()` / `get_rob2_contexts()`
3. `generate_rob2_dataset.ipynb` — generates RoB2 Q&A pairs (run once)
4. `automated_evaluation_extended.ipynb` — RAGAS, ROUGE, BLEU, semantic similarity, G-Eval
5. `llm_judge.ipynb` — two-judge LLM evaluation with Cohen's Kappa
6. `prepare_human_eval.ipynb` — pre-filled CSVs for human annotation

`run_screening_eval.py` runs the GRADE chatbot on the screening questions.
`tune_relevance_threshold.py` checks the out-of-scope relevance threshold (no LLM calls).

To change the knowledge base, edit `sources.py`; the index is rebuilt automatically on the
next run of `grade_rag.ipynb` / `rob2_rag.ipynb`.

## Repository structure

```
app.py                         Legacy single-process Gradio app
backend/                       FastAPI backend (chat, feedback, models, health)
frontend/                      Gradio UIs per domain (grade_ui.py, rob2_ui.py) + combined host app.py
rag_core.py                    Shared RAG pipeline (scrape/parse, chunk, index, answer)
sources.py                     Source URLs/PDF folders and GRADE source status
grade_rag.ipynb / grade_rag.py GRADE chatbot (notebook + importable script)
rob2_rag.ipynb / rob2_rag.py   RoB2 chatbot (notebook + importable script)
generate_rob2_dataset.ipynb    RoB2 Q&A generation
automated_evaluation_extended.ipynb
llm_judge.ipynb
prepare_human_eval.ipynb
run_screening_eval.py
tune_relevance_threshold.py    Out-of-scope relevance threshold tuning
data/
  grade_pdfs/, rob2_pdfs/      Source PDFs
  parsed_grade/, parsed_rob2/  Per-PDF parse cache (JSON)
.faiss_cache/grade, rob2/      FAISS indices
evaluation/
  datasets/                    Evaluation questions and reference answers
  results/                     Metric CSVs (grade, rob2, grade_initial, screening, llm_judge)
  human_eval/                  Annotation guide and annotation CSVs
docs/                          Requirements, plan, findings, technical report
legacy/                        Earlier agentic pipeline evaluated on ML papers (not maintained)
feedback.jsonl                 User feedback collected by the app
```
