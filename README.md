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

The "Sources" list under each answer links to the **original publications** (article title + DOI link, or the riskofbias.info page for the RoB 2 documents; GRADE Book pages link to their own URL). The mapping from the indexed PDF file name (e.g. `9.pdf`) to title and DOI lives in `sources.py` (`GRADE_ARTICLES`, `ROB2_DOCUMENTS`, `resolve_source()`); add a row there when you add a PDF. The backend returns it as `source_links` in the `/chat` response.

Only sources without an entry in that mapping fall back to the PDF served by the backend at `/files/<domain>/<name>.pdf` (built from `BACKEND_URL`; override with `FILES_BASE_URL` if the browser must use a different address).

### How an answer is built

1. **Redirect.** A request to *perform* an assessment is answered with a link and no sources:
   risk of bias to [Robster](https://robster.app/), certainty of evidence to
   [GRADEai](https://gradeai.med.up.pt/about/) (`intent.py`). Questions about the methodology are
   answered as usual.
2. **Primary sources first.** The GRADE Book and current documents are searched, with a small
   ranking bonus for the GRADE Book (`sources.CLASS_BONUS`).
3. **Fallback.** Partially up-to-date articles are used only if the primary sources do not answer;
   the answer then starts with a notice saying so.
4. **Contradictions.** A second model compares the passages of both tiers; a disagreement is shown
   under the answer with both quotes (`conflicts.py`).

The redirect and contradiction checks use their own models (`CLASSIFIER_MODEL`, `CONFLICT_MODEL`
environment variables), so each question costs up to two extra LLM calls.

### Hugging Face Spaces

Two Spaces (the free tier allows two):

| Space | Contents | Settings |
|-------|----------|----------|
| `zuzaj/grade-rob2-backend` | `backend/app.py`, `backend/requirements.txt`, `rag_core.py`, `sources.py`, `conflicts.py`, `intent.py`, `.faiss_cache/`, `data/grade_pdfs/`, `data/rob2_pdfs/` (all in the Space root) | secret `OPENROUTER_API_KEY` |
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
4. `python evaluation/datasets/build_eval_datasets.py ...` — (once) builds the evaluation datasets below from the experts' files (see its docstring for the arguments)
5. `python evaluation/generate_answers.py` — answers every question with **many generator models** (full registry of 23 models, 9 families, open + proprietary, small/medium/large, in `evaluation/models.py`; the default budget run uses the 6 models of `DEFAULT_GENERATOR_IDS`, any other model is picked by its OpenRouter id in `EVAL_GEN_MODELS`) and caches answers + retrieved contexts in `evaluation/results/answers/<dataset>/`. Resumable; `--datasets`, `--models <ids>` (or a tier / family / `open` / `proprietary`), `--n-per-group` for a smoke test.
6. `automated_evaluation_extended.ipynb` — RAGAS, ROUGE, BLEU, semantic similarity, G-Eval for every model and dataset with reference answers, plus a cross-model comparison (`evaluation/results/model_comparison.csv`)
7. `llm_judge.ipynb` — LLM-as-a-judge with **two large judges** (Claude Sonnet 4.5 and GPT-4.1 by default, both larger than DeepSeek-V3; `EVAL_JUDGE_MODELS` to change): pairwise Cohen's kappa + Fleiss' kappa, consensus ranking that excludes same-family judges, self-preference check; reference-free rubric for the feedback conversations
8. `prepare_human_eval.ipynb` — pre-filled CSVs for human annotation

**Evaluation datasets** (`evaluation/datasets/`, registry in `evaluation/common.py`, select with `EVAL_DATASETS`):

| Dataset | Content | Used for |
|---|---|---|
| `grade_screening` | 17 expert screening questions, levels A (conceptual) / B (applied, rule in the book) / C (applied, no rule) | stage 1: GRADE Book, all models |
| `rob2_expert` | all 65 RoB 2 expert questions, grouped by RoB 2 domain (guidance sections 4-8) + general | stage 1: RoB2, all models |
| `grade_testset_sample` / `grade_testset_full` | "02. Test questions": 117 curated / 979 questions (expert, user, AI-derived), minus the 17 screening questions | stage 2: GRADE |
| `grade_feedback` | 142 user turns of 50 GRADE-meeting chats; answered with the conversation history; no reference answers (thumbs only) | reference-free judging |
| `grade_generated`, `rob2_generated` | earlier LLM-generated questions (legacy) | reproducing old results |

The feedback chats are consolidated in `evaluation/datasets/grade_feedback_conversations.xlsx` (sheets: README, conversations, turns, messages, feedback_events).

Model ids are OpenRouter ids; check them against https://openrouter.ai/models before a long run (a model that errors is skipped). Smoke test first: `python evaluation/check_models.py`, then `python evaluation/generate_answers.py --datasets grade_screening --n-per-group 2 --models google/gemini-3.1-flash-lite`.

`python evaluation/benchmark_price_accuracy.py` compares models on accuracy, cost and latency
through the production pipeline (results in `evaluation/results/benchmark/`).
`python -m pytest tests` checks source priority, fallback, conflict validation and redirects
without network access.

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
conflicts.py                   Contradiction check between sources
intent.py                      Redirect of assessment requests to the dedicated tools
tests/                         Offline tests of the answer pipeline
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
  models.py                    Registry of generator and judge models (vendor family, size tier)
  common.py                    Shared helpers (domains, datasets, answer cache)
  generate_answers.py          Multi-model answer generation (cached, resumable)
  judge.py                     Multi-judge LLM-as-a-judge logic (agreement, consensus, self-preference)
  datasets/                    Evaluation questions and reference answers
  results/                     Metric CSVs (answers, grade_extended, rob2_extended, model_comparison, llm_judge, ...)
  human_eval/                  Annotation guide and annotation CSVs
docs/                          Requirements, plan, findings, technical report
legacy/                        Earlier agentic pipeline evaluated on ML papers (not maintained)
feedback.jsonl                 User feedback collected by the app
```
