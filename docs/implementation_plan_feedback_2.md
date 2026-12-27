# Implementation plan: second round of instructor feedback

State on 2026-12-27, after merging `milestone/dataset_evaluation` into `main` (local commit
`6034f52`, not pushed).

## Status (2026-12-27)

| # | Feedback | Status |
|---|---|---|
| F1 | Book and articles first, uncertain articles only as a fallback | Done (`rag_core.py`) |
| F2 | Weight source importance | Done: ranking bonus of 0.05 for the GRADE Book, source class shown to the model |
| F3 | Flag contradictions between sources | Done (`conflicts.py`) |
| F4 | "Interest holder" instead of "stakeholder" | Done |
| F5 | Redirect assessments to Robster / GRADEai | Done (`intent.py`) |
| F6 | Test `openai/gpt-oss-120b` | Done, also selectable in the UI |
| F7 | Price / accuracy benchmark | Done, results below |
| - | Qwen 2.5 7B no longer served by OpenRouter | Replaced with Qwen3 235B |
| - | Chunking | **Postponed to the next meeting** |

Not committed, pushed or deployed. Deploying the backend Space now also needs `conflicts.py` and
`intent.py`; deploy backend and frontend together because the audience label changed.

## Benchmark

82 expert questions (17 GRADE, 65 RoB 2), production pipeline, judges DeepSeek-V3 and
Gemini 3.6 Flash (mean score 1-5). Cost is what OpenRouter billed; the contradiction and intent
checks are not included. Latency was measured with 8 requests in parallel.

| Model | GRADE | RoB2 | All | USD per 1,000 questions | Median s |
|---|---|---|---|---|---|
| qwen3-235b-a22b-2507 | 4.60 | 4.79 | 4.75 | 0.35 | 9.7 |
| gpt-oss-120b | 4.67 | 4.66 | 4.66 | 0.26 | 2.2 |
| mistral-small-3.2-24b | 4.66 | 4.56 | 4.58 | 0.22 | 8.4 |
| gpt-oss-20b (1 failed) | 4.35 | 4.00 | 4.07 | 0.32 | 0.7 |
| llama-3.1-8b-instruct | 3.93 | 4.08 | 4.05 | 0.10 | 0.5 |
| gpt-4.1-nano | 4.02 | 3.68 | 3.75 | 0.24 | 1.1 |
| mistral-nemo | 3.49 | 2.55 | 2.75 | 0.07 | 2.1 |

**`gpt-oss-120b` is now the default.** Its gap to the top model (0.09, 95% bootstrap
interval 0.00 to 0.21) is not clearly different from zero, and it is about four times faster.
Mistral Nemo should probably leave the UI.

Limits: 82 questions, two LLM judges, no human check.

## What was checked

- `python -m pytest tests`: 7 tests pass.
- Redirect classifier: 25 of 25 sample phrasings (English and Polish).
- Contradiction checker: flagged 2 of 2 planted contradictions and 0 of 2 look-alikes; flagged
  nothing on the 17 GRADE expert questions. It has not been tested on a verified real
  contradiction from the sources.
- Backend run locally with a test shim: the installed `fastapi` 0.115 does not work with
  `starlette` 1.3 on the development machine.
- Frontends imported and called the backend; the UI was not clicked through in a browser.

## Open for the next meeting

- Chunking: about half of the article text does not reach the embeddings.

## Questions for the instructor

1. F1: are "uncertain" articles the ones marked *Partially Up-To-Date*? (Assumed: yes.)
2. F4: "Interest holder", or "Researcher / interest holder"? (Used: "Interest holder".)
3. F5: redirect only requests to perform an assessment, not "how do I do it" questions?
   (Assumed: yes.)
4. F3: is flagging enough? (Assumed: yes.)
