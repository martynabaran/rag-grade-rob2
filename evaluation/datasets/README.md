# Evaluation datasets

## Difficulty levels (approved by the instructor)

| Level  | Definition |
|--------|------------|
| easy   | Single-concept recall answered by one passage (e.g. "What are the five RoB2 domains?"). |
| medium | Applying a rule or definition to a short scenario, or comparing two concepts. |
| hard   | Edge cases, multi-step or multi-domain reasoning, or combining several passages. |

## Files

| File | Rows | Schema |
|------|------|--------|
| `questions_grade_extended.csv` | 1 question per GRADE PDF per level (34 PDFs x 3 = 102) | `difficulty;source_doc;question;expected_response;reviewed` |
| `questions_rob2_extended.csv`  | flexible count per level | `difficulty;source_doc;question;expected_response;reviewed` |

Separator is `;`. `reviewed` is `no` after generation and is set to `yes` once a team
member has checked the question and the reference answer against the source. All current rows
are reviewed. The evaluation notebooks only use rows with `reviewed=yes`, so newly generated
questions are ignored until reviewed.

## Generating

```bash
python evaluation/generate_grade_questions.py            # all 34 PDFs x 3 levels
python evaluation/generate_grade_questions.py --docs 9 10   # only some PDFs
python evaluation/generate_rob2_questions.py --per-level 15
```

Both scripts use `OPENROUTER_API_KEY` and `EVAL_MODEL_NAME` from `.env`, skip rows that
already exist in the output file, and never overwrite manual edits.

Older datasets (`questions_gradebook.csv`, `questions_rob2.csv`, `full_dataset_gradebook.csv`)
have no difficulty column and are kept for reference.
