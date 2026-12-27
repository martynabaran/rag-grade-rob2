"""
evaluation/datasets/build_eval_datasets.py - build the evaluation datasets from the source files
received from the GRADE / RoB 2 experts.

Writes (UTF-8 CSV, comma separated) into evaluation/datasets/:
  grade_screening.csv          17 expert screening questions (levels A/B/C)      -> GRADE, all models
  grade_testset_sample.csv     117 curated questions of "02. Test questions"      -> GRADE, stage 2
  grade_testset_full.csv       all 979 questions of "02. Test questions"          -> GRADE, optional
  rob2_expert.csv              all 65 RoB 2 expert questions                      -> RoB2, all models
  grade_feedback_turns.csv     one row per user turn of the GRADE-meeting chats   -> GRADE, conversations
  grade_feedback_conversations.xlsx   the same chats as ONE workbook (see its README sheet)

Common QA schema: id, question, expected_response, group, topic, source_type[, in_screening]
Conversation schema: id, conversation_id, turn_no, question, history_json, original_answer,
                     original_feedback, group, ...

Usage:
  python evaluation/datasets/build_eval_datasets.py \
      --screening Screening_questions.xlsx --rob questions_rob.xlsx \
      --testset "02. Test questions/QuestionDatasetRevised.xlsx" \
      --levels "02. Test questions/Expert-derived/Performance of GRADE GPT in assessing the test questions/SummaryEvaluation_GRADE_GPT.xlsx" \
      --feedback-dir "Feedback (GRADE meeting)"
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent

LEVEL_MEANING = {
    "A": "A: conceptual question - answer is a direct transcription from the GRADE book",
    "B": "B: applied question matching a general rule in the GRADE book",
    "C": "C: applied question with no matching rule - answer = main principles to apply",
}

# RoB 2 guidance (22 Aug 2019) chapter -> tool domain
ROB2_GROUPS = {
    "1": "General (sec. 1-3)", "2": "General (sec. 1-3)", "3": "General (sec. 1-3)",
    "4": "D1 Randomization process", "5": "D2 Deviations from intended interventions",
    "6": "D3 Missing outcome data", "7": "D4 Measurement of the outcome",
    "8": "D5 Selection of the reported result",
}


def _clean(s) -> str:
    return " ".join(str(s).split()) if pd.notna(s) else ""


# ---------------------------------------------------------------------------
# QA datasets
# ---------------------------------------------------------------------------

def build_screening(path: str, levels_path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    lv = pd.read_excel(levels_path)
    if len(lv) != len(df) or not all(
        _clean(a).startswith(_clean(b)[:60]) or _clean(b).startswith(_clean(a)[:60])
        for a, b in zip(df["question"], lv["Question"])
    ):
        raise ValueError("Screening questions and the level workbook do not line up")
    out = pd.DataFrame({
        "id": [f"S{i:02d}" for i in range(1, len(df) + 1)],
        "question": df["question"].map(_clean),
        "expected_response": df["expected_response"].map(str.strip),
        "group": lv["Level"].values,
        "topic": lv["Domain"].values,
        "source_type": "expert",
    })
    return out


def _testset(path: str, sheet, screening_questions: set[str]) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet).iloc[:, :6]
    df = df.dropna(subset=["Question", "Answer"])
    out = pd.DataFrame({
        "id": df["Reference"].astype(str),
        "question": df["Question"].map(_clean),
        "expected_response": df["Answer"].map(lambda s: str(s).strip()),
        "group": df["PerceivedExpertise"].fillna("Unclassified"),
        "topic": df["Topic"],
        "source_type": df["Source"].str.lower(),
    })
    out["in_screening"] = out["question"].isin(screening_questions)
    return out.drop_duplicates("id").reset_index(drop=True)


def build_rob2(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, dtype={"Section": str}).dropna(subset=["Question", "Answer"])
    sec = df["Section"].astype(str).str.strip()
    return pd.DataFrame({
        "id": [f"R{i:02d}" for i in range(1, len(df) + 1)],
        "question": df["Question"].map(_clean),
        "expected_response": df["Answer"].map(lambda s: str(s).strip()),
        "group": sec.str.split(".").str[0].map(ROB2_GROUPS).fillna("Other"),
        "topic": "RoB 2 guidance section " + sec,
        "source_type": "expert",
    })


# ---------------------------------------------------------------------------
# Feedback conversations
# ---------------------------------------------------------------------------

def _parse_feedback_content(c: str) -> str:
    """Feedback rows store the rated assistant message as a JSON/py-literal list with one string."""
    for loader in (json.loads, ast.literal_eval):
        try:
            v = loader(c)
            return str(v[0] if isinstance(v, list) else v).strip()
        except Exception:  # noqa: BLE001
            continue
    return str(c).strip()


def build_feedback(folder: str):
    """Merge the per-session CSVs. Returns (conversations, turns, messages, events)."""
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    raw = pd.concat([pd.read_csv(f).assign(file=os.path.basename(f)) for f in files], ignore_index=True)
    n_files = len(files)
    n_empty = n_files - raw["session_id"].nunique()
    raw = raw.sort_values(["session_id", "timestamp"], kind="stable").reset_index(drop=True)

    # conversation ids in chronological order of the first message
    start = raw.groupby("session_id")["timestamp"].min().sort_values()
    cid = {sid: f"C{i:02d}" for i, sid in enumerate(start.index, 1)}

    messages, events = [], []
    for sid, g in raw.groupby("session_id", sort=False):
        chat = g[g["role"].isin(["user", "assistant"])]
        fb = g[g["role"] == "feedback"]
        msgs = []
        for n, r in enumerate(chat.itertuples(), 1):
            msgs.append({"conversation_id": cid[sid], "session_id": sid, "msg_no": n, "role": r.role,
                         "timestamp": r.timestamp, "content": str(r.content).strip(),
                         "message_id": r.message_id})
        # attach every thumbs event to the assistant message it rates (matched by text)
        for r in fb.itertuples():
            rated = _parse_feedback_content(r.content)
            hit = [m for m in msgs if m["role"] == "assistant" and m["content"] == rated]
            events.append({"conversation_id": cid[sid], "session_id": sid, "timestamp": r.timestamp,
                           "feedback": r.feedback,
                           "assistant_msg_no": hit[0]["msg_no"] if hit else None,
                           "matched": bool(hit)})
        messages += msgs
    messages = pd.DataFrame(messages)
    events = pd.DataFrame(events).sort_values(["conversation_id", "timestamp"]).reset_index(drop=True)

    # final verdict per assistant message = last thumbs event (users can change their mind)
    last = (events[events["matched"]].sort_values("timestamp")
            .groupby(["conversation_id", "assistant_msg_no"]).agg(
                feedback_final=("feedback", "last"), n_feedback_events=("feedback", "size")))
    messages = messages.merge(last, how="left", left_on=["conversation_id", "msg_no"],
                              right_index=True)
    messages.loc[messages["role"] != "assistant", ["feedback_final", "n_feedback_events"]] = None

    # turns: every user message that got an assistant answer
    turns = []
    for conv, g in messages.groupby("conversation_id", sort=True):
        g = g.sort_values("msg_no").to_dict("records")
        history, turn_no = [], 0
        for i, m in enumerate(g):
            if m["role"] != "user":
                continue
            nxt = g[i + 1] if i + 1 < len(g) and g[i + 1]["role"] == "assistant" else None
            if nxt is None:
                continue  # unanswered last message
            turn_no += 1
            turns.append({
                "id": f"{conv}_T{turn_no:02d}",
                "conversation_id": conv,
                "turn_no": turn_no,
                "group": "opening question" if turn_no == 1 else "follow-up",
                "question": m["content"],
                "history_json": json.dumps(history, ensure_ascii=False),  # teacher-forced context
                "original_answer": nxt["content"],
                "original_feedback": nxt["feedback_final"] if isinstance(nxt["feedback_final"], str) else "",
                "n_feedback_events": int(nxt["n_feedback_events"]) if pd.notna(nxt["n_feedback_events"]) else 0,
                "question_words": len(m["content"].split()),
                "timestamp": m["timestamp"],
            })
            history = history + [{"role": "user", "content": m["content"]},
                                 {"role": "assistant", "content": nxt["content"]}]
    turns = pd.DataFrame(turns)

    conv_rows = []
    for conv, g in messages.groupby("conversation_id", sort=True):
        t = turns[turns["conversation_id"] == conv]
        users = g[g["role"] == "user"]
        conv_rows.append({
            "conversation_id": conv, "session_id": g["session_id"].iloc[0],
            "start": g["timestamp"].min(), "end": g["timestamp"].max(),
            "n_user_messages": len(users), "n_answered_turns": len(t),
            "last_message_unanswered": g.sort_values("msg_no")["role"].iloc[-1] == "user",
            "n_thumbs_up": int((t["original_feedback"] == "👍").sum()),
            "n_thumbs_down": int((t["original_feedback"] == "👎").sum()),
            "first_question": users["content"].iloc[0],
        })
    conversations = pd.DataFrame(conv_rows)
    meta = dict(n_files=n_files, n_empty=n_empty)
    return conversations, turns, messages, events, meta


FEEDBACK_README = """\
GRADE meeting - chatbot feedback, consolidated (generated by build_eval_datasets.py)

Source: {n_files} per-session CSV files ({n_empty} were empty and are ignored), exported 2026-05-07/08.
Each source row is one message (role = user | assistant) or one thumbs click (role = feedback, 👍/👎).
Only user messages and chatbot answers are kept as messages; thumbs clicks are attached to the
answer they rate (matched on the answer text).

Sheets
  conversations     one row per conversation (C01.. in chronological order): size, thumbs counts, first question.
  turns             one row per USER TURN that got an answer = the unit for evaluation.
                    - question          the user message
                    - history_json      all previous user/assistant messages of the conversation (the original
                                        answers, so every turn can be replayed independently = teacher forcing)
                    - original_answer   what the chatbot answered at the time
                    - original_feedback 👍 / 👎 / empty (last click if the user clicked several times)
                    - group             "opening question" (turn 1, self-contained) or "follow-up" (needs history;
                                        e.g. "yes", "and if I have just one domain with high risk?")
  messages          the full transcripts in reading order (one row per message), for manual review.
  feedback_events   every thumbs click with its time (a user can toggle 👍 <-> 👎).

Notes
  - There are no reference answers here, only the experts' thumbs. Evaluate these chats with reference-free
    criteria (relevance, faithfulness to the retrieved context, helpfulness) and compare the verdicts with the thumbs.
  - Some chats are tests of the bot (e.g. greetings, off-topic or prompt-injection attempts); they are kept.
"""


def write_feedback(folder: str) -> None:
    conversations, turns, messages, events, meta = build_feedback(folder)
    turns.to_csv(OUT / "grade_feedback_turns.csv", index=False)
    readme = pd.DataFrame({"README": FEEDBACK_README.format(**meta).splitlines()})
    with pd.ExcelWriter(OUT / "grade_feedback_conversations.xlsx", engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        conversations.to_excel(xw, sheet_name="conversations", index=False)
        turns.drop(columns=["timestamp"]).to_excel(xw, sheet_name="turns", index=False)
        messages.drop(columns=["message_id"]).to_excel(xw, sheet_name="messages", index=False)
        events.to_excel(xw, sheet_name="feedback_events", index=False)
        for name, ws in xw.sheets.items():
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = min(max(len(str(c.value or "")) for c in list(col)[:50]) + 2, 60)
                ws.column_dimensions[col[0].column_letter].width = width
    print(f"feedback: {len(conversations)} conversations, {len(turns)} turns, {len(messages)} messages, "
          f"{len(events)} thumbs events ({int((~events['matched']).sum())} unmatched)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--screening", required=True)
    ap.add_argument("--levels", required=True, help="SummaryEvaluation_GRADE_GPT.xlsx (levels A/B/C of the 17 questions)")
    ap.add_argument("--testset", required=True, help="QuestionDatasetRevised.xlsx")
    ap.add_argument("--rob", required=True)
    ap.add_argument("--feedback-dir", required=True)
    a = ap.parse_args()

    screening = build_screening(a.screening, a.levels)
    screening.to_csv(OUT / "grade_screening.csv", index=False)
    sq = set(screening["question"])
    sample = _testset(a.testset, "Folha1", sq)
    full = _testset(a.testset, "Sheet1", sq)
    sample.to_csv(OUT / "grade_testset_sample.csv", index=False)
    full.to_csv(OUT / "grade_testset_full.csv", index=False)
    rob = build_rob2(a.rob)
    rob.to_csv(OUT / "rob2_expert.csv", index=False)
    for name, df in [("grade_screening", screening), ("grade_testset_sample", sample),
                     ("grade_testset_full", full), ("rob2_expert", rob)]:
        extra = f", {int(df['in_screening'].sum())} also in screening" if "in_screening" in df else ""
        print(f"{name}: {len(df)} questions{extra}; groups: {df['group'].value_counts().to_dict()}")
    write_feedback(a.feedback_dir)


if __name__ == "__main__":
    main()
