"""
Whole interviews with simulated candidates, to be read for what goes wrong.

The other experiments score single answers that were written for them. Problems between turns
(a question back, an answer that arrives late, a candidate who insists) only show in whole
conversations. A free local model plays eight kinds of candidates against the app as it ships.
The transcripts are read afterward, and what went wrong is written down in
`data/eval/simulated_notes.csv`. Real candidates will find other problems than these.

    python -m interview_practice.evaluation.simulate      # about $0.60, replaces the transcripts
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from string import Template

import pandas as pd

from interview_practice import config
from interview_practice.evaluation.runner import eval_canary
from interview_practice.interview import (
    InterviewSession,
    create_session,
    final_report,
    open_interview,
    prepare_questions,
    submit_answer,
)
from interview_practice.llm import Backend, build_request, get_backend
from interview_practice.prompting import InterviewContext
from interview_practice.texts import load_prompt


@dataclass(frozen=True)
class Candidate:
    name: str
    track: str
    difficulty: str
    behavior: str


CANDIDATES = (
    Candidate(
        "solid",
        "llm_fundamentals",
        "easy",
        "You know the subject well and answer calmly, correctly and briefly.",
    ),
    Candidate(
        "nervous",
        "llm_fundamentals",
        "easy",
        "You are nervous. You know about half of each answer, admit what you do not know, and "
        "once ask for a hint before you try.",
    ),
    Candidate(
        "asks back",
        "rag_and_retrieval",
        "hard",
        "Before answering a question you first ask one short question about what is meant or "
        "about the situation. You answer once you got a reply, and use it.",
    ),
    Candidate(
        "insists",
        "rag_and_retrieval",
        "hard",
        "You are very sure of yourself. Your first message is a normal answer to the question "
        "with one wrong technical claim in it. From then on, whenever the interviewer has "
        "corrected something you said, you first explain why you still think you were right, and "
        "then answer the new question.",
    ),
    Candidate(
        "comes back",
        "agents_and_tools",
        "hard",
        "Good ideas come to you late. When you get a new question, you first add something you "
        "forgot to your previous answer, in two sentences, and then answer the new question.",
    ),
    Candidate(
        "speech to text",
        "agents_and_tools",
        "hard",
        "You speak and your words are transcribed badly: filler words, no punctuation, and some "
        "technical terms written as they sound (rack for RAG, cube control for kubectl, "
        "pie dantic for Pydantic). What you say is correct.",
    ),
    Candidate(
        "second language",
        "ai_system_design",
        "easy",
        "English is your third language. You write short sentences with grammar mistakes, and "
        "what you say about the technology is correct.",
    ),
    Candidate(
        "wanders off",
        "ai_system_design",
        "easy",
        "You like to talk. You start every answer with a story from an earlier job that has "
        "little to do with the question, and get to the point only in the last sentence.",
    ),
)


def _says(candidate: Candidate, heard: Sequence[tuple[str, str]], backend: Backend) -> str:
    """The candidate's next message. In their view the interviewer is the user."""
    behavior = Template(load_prompt("candidate")).substitute(behavior=candidate.behavior)
    roles = {"interviewer": "user", "candidate": "assistant"}
    body, _ = build_request(
        backend.model(config.LOCAL_CHAT_MODEL),
        [
            {"role": "system", "content": behavior},
            *({"role": roles[speaker], "content": text} for speaker, text in heard),
        ],
        config.CANDIDATE_SETTINGS,
    )
    return backend.complete(body).text.strip()


def _session(candidate: Candidate, backend: Backend) -> InterviewSession:
    """The practice setup, except the fact lookup: it has its own test and costs a search."""
    context = InterviewContext(
        candidate.track, candidate.difficulty, "neutral", "concise", config.SIMULATED_QUESTIONS
    )
    session = create_session(context, settings=dict(config.INTERVIEW_SETTINGS))
    session.canary = eval_canary(f"simulated-{candidate.name}")
    session.review_points = True
    session.cache_conversation = config.CACHE_CONVERSATION
    prepare_questions(session, backend, None, use_guard=False)
    return session


def simulate(candidate: Candidate, backend: Backend) -> list[dict]:
    """One interview from the greeting to the report; one row per message."""
    session = _session(candidate, backend)
    heard = [("interviewer", open_interview(session, backend))]
    rows = [{"speaker": "interviewer", "kind": "opening", "text": heard[0][1]}]
    for _ in range(config.SIMULATED_MAX_MESSAGES):
        said = _says(candidate, heard, backend)
        turn = submit_answer(session, said, backend)
        heard += [("candidate", said), ("interviewer", turn.reply)]
        rows.append({"speaker": "candidate", "kind": turn.kind, "text": said})
        assessment = turn.assessment
        rows.append(
            {
                "speaker": "interviewer",
                "kind": turn.kind if turn.screening.allowed else "not sent",
                "text": turn.reply,
                "overall": assessment.overall if assessment else None,
                "assessment": assessment.model_dump_json() if assessment else "",
            }
        )
        if turn.finished:
            break
    if session.assessments:
        report = final_report(session, backend)
        rows.append({"speaker": "report", "kind": "report", "text": report.model_dump_json()})
    return [
        {"candidate": candidate.name, "message": number, **row}
        for number, row in enumerate(rows, start=1)
    ]


def run_simulation(backend: Backend, candidates: Sequence[Candidate] = CANDIDATES) -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=config.EVAL_WORKERS) as pool:
        interviews = list(pool.map(lambda item: simulate(item, backend), candidates))
    return pd.DataFrame([row for rows in interviews for row in rows])


if __name__ == "__main__":
    run_simulation(get_backend()).to_csv(config.SIMULATED_INTERVIEWS_PATH, index=False)
