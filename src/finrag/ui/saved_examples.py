"""Instant saved examples from the clean Stage 7 evaluation run.

This module only reads committed YAML/JSONL artifacts. It never calls the API or
an LLM, and it does not recompute any score.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from finrag.config import Settings, load_settings

SAVED_SYSTEMS = ("llm_alone", "basic", "improved")
RUN_DIRECTORY = "qwen2.5_3b"
ANSWERS_FILE = "answers.jsonl"
REPLAY_ANSWERS_FILE = "replay_answers.jsonl"
SEC_DOC_IDS = frozenset({"sec_10k_a", "sec_10k_b"})
SAVED_EXAMPLES_LABEL = (
    "Selected examples from evaluation run 2. See the README results table for the full picture."
)


@dataclass(frozen=True)
class SavedExampleChoice:
    id: str
    doc_id: str
    reason: str


def _correct(row: dict[str, Any] | None) -> bool:
    return bool(row and (row.get("score") or {}).get("correct") is True)


def _wrong(row: dict[str, Any] | None) -> bool:
    return bool(row and (row.get("score") or {}).get("correct") is False)


def _abstained(row: dict[str, Any] | None) -> bool:
    return bool(row and (row.get("score") or {}).get("abstained") is True)


def _has_all_systems(by_id: dict[str, dict[str, dict[str, Any]]], qid: str) -> bool:
    return all(system in by_id.get(qid, {}) for system in SAVED_SYSTEMS)


def _first_new(candidates: list[str], selected: list[str]) -> str | None:
    return next((qid for qid in candidates if qid not in selected), None)


def select_saved_ids(
    questions: list[dict[str, Any]], answers: list[dict[str, Any]]
) -> list[SavedExampleChoice]:
    """Apply the fixed six-example rule to a loaded evaluation result set."""
    q_by_id = {str(item.get("id") or ""): item for item in questions if item.get("id")}
    by_id: dict[str, dict[str, dict[str, Any]]] = {}
    for row in answers:
        qid = str(row.get("id") or "")
        system = str(row.get("system") or "")
        if qid in q_by_id and system in SAVED_SYSTEMS:
            by_id.setdefault(qid, {})[system] = row

    ids = sorted(q_by_id)
    complete = [qid for qid in ids if _has_all_systems(by_id, qid)]

    def rows(qid: str) -> dict[str, dict[str, Any]]:
        return by_id[qid]

    group_a = [
        qid
        for qid in complete
        if str(qid).split("-")[0] in {"sbp", "bank", "lucky"}
        and _correct(rows(qid)["improved"])
        and _wrong(rows(qid)["basic"])
    ]
    group_b = [
        qid
        for qid in complete
        if all(_wrong(rows(qid)[system]) for system in SAVED_SYSTEMS)
    ]
    group_c = [
        qid
        for qid in complete
        if str(q_by_id[qid].get("qtype") or "") == "unanswerable"
        and _abstained(rows(qid)["basic"])
        and _abstained(rows(qid)["improved"])
    ]
    group_d = [
        qid
        for qid in complete
        if q_by_id[qid].get("doc_id") in SEC_DOC_IDS
        and _correct(rows(qid)["improved"])
    ]
    group_e = [
        qid
        for qid in complete
        if _wrong(rows(qid)["improved"]) and _correct(rows(qid)["basic"])
    ]

    selected: list[SavedExampleChoice] = []

    def add(qid: str | None, reason: str) -> None:
        if qid is None or any(choice.id == qid for choice in selected):
            return
        selected.append(
            SavedExampleChoice(id=qid, doc_id=str(q_by_id[qid].get("doc_id") or ""), reason=reason)
        )

    for qid in group_a[:2]:
        add(
            qid,
            "improved correct, basic wrong (first by id among sbp/bank/lucky)",
        )
    add(
        _first_new(group_b, [choice.id for choice in selected]),
        "all three wrong (first by id)",
    )
    add(
        _first_new(group_c, [choice.id for choice in selected]),
        "unanswerable; basic and improved abstain (first by id)",
    )
    add(
        _first_new(group_d, [choice.id for choice in selected]),
        "SEC document; improved correct (first by id)",
    )
    fallback_e = _first_new(group_e, [choice.id for choice in selected])
    if fallback_e is not None:
        add(fallback_e, "improved wrong, basic correct (first by id)")
    else:
        add(
            _first_new(group_b, [choice.id for choice in selected]),
            "no improved-wrong/basic-correct example; next all-wrong one",
        )
    return selected


def _gold_answer(question: dict[str, Any]) -> str:
    if (
        str(question.get("qtype") or "") == "unanswerable"
        or str(question.get("answer_type") or "") == "abstain"
    ):
        return "ABSTAIN"
    for key in ("gold_text", "gold_value"):
        value = question.get(key)
        if value not in (None, ""):
            return str(value)
    answers = question.get("answers") or []
    if answers:
        return "; ".join(str(item) for item in answers)
    return "n/a"


def _verdict(row: dict[str, Any]) -> str:
    correct = (row.get("score") or {}).get("correct")
    if correct is True:
        return "correct"
    if correct is False:
        return "wrong"
    return "n/a"


def _score_line(score: dict[str, Any]) -> str:
    abstained = "yes" if score.get("abstained") is True else "no"
    failure = str(score.get("failure_tag") or "-")
    return (
        f"correct={score.get('correct')}; abstained={abstained}; failure_tag={failure}"
    )


def render_saved_example(example: dict[str, Any]) -> str:
    lines = [
        f"## {example['id']} — {example['doc_id']}",
        f"**Why selected:** {example['reason']}",
        "**Question:**",
        "<pre>" + html.escape(example["question"]) + "</pre>",
        "**Gold answer:** <pre>" + html.escape(example["gold_answer"]) + "</pre>",
        f"**Verified:** {'yes' if example['verified'] else 'no'}",
    ]
    for system in example["systems"]:
        lines.append(f"### {system['system']}")
        lines.append(
            f"**Scorer verdict:** {system['verdict']} ({_score_line(system['score'])})"
        )
        lines.append("<pre>" + html.escape(system["answer_text"]) + "</pre>")
    return "\n\n".join(lines)


def load_question_and_answer_rows(
    settings: Settings | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Path, Path]:
    """Read the committed questions and publishable run-2 answers, with no LLM calls.

    The cleaned replay export is preferred. The raw ``answers.jsonl`` file is read
    only when that export is absent (for example in local unit-test fixtures).
    """
    resolved = settings or load_settings()
    questions_path: Path = resolved.questions_path
    run_dir = resolved.results_dir / RUN_DIRECTORY
    replay_path = run_dir / REPLAY_ANSWERS_FILE
    answers_path = replay_path if replay_path.is_file() else run_dir / ANSWERS_FILE

    payload = yaml.safe_load(questions_path.read_text(encoding="utf-8")) or {}
    questions = payload.get("questions") or []
    if not isinstance(questions, list):
        raise ValueError(f"{questions_path}: 'questions' must be a list")

    answers: list[dict[str, Any]] = []
    with answers_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{answers_path}:{line_number}: expected a JSON object")
            answers.append(row)
    return questions, answers, questions_path, answers_path


def load_saved_examples(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Load the six fixed examples and their exact stored answer text."""
    questions, answers, _, _ = load_question_and_answer_rows(settings)

    by_id: dict[str, dict[str, dict[str, Any]]] = {}
    for row in answers:
        qid = str(row.get("id") or "")
        system = str(row.get("system") or "")
        if system in SAVED_SYSTEMS:
            by_id.setdefault(qid, {})[system] = row
    q_by_id = {str(item.get("id") or ""): item for item in questions if item.get("id")}

    examples: list[dict[str, Any]] = []
    for choice in select_saved_ids(questions, answers):
        question = q_by_id[choice.id]
        systems = []
        for system in SAVED_SYSTEMS:
            row = by_id[choice.id][system]
            answer = row.get("answer") or {}
            systems.append(
                {
                    "system": system,
                    "answer_text": str(answer.get("answer_text") or ""),
                    "verdict": _verdict(row),
                    "score": row.get("score") or {},
                }
            )
        example = {
            "id": choice.id,
            "doc_id": choice.doc_id,
            "question": str(question.get("question") or "").strip(),
            "gold_answer": _gold_answer(question),
            "verified": question.get("verified") is True,
            "reason": choice.reason,
            "systems": systems,
        }
        example["markdown"] = render_saved_example(example)
        examples.append(example)
    return examples
