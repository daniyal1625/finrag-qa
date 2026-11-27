from __future__ import annotations

import json
from typing import Any

import pytest
import yaml

from finrag.config import PathsConfig, Settings
from finrag.ui.saved_examples import load_saved_examples, select_saved_ids

SYSTEMS = ("llm_alone", "basic", "improved")

QUESTIONS = [
    {
        "id": "bank-001",
        "question": "Question bank-001?",
        "doc_id": "bank_ar_2025",
        "qtype": "lookup",
        "answer_type": "number",
        "gold_value": 125118917,
        "verified": True,
    },
    {
        "id": "bank-002",
        "question": "Question bank-002?",
        "doc_id": "bank_ar_2025",
        "qtype": "derived",
        "answer_type": "number",
        "gold_value": -7.39,
        "verified": False,
    },
    {
        "id": "bank-003",
        "question": "Question bank-003?",
        "doc_id": "bank_ar_2025",
        "qtype": "lookup",
        "answer_type": "number",
        "gold_value": 1,
        "verified": False,
    },
    {
        "id": "bank-005",
        "question": "Question bank-005?",
        "doc_id": "bank_ar_2025",
        "qtype": "lookup",
        "answer_type": "number",
        "gold_value": 145602310,
        "verified": False,
    },
    {
        "id": "bank-006",
        "question": "Question bank-006?",
        "doc_id": "bank_ar_2025",
        "qtype": "lookup",
        "answer_type": "number",
        "gold_value": 2,
        "verified": False,
    },
    {
        "id": "fb-aexp-00476",
        "question": "Question fb-aexp-00476?",
        "doc_id": "sec_10k_b",
        "qtype": "lookup",
        "answer_type": "text",
        "answers": ["There are none"],
        "verified": None,
    },
    {
        "id": "fb-amd-00563",
        "question": "Question fb-amd-00563?",
        "doc_id": "sec_10k_a",
        "qtype": "lookup",
        "answer_type": "number",
        "gold_value": 3,
        "verified": False,
    },
    {
        "id": "lucky-002",
        "question": "Question lucky-002?",
        "doc_id": "lucky_ar_2025",
        "qtype": "lookup",
        "answer_type": "number",
        "gold_value": 84498377,
        "verified": False,
    },
    {
        "id": "lucky-003",
        "question": "Question lucky-003?",
        "doc_id": "lucky_ar_2025",
        "qtype": "lookup",
        "answer_type": "number",
        "gold_value": 4,
        "verified": False,
    },
    {
        "id": "unans-001",
        "question": "Question unans-001?",
        "doc_id": "lucky_ar_2025",
        "qtype": "unanswerable",
        "answer_type": "abstain",
        "verified": False,
    },
    {
        "id": "unans-002",
        "question": "Question unans-002?",
        "doc_id": "lucky_ar_2025",
        "qtype": "unanswerable",
        "answer_type": "abstain",
        "verified": False,
    },
]

# correct flags in SYSTEMS order: llm_alone, basic, improved
CORRECTNESS = {
    "bank-001": (False, False, True),
    "bank-002": (False, False, False),
    "bank-003": (False, False, False),
    "bank-005": (False, False, True),
    "bank-006": (False, False, True),
    "fb-aexp-00476": (False, False, True),
    "fb-amd-00563": (False, False, True),
    "lucky-002": (False, True, False),
    "lucky-003": (False, True, False),
    "unans-001": (True, True, True),
    "unans-002": (True, True, True),
}


def _row(qid: str, system: str, correct: bool) -> dict[str, Any]:
    abstained = qid.startswith("unans-")
    return {
        "id": qid,
        "system": system,
        "doc_id": next(q["doc_id"] for q in QUESTIONS if q["id"] == qid),
        "question": f"Question {qid}?",
        "answer": {
            "answer_text": f"<exact answer for {qid} / {system}> & more",
            "abstained": abstained,
        },
        "score": {
            "correct": correct,
            "abstained": abstained,
            "failure_tag": None if correct else "wrong_answer",
        },
    }


@pytest.fixture
def saved_settings(tmp_path):
    questions_path = tmp_path / "questions.yaml"
    questions_path.write_text(
        yaml.safe_dump({"questions": QUESTIONS}, sort_keys=False), encoding="utf-8"
    )
    answers_dir = tmp_path / "results" / "qwen2.5_3b"
    answers_dir.mkdir(parents=True)
    answers_path = answers_dir / "answers.jsonl"
    rows = []
    for question in QUESTIONS:
        qid = question["id"]
        for system, correct in zip(SYSTEMS, CORRECTNESS[qid], strict=True):
            rows.append(_row(qid, system, correct))
    answers_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    paths = PathsConfig(
        data_raw=tmp_path / "raw",
        data_processed=tmp_path / "processed",
        data_index=tmp_path / "index",
        chroma_dir=tmp_path / "index" / "chroma",
        bm25_dir=tmp_path / "index" / "bm25",
        manifest=tmp_path / "manifest.lock.json",
        sources=tmp_path / "sources.yaml",
        eval_dir=tmp_path / "eval",
        questions=questions_path,
        results_dir=tmp_path / "results",
    )
    return Settings(paths=paths)


def test_select_saved_ids_applies_fixed_rule(saved_settings) -> None:
    examples = load_saved_examples(saved_settings)
    assert [item["id"] for item in examples] == [
        "bank-001",
        "bank-005",
        "bank-002",
        "unans-001",
        "fb-aexp-00476",
        "lucky-002",
    ]
    reasons = [item["reason"] for item in examples]
    assert "first by id among sbp/bank/lucky" in reasons[0]
    assert "all three wrong" in reasons[2]
    assert "unanswerable" in reasons[3]
    assert "SEC document" in reasons[4]
    assert "improved wrong, basic correct" in reasons[5]
    assert select_saved_ids(QUESTIONS, []) == []


def test_saved_loader_preserves_answer_text_and_gold(saved_settings) -> None:
    examples = {item["id"]: item for item in load_saved_examples(saved_settings)}
    bank = examples["bank-001"]
    assert bank["gold_answer"] == "125118917"
    assert bank["verified"] is True
    improved = next(system for system in bank["systems"] if system["system"] == "improved")
    assert improved["answer_text"] == "<exact answer for bank-001 / improved> & more"
    assert improved["verdict"] == "correct"
    assert "correct=True" in bank["markdown"]
    assert "correct=False" in bank["markdown"]
    assert "&lt;exact answer for bank-001 / improved&gt; &amp; more" in bank["markdown"]

    unanswerable = examples["unans-001"]
    assert unanswerable["gold_answer"] == "ABSTAIN"
    assert unanswerable["verified"] is False
    assert all(system["verdict"] == "correct" for system in unanswerable["systems"])

    sec = examples["fb-aexp-00476"]
    assert sec["doc_id"] == "sec_10k_b"
    assert sec["gold_answer"] == "There are none"
    assert sec["verified"] is False
