from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from finrag.config import load_settings
from finrag.eval.score import score_answer
from finrag.ui.replay import (
    CATEGORY_OPTIONS,
    DATE_GUARD_REASON,
    REPLAY_INTRO,
    badge_for_score,
    badge_for_stored_score,
    category_counts,
    filter_scenarios,
    load_replay_scenarios,
    render_scenario_header,
    scenario_choices,
)
from finrag.ui.saved_examples import (
    ANSWERS_FILE,
    REPLAY_ANSWERS_FILE,
    RUN_DIRECTORY,
    load_question_and_answer_rows,
)

EXPECTED_COUNTS = {
    "all": 55,
    "doc:lucky": 16,
    "doc:bank": 14,
    "doc:sbp": 9,
    "doc:AMD": 8,
    "doc:AmEx": 8,
    "type:lookup": 23,
    "type:derived": 10,
    "type:text": 13,
    "type:table_row": 4,
    "type:unanswerable": 5,
    "outcome:improved_right_basic_wrong": 14,
    "outcome:basic_right_improved_wrong": 1,
    "outcome:all_wrong": 19,
    "outcome:all_right": 2,
    "outcome:unanswerable": 5,
    "outcome:manual": 3,
}
DISPLAY_FIELDS = (
    "unsupported_figure_warning",
    "citation_pages",
    "citation_units_scope",
    "retrieved_pages",
    "value_found_in_retrieved",
    "prompt_example_copy",
    "prompt_example_tokens",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _question_map() -> dict[str, dict[str, Any]]:
    questions, _, _, _ = load_question_and_answer_rows()
    return {str(row.get("id") or ""): row for row in questions}


@pytest.fixture(scope="module")
def scenarios():
    return load_replay_scenarios()


@pytest.fixture(scope="module")
def rows_and_path():
    _, rows, _, path = load_question_and_answer_rows()
    return rows, path


def test_replay_intro_is_exact() -> None:
    assert REPLAY_INTRO == (
        "Badges are the frozen scorer v2 verdicts computed from the stored run 2 "
        "answers and saved with them."
    )


def test_category_counts_and_filters(scenarios) -> None:
    counts = category_counts(scenarios)
    assert counts == EXPECTED_COUNTS
    assert list(counts) == [value for _, value in CATEGORY_OPTIONS]
    for value, expected in EXPECTED_COUNTS.items():
        filtered = filter_scenarios(scenarios, value)
        assert len(filtered) == expected
        assert [item.id for item in filtered] == sorted(item.id for item in filtered)


def test_scenario_labels_and_id_order(scenarios) -> None:
    choices = scenario_choices(scenarios)
    assert len(choices) == 55
    assert [value for _, value in choices] == sorted(item.id for item in scenarios)
    first = scenarios[0]
    question = " ".join(first.question.split())[:80]
    assert choices[0][0] == f"{first.id} · {first.document} · {first.qtype} · {question}"


def test_displayed_badges_match_all_165_stored_verdicts(scenarios, rows_and_path) -> None:
    rows, _ = rows_and_path
    assert len(rows) == 165
    columns = {
        (scenario.id, column.stored_system): column
        for scenario in scenarios
        for column in scenario.columns
    }
    assert len(columns) == 165

    badges: set[str] = set()
    for row in rows:
        qid = str(row.get("id") or "")
        system = str(row.get("system") or "")
        expected = badge_for_stored_score(row.get("score") or {})
        column = columns[(qid, system)]
        assert column.badge == expected, (qid, system)
        badges.add(column.badge)
    assert {"PASS", "FAIL", "ABSTAINED", "MANUAL"} <= badges


def test_stored_verdicts_equal_recomputed_scorer_when_raw_answers_exist() -> None:
    answers_path = load_settings().results_dir / RUN_DIRECTORY / ANSWERS_FILE
    if not answers_path.is_file():
        pytest.skip(f"{answers_path} is not present")
    q_by_id = _question_map()
    rows = _read_jsonl(answers_path)
    assert len(rows) == 165
    for row in rows:
        answer = row.get("answer") or {}
        recomputed = score_answer(
            q_by_id[str(row.get("id") or "")],
            answer,
            system=str(row.get("system") or ""),
            retrieved_texts=answer.get("retrieved_texts") or (),
            units_lines=answer.get("units_lines") or (),
        )
        assert badge_for_score(recomputed) == badge_for_stored_score(
            row.get("score") or {}
        ), (row.get("id"), row.get("system"))


def test_replay_export_has_precomputed_display_fields(rows_and_path) -> None:
    rows, path = rows_and_path
    if path.name != REPLAY_ANSWERS_FILE:
        pytest.skip(f"{path.name} is the legacy fallback")
    for row in rows:
        for field in DISPLAY_FIELDS:
            assert field in row, (row.get("id"), row.get("system"), field)
        assert "retrieved_texts" not in row
        assert "units_lines" not in row
        assert "answer" not in row


def test_guard_reason_and_prompt_warning(scenarios) -> None:
    unanswerable = next(item for item in scenarios if item.id == "unans-001")
    improved = next(
        column for column in unanswerable.columns if column.display_system == "improved_guarded"
    )
    assert improved.badge == "PASS"
    assert DATE_GUARD_REASON in improved.details
    assert "**gold page retrieved:** n.a." in improved.details
    alone = next(
        column for column in unanswerable.columns if column.stored_system == "llm_alone"
    )
    assert "no document access, cannot cite pages" in alone.details

    bank = next(item for item in scenarios if item.id == "bank-001")
    alone = next(column for column in bank.columns if column.stored_system == "llm_alone")
    assert "417,283" in alone.details
    assert "Warning" in alone.details


def test_reference_and_gold_pages_without_verification_line(scenarios) -> None:
    bank = next(item for item in scenarios if item.id == "bank-001")
    header = render_scenario_header(bank)
    assert "**Reference answer:**" in header
    assert "p." in header
    assert all("**Verification:**" not in render_scenario_header(item) for item in scenarios)
