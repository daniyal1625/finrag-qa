from __future__ import annotations

import copy
from pathlib import Path

from finrag.eval.targets import (
    CATEGORIES,
    category_of,
    id_matches_category,
    validate_questions,
)

TARGETS = {"financebench": 1, "lucky": 1, "bank": 1, "sbp": 1, "unanswerable": 1, "total": 5}
DOC_TARGETS = {
    "sec_10k_a": 1,
    "lucky_ar_2025": 1,
    "bank_ar_2025": 1,
    "sbp_aar_2025": 1,
}


def question(**overrides) -> dict:
    base = {
        "id": "lucky-001",
        "category": "lucky",
        "qtype": "lookup",
        "answer_type": "number",
        "scope": "consolidated",
        "source": "own",
        "question": "What was the profit after taxation?",
        "answers": ["Rs. 1,234 million"],
        "doc_id": "lucky_ar_2025",
        "page": 12,
    }
    return {**base, **overrides}


def complete_set() -> list[dict]:
    return [
        question(
            id="fb-amd-00222",
            category="financebench",
            qtype="text",
            answer_type="text",
            doc_id="sec_10k_a",
            answers=["Data Center"],
            page=48,
        ),
        question(),
        question(id="bank-001", category="bank", doc_id="bank_ar_2025"),
        question(id="sbp-001", category="sbp", doc_id="sbp_aar_2025"),
        question(
            id="unans-001",
            category="unanswerable",
            qtype="unanswerable",
            answer_type="abstain",
            scope="na",
            doc_id="lucky_ar_2025",
            reason="The named company is not covered by this report.",
            answers=[],
            page=None,
        ),
    ]


DOCS = {"sec_10k_a", "lucky_ar_2025", "bank_ar_2025", "sbp_aar_2025"}


def validate(rows, **kwargs):
    return validate_questions(rows, TARGETS, ready_doc_ids=DOCS, doc_targets=DOC_TARGETS, **kwargs)


def test_complete_set_passes() -> None:
    report = validate(complete_set())
    assert report.ok, report.format()
    assert report.counts == dict.fromkeys(CATEGORIES, 1)
    assert report.total == 5
    assert report.targets["total"] == 5
    assert not report.warnings
    assert report.qtype_counts["lookup"] == 3
    assert report.qtype_counts["unanswerable"] == 1
    assert "qtype" in report.format()
    assert "answerable doc_id" in report.format()
    assert "split" in report.format()


def test_missing_category_is_an_error() -> None:
    rows = complete_set()
    rows[1] = {k: v for k, v in rows[1].items() if k != "category"}
    report = validate(rows)
    assert not report.ok
    assert any(issue.code == "bad_category" for issue in report.errors)


def test_unknown_category_is_an_error() -> None:
    report = validate([question(category="sbp-annual")])
    assert any(issue.code == "bad_category" for issue in report.errors)


def test_id_prefix_must_match_category() -> None:
    rows = complete_set()
    rows[1] = question(id="bank-999")
    report = validate(rows)
    assert any(issue.code == "id_prefix" for issue in report.errors)


def test_duplicate_ids_are_reported() -> None:
    rows = complete_set()
    rows[2] = question(id="lucky-001", category="bank", doc_id="bank_ar_2025")
    report = validate(rows)
    assert any(issue.code == "duplicate_id" for issue in report.errors)


def test_count_mismatch_is_an_error() -> None:
    rows = complete_set()[:-1]
    report = validate(rows)
    codes = {issue.code for issue in report.errors}
    assert "count_mismatch" in codes
    assert "total_mismatch" in codes


def test_unknown_document_is_an_error() -> None:
    rows = complete_set()
    rows[1] = question(doc_id="some_other_report")
    report = validate(rows)
    assert any(issue.code == "unknown_doc" for issue in report.errors)


def test_doc_id_is_required_on_every_row() -> None:
    rows = complete_set()
    rows[1].pop("doc_id")
    report = validate(rows)
    assert any(issue.code == "missing_doc" for issue in report.errors)


def test_qtype_is_required_and_must_be_known() -> None:
    rows = complete_set()
    rows[1].pop("qtype")
    report = validate(rows)
    assert any(issue.code == "missing_qtype" for issue in report.errors)

    rows = complete_set()
    rows[1]["qtype"] = "trick-question"
    report = validate(rows)
    assert any(issue.code == "bad_qtype" for issue in report.errors)


def test_derived_requires_a_formula() -> None:
    rows = complete_set()
    rows[1]["qtype"] = "derived"
    report = validate(rows)
    assert any(issue.code == "missing_formula" for issue in report.errors)

    rows[1]["formula"] = "(current - prior) / prior"
    assert validate(rows).ok


def test_answer_without_page_is_an_error() -> None:
    rows = complete_set()
    rows[1] = question(page=None)
    report = validate(rows)
    assert any(issue.code == "missing_page" for issue in report.errors)


def test_gold_pages_pdf_is_accepted_as_the_page_field() -> None:
    rows = complete_set()
    rows[1] = question(page=None, gold_pages_pdf=[12])
    report = validate(rows)
    assert not any(issue.code == "missing_page" for issue in report.errors)


def test_bad_page_is_an_error() -> None:
    rows = complete_set()
    rows[1] = question(page=0)
    report = validate(rows)
    assert any(issue.code == "bad_page" for issue in report.errors)


def test_empty_gold_warns_by_default_and_fails_when_strict() -> None:
    rows = complete_set()
    rows[1] = question(answers=[], gold_value=None, gold_text=None, gold_pages_pdf=[], page=None)
    relaxed = validate(rows)
    assert relaxed.ok
    assert any(issue.code == "empty_answers" for issue in relaxed.warnings)

    strict = validate(rows, strict_answers=True)
    assert not strict.ok
    assert any(issue.code == "empty_answers" for issue in strict.errors)


def test_page_without_answer_warns() -> None:
    rows = complete_set()
    rows[1] = question(answers=[], page=7)
    report = validate(rows)
    assert any(issue.code == "page_without_answer" for issue in report.warnings)


def test_unanswerable_needs_reason_and_no_gold() -> None:
    bad = question(
        id="unans-001",
        category="unanswerable",
        qtype="unanswerable",
        answer_type="abstain",
        scope="na",
        doc_id="sbp_aar_2025",
        answers=["Rs. 5"],
        page=3,
    )
    others = [row for row in complete_set() if row["category"] != "unanswerable"]
    report = validate([*others, bad])
    codes = {issue.code for issue in report.errors}
    assert {"missing_reason", "unanswerable_has_answer", "unanswerable_has_page"} <= codes


def test_doc_count_mismatch_is_an_error() -> None:
    targets = {**DOC_TARGETS, "lucky_ar_2025": 2}
    report = validate_questions(
        complete_set(), TARGETS, ready_doc_ids=DOCS, doc_targets=targets
    )
    assert any(issue.code == "doc_count_mismatch" for issue in report.errors)


def test_validation_does_not_mutate_the_input() -> None:
    rows = complete_set()
    snapshot = copy.deepcopy(rows)
    validate(rows)
    assert rows == snapshot


def test_category_of_and_prefix_helpers() -> None:
    assert category_of({"category": "Bank"}) == "bank"
    assert category_of({"category": "nonsense"}) is None
    assert category_of({}) is None
    assert id_matches_category("fb-amd-001", "financebench")
    assert not id_matches_category("lucky-001", "bank")
    assert not id_matches_category("fbx-001", "financebench")


def test_scoring_fields_accept_strings_groups_and_defaults() -> None:
    rows = complete_set()
    rows[0] = question(
        id="fb-amd-00757",
        category="financebench",
        qtype="lookup",
        answer_type="text",
        doc_id="sec_10k_a",
        answers=["Yes, one customer accounted for 16% of revenue"],
        page=12,
        must_include=[["yes"], ["16%", "16 percent"]],
        must_not_include=["not able", "unable"],
        tolerance_abs=0.01,
        rubric="check the concentration phrase",
    )
    report = validate(rows)
    assert report.ok, report.format()


def test_bad_grading_is_an_error_and_missing_defaults_to_auto() -> None:
    rows = complete_set()
    assert "grading" not in rows[1]
    assert validate(rows).ok

    rows[1]["grading"] = "auto"
    assert validate(rows).ok
    rows[1]["grading"] = "human"
    report = validate(rows)
    assert any(issue.code == "bad_grading" for issue in report.errors)


def test_must_include_shape_is_validated() -> None:
    rows = complete_set()
    rows[1].update(must_include=["Data Center", ["EMEA", "APAC"]])
    assert validate(rows).ok

    for bad in ("Data Center", [[]], [["ok", 7]], [None], [""], [[""]]):
        rows = complete_set()
        rows[1]["must_include"] = bad
        report = validate(rows)
        assert any(issue.code == "bad_must_include" for issue in report.errors), bad


def test_must_not_include_and_tolerance_abs_are_validated() -> None:
    rows = complete_set()
    rows[1].update(must_not_include=["not able", "unable"], tolerance_abs=0)
    assert validate(rows).ok

    for bad in ("unable", ["unable", 7], [""]):
        rows = complete_set()
        rows[1]["must_not_include"] = bad
        report = validate(rows)
        assert any(issue.code == "bad_must_not_include" for issue in report.errors), bad

    for bad in ("0.1", -0.1, True):
        rows = complete_set()
        rows[1]["tolerance_abs"] = bad
        report = validate(rows)
        assert any(issue.code == "bad_tolerance_abs" for issue in report.errors), bad

    rows = complete_set()
    rows[1]["rubric"] = 12
    assert any(issue.code == "bad_rubric" for issue in validate(rows).errors)


def test_repository_question_file_is_a_valid_55_question_set() -> None:
    """The committed file must satisfy the targets (gold answers may still be empty)."""
    from finrag.config import PROJECT_ROOT, load_settings
    from finrag.eval.run_eval import load_questions

    settings = load_settings()
    questions = load_questions(PROJECT_ROOT / "eval" / "questions.yaml")
    report = validate_questions(
        questions,
        settings.eval.targets.model_dump(exclude={"doc_targets"}),
        ready_doc_ids=None,  # corpus verification is covered by the download lock
        doc_targets=settings.eval.targets.doc_targets,
    )
    assert report.ok, report.format()
    assert report.total == 55
    assert len([issue for issue in report.warnings if issue.code == "empty_answers"]) == 0


def test_load_questions_passes_new_fields_through(tmp_path: Path) -> None:
    from finrag.eval.run_eval import load_questions

    path = tmp_path / "questions.yaml"
    path.write_text(
        "questions:\n"
        "  - id: lucky-001\n"
        "    category: lucky\n"
        "    qtype: lookup\n"
        "    answer_type: number\n"
        "    scope: consolidated\n"
        "    gold_value: 123\n"
        "    gold_pages_pdf: [12]\n"
        "    question: What was the figure?\n",
        encoding="utf-8",
    )
    loaded = load_questions(path)
    row = loaded[0]
    assert row["qtype"] == "lookup"
    assert row["scope"] == "consolidated"
    assert row["answers"] == ["123"]
    assert row["page"] == 12
    assert row["tolerance_rel"] == 0.005
    assert row["verified"] is False


def test_load_questions_all_split_disables_filtering(tmp_path: Path) -> None:
    from finrag.eval.run_eval import load_questions

    path = tmp_path / "questions.yaml"
    path.write_text(
        "questions:\n"
        "  - id: a\n"
        "    split: dev\n"
        "    question: one\n"
        "  - id: b\n"
        "    split: test\n"
        "    question: two\n",
        encoding="utf-8",
    )
    assert [row["id"] for row in load_questions(path)] == ["a", "b"]
    assert [row["id"] for row in load_questions(path, "dev")] == ["a"]
    assert [row["id"] for row in load_questions(path, "all")] == ["a", "b"]
