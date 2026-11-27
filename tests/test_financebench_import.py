from __future__ import annotations

import pytest

from finrag.eval.financebench_import import (
    BLOCK_END,
    BLOCK_START,
    choose_offset,
    evidence_pages,
    mean_coverage,
    question_for,
    render_block,
    replace_block,
    select_rows,
    token_coverage,
)


def row(**overrides) -> dict:
    base = {
        "financebench_id": "financebench_id_00757",
        "doc_name": "AMD_2022_10K",
        "question": "Did AMD report customer concentration in FY22?",
        "answer": "Yes, one customer accounted for 16% of consolidated net revenue",
        "evidence": [
            {"evidence_page_num": 11, "evidence_text": "one customer accounted for 16% of revenue"}
        ],
    }
    return {**base, **overrides}


def test_select_rows_filters_and_sorts() -> None:
    rows = [
        row(doc_name="ZZZ_2020_10K"),
        row(financebench_id="financebench_id_00002", doc_name="AMD_2022_10K"),
        row(financebench_id="financebench_id_00001", doc_name="AMD_2022_10K"),
        row(doc_name="AMERICANEXPRESS_2022_10K"),
    ]
    picked = select_rows(rows, ["AMD_2022_10K", "AMERICANEXPRESS_2022_10K"])
    assert [item["financebench_id"] for item in picked] == [
        "financebench_id_00001",
        "financebench_id_00002",
        "financebench_id_00757",
    ]
    assert all(item["doc_name"] != "ZZZ_2020_10K" for item in picked)


def test_evidence_pages_applies_the_offset() -> None:
    item = row(evidence=[{"evidence_page_num": 11}, {"evidence_page_num": 3}])
    assert evidence_pages(item, 0) == [3, 11]
    assert evidence_pages(item, 1) == [4, 12]
    assert evidence_pages({"evidence": []}, 1) == []


def test_token_coverage_ignores_short_words_and_case() -> None:
    assert token_coverage("Customer accounted for 16% of revenue", "customer ACCOUNTED for revenue") == 1.0
    assert token_coverage("", "anything") == 0.0
    assert token_coverage("unrelated wording here", "nothing similar") == 0.0


def test_choose_offset_picks_the_convention_the_pdf_confirms() -> None:
    pages = {12: "one customer accounted for 16% of consolidated net revenue"}
    offset, scores = choose_offset([row()], pages)
    assert offset == 1
    assert scores[1] > scores[0]


def test_choose_offset_rejects_a_tie() -> None:
    pages = {11: "one customer accounted for 16% of revenue", 12: "one customer accounted for 16% of revenue"}
    with pytest.raises(ValueError, match="ambiguous"):
        choose_offset([row()], pages)


def test_choose_offset_rejects_low_coverage() -> None:
    with pytest.raises(ValueError, match="coverage"):
        choose_offset([row()], {12: "unrelated page"})
    assert mean_coverage([row()], {12: "unrelated page"}, 1) == 0.0


def test_question_for_maps_pages_and_keeps_the_dataset_answer() -> None:
    question = question_for(row(), doc_id="sec_10k_a", offset=1, prefix="fb-amd")
    assert question["id"] == "fb-amd-00757"
    assert question["category"] == "financebench"
    assert question["doc_id"] == "sec_10k_a"
    assert question["page"] == 12  # dataset 11 (0-based) -> page 12
    assert question["answers"] == [row()["answer"]]
    assert question["qtype"] == "lookup"
    assert question["answer_type"] == "text"
    assert question["must_include"] == [["yes"], ["16%", "16 percent"]]
    assert "financebench_id_00757" in question["notes"]
    assert "evidence_page_num 11" in question["notes"]


def test_question_for_uses_answer_scoring_and_preserves_split() -> None:
    name = question_for(
        row(financebench_id="financebench_id_00563", answer="Data Center"),
        doc_id="sec_10k_a",
        offset=1,
        prefix="fb-amd",
        split="dev",
    )
    assert name["split"] == "dev"
    assert name["answer_type"] == "text"
    assert name["must_include"] == [["Data Center"]]

    number = question_for(
        row(
            financebench_id="financebench_id_00222",
            answer="Yes. The quick ratio is 1.57, calculated as current assets / current liabilities.",
        ),
        doc_id="sec_10k_a",
        offset=1,
        prefix="fb-amd",
    )
    assert number["answer_type"] == "number"
    assert number["gold_value"] == 1.57
    assert number["unit"] == "ratio"
    assert number["tolerance_abs"] == 0.01
    assert "scale" not in number

    manual = question_for(
        row(financebench_id="financebench_id_01279"),
        doc_id="sec_10k_a",
        offset=1,
        prefix="fb-amd",
    )
    assert manual["grading"] == "manual"
    assert manual["rubric"] == "must identify operating activities as the largest cash source"
    assert "must_include" not in manual


def test_question_for_records_multi_page_evidence() -> None:
    item = row(evidence=[{"evidence_page_num": 11}, {"evidence_page_num": 12}])
    question = question_for(item, doc_id="sec_10k_a", offset=1, prefix="fb-amd")
    assert question["page"] == 12
    assert "pages [12, 13]" in question["notes"]


def test_replace_block_is_idempotent_and_preserves_other_text() -> None:
    original = (
        "questions:\n"
        "  - id: lucky-001\n"
        "    answers: []\n"
        f"{BLOCK_START}\n"
        "  - id: fb-old\n"
        f"{BLOCK_END}\n"
        "  - id: unans-001\n"
    )
    block = render_block([question_for(row(), doc_id="sec_10k_a", offset=1, prefix="fb-amd")])
    once = replace_block(original, block)
    twice = replace_block(once, block)
    assert once == twice
    assert "  - id: lucky-001" in once
    assert "  - id: unans-001" in once
    assert "  - id: fb-old" not in once
    assert "  - id: fb-amd-00757" in once
    assert once.count(BLOCK_START) == 1


def test_replace_block_requires_markers() -> None:
    with pytest.raises(ValueError, match="markers"):
        replace_block("questions:\n  - id: lucky-001\n", "  - id: fb-1\n")


def test_replace_block_rejects_reversed_markers() -> None:
    text = f"{BLOCK_END}\n{BLOCK_START}\n"
    with pytest.raises(ValueError, match="before"):
        replace_block(text, "  - id: fb-1\n")
