from __future__ import annotations

import pytest

from finrag.eval.score import (
    ABSTENTION_PHRASES,
    NO_CITATION_SYSTEMS,
    SCORER_VERSION,
    NumberCandidate,
    citation_gold_page,
    citation_supported,
    extract_number_candidates,
    failure_tag,
    grounded_in_texts,
    hallucination_rate,
    is_abstained,
    is_manual,
    is_null_text,
    lenient_number_correct,
    matches_alternate,
    normalize_scale,
    normalize_scope,
    number_in_text,
    other_scope_values,
    scale_from_units_line,
    scope_conflict,
    score_answer,
    strict_candidate_focus,
    strict_number_correct,
    text_correct,
    unanswerable_answered_rate,
    wilson_interval,
)


def _candidate(number: float, scale: str = "none", percent: bool = False) -> NumberCandidate:
    return NumberCandidate(raw=str(number), number=number, scale=scale, percent=percent, source="answer")


# -- abstention --------------------------------------------------------------
def test_null_strings_and_refusal_phrases_count_as_abstention() -> None:
    assert is_null_text(None)
    assert is_null_text(" null ")
    assert is_null_text("NULL")
    assert not is_null_text("Customer deposits")
    assert is_abstained("null")
    assert is_abstained("The provided documents do not contain enough information to answer this.")
    assert is_abstained("I cannot answer from the context.")
    assert not is_abstained("Rs. 33,092,162 thousand (unconsolidated)")
    assert is_abstained("Rs. 33,092,162 thousand", abstained_flag=True)
    assert ABSTENTION_PHRASES


# -- number extraction -------------------------------------------------------
def test_extracts_commas_brackets_minus_en_dash_and_percent() -> None:
    candidates = extract_number_candidates(
        "Revenue was Rs. 33,092,162 thousand; the change was (2.34)% and the rate \u20137.39% (-1%)."
    )
    values = [(candidate.number, candidate.scale, candidate.percent) for candidate in candidates]
    assert (33_092_162.0, "thousands", False) in values
    assert (-2.34, "percent", True) in values
    assert (-7.39, "percent", True) in values
    assert (-1.0, "percent", True) in values


def test_scale_attaches_to_the_nearest_preceding_number() -> None:
    candidates = extract_number_candidates("3.0% in FY25, then 5 million and 2 bn in 2026")
    pairs = [(candidate.number, candidate.scale) for candidate in candidates]
    assert (3.0, "percent") in pairs
    assert (5.0, "millions") in pairs
    assert (2.0, "billions") in pairs


def test_indian_comma_grouping_is_one_number() -> None:
    candidates = extract_number_candidates("Rs. 1,00,000,000 thousand and (10,32,456,000)")
    assert [candidate.number for candidate in candidates[:2]] == [100_000_000.0, -1_032_456_000.0]
    assert candidates[0].scale == "thousands"


def test_scale_words_include_apostrophe_000_and_abbreviations() -> None:
    assert normalize_scale("'000") == "thousands"
    assert normalize_scale("mn") == "millions"
    assert normalize_scale("bn") == "billions"
    assert scale_from_units_line("Rupees in '000 (Consolidated)") == "thousands"
    assert scale_from_units_line("Rs. million") == "millions"
    assert scale_from_units_line("no scale printed") is None
    candidates = extract_number_candidates("Rs. 1,234 '000; 5 mn; 6 bn; 7 k")
    pairs = [(candidate.number, candidate.scale) for candidate in candidates]
    assert (1234.0, "thousands") in pairs
    assert (5.0, "millions") in pairs
    assert (6.0, "billions") in pairs
    assert (7.0, "thousands") in pairs


def test_value_field_is_an_extra_candidate_but_null_is_not() -> None:
    candidates = extract_number_candidates("about 3%", "3.0")
    assert {candidate.number for candidate in candidates} == {3.0}
    assert any(candidate.source == "answer" for candidate in candidates)
    candidates = extract_number_candidates("about 3%", "4.5")
    assert {candidate.number for candidate in candidates} == {3.0, 4.5}
    assert "value" in {candidate.source for candidate in candidates}
    assert not extract_number_candidates("null", "null")
    assert not extract_number_candidates(None, None)


# -- lenient and strict number correctness ---------------------------------
def test_lenient_accepts_any_power_of_1000_shift() -> None:
    row = {"gold_value": 125_118_917, "scale": "thousands", "tolerance_rel": 0.005}
    assert lenient_number_correct([_candidate(125_118_917)], row)
    assert lenient_number_correct([_candidate(125_118.917, "millions")], row)
    assert lenient_number_correct([_candidate(125.118917, "billions")], row)
    assert not lenient_number_correct([_candidate(999)], row)


def test_lenient_accepts_scale_from_the_answer_sentence() -> None:
    candidates = extract_number_candidates("Rs. 33,092,162 thousand (unconsolidated)")
    row = {"gold_value": 33_092_162, "scale": "thousands", "tolerance_rel": 0.005}
    assert lenient_number_correct(candidates, row)


def test_strict_uses_stated_scale_then_units_line() -> None:
    row = {"gold_value": 125_118_917, "scale": "thousands", "tolerance_rel": 0.005}
    assert strict_number_correct([_candidate(125_118.917, "millions")], row)
    # An explicit scale always wins over the units line; an unstated scale does not.
    assert strict_number_correct([_candidate(125_118.917, "millions")], row, ["Rupees in million"])
    assert not strict_number_correct([_candidate(125_118.917)], row, ["Rupees in '000"])
    stated = [_candidate(125_118_917, "thousands")]
    assert strict_number_correct(stated, row)
    unstated = [_candidate(125_118_917)]
    assert not strict_number_correct(unstated, row)
    assert strict_number_correct(unstated, row, ["Rupees in '000 (Consolidated)"])


def test_strict_derived_uses_gold_value_with_tolerance_abs() -> None:
    row = {
        "qtype": "derived",
        "gold_value": -2.34,
        "tolerance_abs": 0.1,
        "tolerance_rel": 0.005,
    }
    assert strict_number_correct([_candidate(-2.34)], row)
    assert strict_number_correct([_candidate(-2.3)], row)
    assert not strict_number_correct([_candidate(2.34)], row)
    assert not strict_number_correct([_candidate(-2340.0, "thousands")], row)


def test_percent_gold_matches_percent_candidate() -> None:
    row = {"gold_value": 3, "scale": "percent", "tolerance_rel": 0.005}
    candidates = extract_number_candidates("Real GDP grew by 3.0% in FY25")
    assert lenient_number_correct(candidates, row)
    assert strict_number_correct(candidates, row)


# -- text rubric -------------------------------------------------------------
def test_text_rows_require_all_groups_and_no_banned_phrase() -> None:
    row = {
        "answers": ["Customer deposits"],
        "must_include": [["deposits"]],
        "must_not_include": ["not able", "unable"],
    }
    assert text_correct("The largest liability was Customer deposits.", row)
    assert not text_correct("The largest liability was other borrowings.", row)
    assert not text_correct("Customer deposits were not able to be identified.", row)
    assert text_correct("Customer deposits", {"answers": ["Customer deposits"]})
    assert not text_correct("Customer deposits", {"answers": ["Borrowings"]})


def test_manual_rows_are_flagged() -> None:
    assert is_manual({"grading": "manual"})
    assert not is_manual({"grading": "auto"})
    assert not is_manual({})


# -- citations ---------------------------------------------------------------
def test_citation_gold_page_and_supported_text() -> None:
    row = {"doc_id": "sec_10k_b", "gold_pages_pdf": [98], "must_include": [["deposits"]]}
    citations = [{"doc_id": "sec_10k_b", "page": 98}]
    page_texts = {("sec_10k_b", 98): "Customer deposits were the largest liability."}
    assert citation_gold_page(citations, row)
    assert not citation_gold_page([{"doc_id": "sec_10k_b", "page": 97}], row)
    assert citation_supported(citations, page_texts, "Customer deposits", [], row)
    assert not citation_supported(citations, {}, "Customer deposits", [], row)

    number_row = {"doc_id": "bank_ar_2025", "gold_pages_pdf": [461]}
    number_citations = [{"doc_id": "bank_ar_2025", "page": 461}]
    number_pages = {("bank_ar_2025", 461): "Profit before taxation Rs. 125,118,917 thousand"}
    matched = extract_number_candidates("Rs. 125,118,917 thousand")
    assert citation_supported(number_citations, number_pages, "", matched, number_row)


def test_no_context_systems_have_citations_n_a() -> None:
    assert {"llm_alone", "llm_alone_forced"} == NO_CITATION_SYSTEMS
    row = {"id": "bank-001", "doc_id": "bank_ar_2025", "gold_pages_pdf": [461], "gold_value": 125_118_917}
    answer = {"answer_text": "125,118,917 thousand", "value": None, "abstained": False, "parse_ok": True, "citations": []}
    scored = score_answer(row, answer, system="llm_alone", page_texts={("bank_ar_2025", 461): "125,118,917"})
    assert scored["gold_page_ok"] is None
    assert scored["supported_ok"] is None
    assert not scored["citation_applicable"]


# -- hallucination and failure tags -----------------------------------------
def test_hallucination_rates_use_all_questions_and_unanswerable_denominator() -> None:
    records = [
        {"abstained": False, "correct": False, "unanswerable": False},
        {"abstained": True, "correct": False, "unanswerable": False},
        {"abstained": False, "correct": True, "unanswerable": False},
        {"abstained": False, "correct": False, "unanswerable": True},
    ]
    assert hallucination_rate(records)["rate"] == 0.5
    assert unanswerable_answered_rate(records)["rate"] == 1.0
    assert unanswerable_answered_rate(records[:3])["n"] == 0


def test_failure_tag_precedence() -> None:
    row = {"id": "bank-001", "gold_value": 125_118_917, "scale": "thousands", "doc_id": "bank_ar_2025"}
    common = {
        "correct": False,
        "abstained_answer": False,
        "parse_ok": True,
        "lenient_ok": False,
        "strict_ok": False,
        "evidence_in_retrieved": True,
        "candidates": [],
        "answer_text": "999",
    }
    assert failure_tag(row, **{**common, "parse_ok": False}) == "invalid_json"
    assert failure_tag(row, **{**common, "abstained_answer": True}) == "over_abstention"
    assert failure_tag(row, **{**common, "lenient_ok": True, "strict_ok": False}) == "scale_error"
    assert failure_tag(row, **{**common, "evidence_in_retrieved": False}) == "retrieval_miss"
    assert failure_tag(row, **common) == "wrong_value"
    assert failure_tag(row, **{**common, "correct": True}) == ""


def test_wrong_scope_uses_explicit_alternate_only() -> None:
    row = {
        "gold_value": 100,
        "agent_alt": ["250"],
        "notes": "agent_alt: 250 (standalone)",
    }
    assert other_scope_values(row) == ["250", "250 (standalone)"]
    candidates = [candidate for candidate in extract_number_candidates("250") if candidate.number == 250.0]
    assert matches_alternate("250", candidates, row)
    row = {"gold_value": 100, "notes": "no alternative listed"}
    assert not other_scope_values(row)
    assert not matches_alternate("250", candidates, row)


# -- grounding, CI and end-to-end -------------------------------------------
def test_number_in_text_and_grounded_in_texts_accept_printed_forms() -> None:
    assert number_in_text("Rs. 125,118,917 thousand", 125_118_917)
    assert number_in_text("125118917", 125_118_917)
    candidates = extract_number_candidates("Rs. 125,118,917 thousand")
    assert grounded_in_texts(candidates, ["profit before taxation 125118917"])
    assert not grounded_in_texts(candidates, ["no figure here"])


def test_wilson_interval_is_bounded_and_widens_for_small_n() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)
    low, high = wilson_interval(5, 10)
    assert 0.0 < low < 0.5 < high < 1.0
    small_low, small_high = wilson_interval(1, 2)
    assert small_low < low and small_high > high


def test_score_answer_combines_number_text_citation_and_hallucination_fields() -> None:
    row = {
        "id": "bank-001",
        "doc_id": "bank_ar_2025",
        "question": "Profit before taxation?",
        "qtype": "lookup",
        "gold_value": 125_118_917,
        "scale": "thousands",
        "tolerance_rel": 0.005,
        "gold_pages_pdf": [461],
    }
    answer = {
        "answer_text": "Rs. 125,118,917 thousand (consolidated)",
        "value": None,
        "abstained": False,
        "parse_ok": True,
        "citations": [{"doc_id": "bank_ar_2025", "page": 461}],
    }
    scored = score_answer(
        row,
        answer,
        system="improved",
        page_texts={("bank_ar_2025", 461): "Rs. 125,118,917 thousand"},
        retrieved_texts=["PROFIT BEFORE TAXATION 125,118,917"],
        units_lines=["Rupees in '000 (Consolidated)"],
    )
    assert scored["correct"] is True
    assert scored["lenient_ok"] is True
    assert scored["strict_ok"] is True
    assert scored["gold_page_ok"] is True
    assert scored["supported_ok"] is True
    assert scored["grounded"] is True
    assert scored["failure_tag"] == ""

    abstained = score_answer(
        row,
        {**answer, "answer_text": "null", "abstained": True, "citations": []},
        system="basic",
    )
    assert abstained["correct"] is False
    assert abstained["failure_tag"] == "over_abstention"
    assert abstained["gold_page_ok"] is None


def test_score_answer_excludes_manual_rows_from_correctness() -> None:
    row = {"id": "fb-amd-01279", "grading": "manual", "rubric": "judge the explanation"}
    answer = {"answer_text": "A long explanation", "parse_ok": True, "abstained": False}
    scored = score_answer(row, answer, system="improved")
    assert scored["correct"] is None
    assert scored["manual"] is True
    assert scored["failure_tag"] == ""


@pytest.mark.parametrize("phrase", ABSTENTION_PHRASES)
def test_all_abstention_phrases_are_recognised(phrase: str) -> None:
    assert is_abstained(phrase)


# -- Stage 7b scorer audit ---------------------------------------------------
def test_audit_gold_number_embedded_in_larger_number_fails() -> None:
    row = {"gold_value": 45, "scale": "units", "tolerance_rel": 0.005}
    text = "The reported total was 1,450."
    candidates = extract_number_candidates(text)
    assert [candidate.number for candidate in candidates] == [1450.0]
    assert not lenient_number_correct(candidates, row)
    assert not strict_number_correct(candidates, row, answer_text=text)
    assert not number_in_text(text, 45)


def test_audit_multiple_numbers_strict_uses_first_or_metric_adjacent() -> None:
    row = {
        "gold_value": 45,
        "scale": "units",
        "tolerance_rel": 0.005,
        "question": "What was net revenue for FY2025?",
        "evidence": "net revenue",
    }
    buried = "In FY2025, depreciation was 1,450; other income was 45 and net revenue was 9,900."
    candidates = extract_number_candidates(buried)
    focused, reason = strict_candidate_focus(candidates, buried, row)
    assert [item.number for item in focused] == [1450.0, 9900.0]
    assert "net revenue" in reason
    assert lenient_number_correct(candidates, row) is True
    assert strict_number_correct(candidates, row, answer_text=buried) is False

    first = "45 was the result; cost of sales was 1,450."
    first_candidates = extract_number_candidates(first)
    assert lenient_number_correct(first_candidates, row) is True
    assert strict_number_correct(first_candidates, row, answer_text=first) is True


def test_audit_percentage_points_and_negative_forms() -> None:
    percent_row = {"gold_value": 9.4, "scale": "percent", "tolerance_rel": 0.005}
    percent_text = "Margin was 9.4%"
    assert strict_number_correct(
        extract_number_candidates(percent_text), percent_row, answer_text=percent_text
    )

    points_row = {
        "qtype": "derived",
        "gold_value": 9.4,
        "tolerance_abs": 0.1,
        "tolerance_rel": 0.005,
    }
    points_text = "The change was 9.4 percentage points."
    assert strict_number_correct(
        extract_number_candidates(points_text), points_row, answer_text=points_text
    )

    negative_row = {
        "qtype": "derived",
        "gold_value": -2.34,
        "tolerance_abs": 0.1,
        "tolerance_rel": 0.005,
    }
    for text in ("(2.34)%", "-2.34%", "\u20132.34%"):
        candidates = extract_number_candidates(text)
        assert candidates[0].number == -2.34
        assert lenient_number_correct(candidates, negative_row) is True
        assert strict_number_correct(candidates, negative_row, answer_text=text) is True


def test_audit_33092162_thousand_scale_cases() -> None:
    row = {
        "gold_value": 33_092_162,
        "scale": "thousands",
        "tolerance_rel": 0.005,
        "question": "What was net revenue for FY2025?",
    }
    stated = "PKR 33,092,162 thousand"
    assert strict_number_correct(extract_number_candidates(stated), row, answer_text=stated)

    bare = "PKR 33,092,162"
    bare_candidates = extract_number_candidates(bare)
    assert lenient_number_correct(bare_candidates, row) is True
    assert strict_number_correct(bare_candidates, row, answer_text=bare) is False

    scaled = "PKR 33.09 billion"
    assert strict_number_correct(extract_number_candidates(scaled), row, answer_text=scaled)


def test_audit_text_rubric_ignores_question_echo() -> None:
    row = {
        "question": "What was the largest liability in American Express's Balance Sheet in 2022?",
        "answers": ["Customer deposits"],
        "must_include": [["deposits"]],
    }
    echo = "American Express's Balance Sheet in 2022"
    assert text_correct(echo, row) is False
    assert text_correct("American Express's largest liability was customer deposits.", row) is True
    scored = score_answer(
        row,
        {"answer_text": echo, "abstained": False, "parse_ok": True},
        system="improved",
    )
    assert scored["correct"] is False
    assert scored["text_ok"] is False


def test_audit_abstention_phrase_overrides_false_flag() -> None:
    row = {"id": "answerable", "gold_value": 100, "scale": "units", "tolerance_rel": 0.005}
    text = "The context does not contain enough information."
    scored = score_answer(
        row,
        {"answer_text": text, "abstained": False, "parse_ok": True},
        system="improved",
    )
    assert scored["abstained"] is True
    assert scored["correct"] is False
    assert scored["failure_tag"] == "over_abstention"

    unanswerable = {**row, "id": "unanswerable", "qtype": "unanswerable"}
    u_scored = score_answer(
        unanswerable,
        {"answer_text": text, "abstained": False, "parse_ok": True},
        system="improved",
    )
    assert u_scored["abstained"] is True
    assert u_scored["correct"] is True


# -- Stage 7c scorer fixes ---------------------------------------------------
@pytest.mark.parametrize(
    "fragment",
    [
        "(source: 2 sec_10k_b p.98)",
        "p.98",
        "pp. 98-101",
        "[98]",
        "[1, 2]",
        "block 98",
        "sources: 2, 98",
    ],
)
def test_stage7c_source_fragments_are_not_numbers(fragment: str) -> None:
    candidates = extract_number_candidates(f"Total liabilities: $203,643 million {fragment}")
    assert [(item.number, item.scale) for item in candidates] == [(203_643.0, "millions")]


def test_stage7c_llm_alone_wrong_is_closed_book_wrong() -> None:
    row = {"id": "q", "gold_value": 100, "scale": "units", "tolerance_rel": 0.005}
    answer = {
        "answer_text": "Rs. 999",
        "value": "999",
        "abstained": False,
        "parse_ok": True,
        "retrieved_texts": [],
        "citations": [],
    }
    scored = score_answer(row, answer, system="llm_alone")
    assert scored["correct"] is False
    assert scored["evidence_in_retrieved"] is False
    assert scored["failure_tag"] == "closed_book_wrong"

    basic = score_answer(row, answer, system="basic")
    assert basic["failure_tag"] == "retrieval_miss"


def test_stage7c_wrong_text_row_tag() -> None:
    row = {
        "id": "text-q",
        "question": "What was the largest liability in American Express's balance sheet?",
        "answers": ["Customer deposits"],
        "must_include": [["deposits"]],
    }
    answer = {"answer_text": "Long-term debt", "abstained": False, "parse_ok": True}
    scored = score_answer(row, answer, system="improved")
    assert scored["lenient_ok"] is None
    assert scored["correct"] is False
    assert scored["failure_tag"] == "wrong_text"


def test_stage7c_scope_conflict_is_diagnostic_only() -> None:
    assert normalize_scope("unconsolidated") == "standalone"
    assert normalize_scope("na") == "na"
    assert scope_conflict("Rs. 100 thousand (unconsolidated)", {"scope": "consolidated"})
    assert scope_conflict("Rs. 100 thousand (consolidated)", {"scope": "standalone"})
    assert not scope_conflict("Rs. 100 thousand (consolidated)", {"scope": "consolidated"})
    assert not scope_conflict("Rs. 100 thousand", {"scope": "consolidated"})
    assert not scope_conflict("Rs. 100 thousand (consolidated)", {"scope": "na"})

    row = {
        "id": "q",
        "scope": "consolidated",
        "gold_value": 100,
        "scale": "thousands",
        "tolerance_rel": 0.005,
    }
    scored = score_answer(
        row,
        {
            "answer_text": "Rs. 100 thousand (unconsolidated)",
            "abstained": False,
            "parse_ok": True,
        },
        system="improved",
    )
    assert scored["scope_conflict"] is True
    assert scored["correct"] is True


def test_stage7c_scope_conflict_does_not_override_wrong_number() -> None:
    row = {
        "id": "q",
        "scope": "consolidated",
        "gold_value": 100,
        "scale": "thousands",
        "tolerance_rel": 0.005,
    }
    scored = score_answer(
        row,
        {
            "answer_text": "Rs. 999 thousand (unconsolidated)",
            "abstained": False,
            "parse_ok": True,
        },
        system="improved",
    )
    assert scored["scope_conflict"] is True
    assert scored["correct"] is False
    assert scored["failure_tag"] == "retrieval_miss"


# -- Stage 7h scorer v2 -------------------------------------------------------
def test_stage7h_parenthesised_restatement_is_positive() -> None:
    assert [item.number for item in extract_number_candidates("Five (5) meetings")] == [5.0]
    assert [item.number for item in extract_number_candidates("5 (5) meetings")] == [5.0]
    # Accounting negatives outside a restatement stay negative.
    assert extract_number_candidates("(5) meetings")[0].number == -5.0
    assert extract_number_candidates("decrease of (5) million")[0].number == -5.0


def test_stage7h_question_echo_keeps_decimal_tokens() -> None:
    row = {
        "question": "How much has the effective tax rate changed between FY2021 and FY2022?",
        "answers": [
            "The effective tax rate has dropped from 24.6% in FY2021 to 21.6% in FY2022."
        ],
        "must_include": [["24.6"], ["21.6"]],
    }
    assert text_correct("21.6 % to 24.6 %", row) is True


def test_stage7h_explicit_currency_does_not_inherit_block_scale() -> None:
    row = {"gold_value": 400, "scale": "units", "tolerance_rel": 0.005, "unit": "Rs."}
    text = "Rs. 400.00"
    assert strict_number_correct(
        extract_number_candidates(text), row, ["in millions"], answer_text=text
    )
    # An unstated scale without a currency marker still uses the units line.
    plain = "400.00"
    assert not strict_number_correct(
        extract_number_candidates(plain), row, ["in millions"], answer_text=plain
    )


def test_stage7h_scores_carry_scorer_version() -> None:
    row = {"id": "q", "gold_value": 1, "scale": "units", "tolerance_rel": 0.005}
    scored = score_answer(
        row, {"answer_text": "1", "abstained": False, "parse_ok": True}, system="basic"
    )
    assert SCORER_VERSION == "v2"
    assert scored["scorer_version"] == "v2"
