from __future__ import annotations

import pytest

from finrag.eval.metrics import (
    abstained,
    citation_coverage,
    exact_match,
    hit_at_k,
    mean,
    mrr,
    must_include_match,
    must_not_include_match,
    normalize_answer,
    numbers,
    numeric_match,
    phrase_matches,
    recall_at_k,
    token_f1,
    tokens,
)


def test_normalize_answer_strips_punctuation_articles_and_case() -> None:
    assert normalize_answer("The  Net Profit, was Rs. 1,234!") == "net profit was rs 1234"
    assert normalize_answer("  ") == ""


def test_exact_match_accepts_any_gold_variant() -> None:
    assert exact_match("Rs. 1,234", ["1,234", "Rs 1234"]) == 1.0
    assert exact_match("1,235", ["1,234"]) == 0.0


def test_token_f1_partial_credit() -> None:
    assert token_f1("net profit after tax", ["net profit after tax"]) == 1.0
    assert token_f1("net profit", ["net profit after tax"]) == pytest.approx(2 / 3)
    assert token_f1("", ["anything"]) == 0.0


def test_tokens_normalise_case_numbers_and_dotted_acronyms() -> None:
    assert tokens("Data Center") == ["data", "center"]
    assert tokens("U.S. and the U.S") == ["u.s", "and", "the", "u.s"]
    assert tokens("16%, 16 percent and 24.6%") == ["16", "16", "and", "24.6"]
    assert tokens("semi-custom SoC") == ["semi-custom", "soc"]


def test_phrase_matches_is_case_insensitive_with_word_boundaries() -> None:
    assert phrase_matches("Data Center", "the DATA center segment")
    assert phrase_matches("16%", "accounted for 16 percent of revenue")
    assert phrase_matches("semi-custom", "higher Semi-Custom product sales")
    assert not phrase_matches("server", "servers and chipsets")
    assert not phrase_matches("16", "160 customers")
    assert not phrase_matches("", "anything")


def test_must_include_match_requires_every_item_and_any_of_within_groups() -> None:
    text = "Yes, one customer accounted for 16% of consolidated net revenue"
    assert must_include_match(text, [["yes"], ["16%", "16 percent"]]) == 1.0
    assert must_include_match(text, ["yes", "customer"]) == 1.0
    assert must_include_match(text, [["yes"], ["99%", "no percent"]]) == 0.0
    assert must_include_match(text, []) == 1.0
    assert must_include_match(text, None) == 1.0


def test_must_include_surplus_rejects_deficit() -> None:
    assert must_include_match("A deficit of 2,113 million", [["surplus"]]) == 0.0
    assert must_include_match("A surplus of 2,113 million", [["surplus"]]) == 1.0


def test_must_include_match_supports_the_financebench_geography_groups() -> None:
    text = "United States, EMEA, APAC, and LACC"
    groups = [
        ["United States", "U.S."],
        ["EMEA"],
        ["APAC", "Asia Pacific"],
        ["LACC", "Latin America"],
    ]
    assert must_include_match(text, groups) == 1.0
    assert must_include_match("U.S., EMEA, Asia Pacific and Latin America", groups) == 1.0
    assert must_include_match("United States, EMEA, APAC only", groups) == 0.0


def test_must_not_include_match_rejects_banned_phrases() -> None:
    assert must_not_include_match("Yes", ["not able", "unable"]) == 1.0
    assert must_not_include_match("Not able to retain members", ["not able", "unable"]) == 0.0
    assert must_not_include_match("They were unable", ["not able", "unable"]) == 0.0
    assert must_not_include_match("Yes", []) == 1.0


def test_numbers_and_numeric_match_use_abs_then_rel_tolerance() -> None:
    assert numbers("Ratio 1.57 and 24.6% and 160") == [1.57, 24.6, 160.0]
    assert numeric_match("The quick ratio is 1.57", 1.57, tolerance_abs=0.01) == 1.0
    assert numeric_match("The quick ratio is 1.58", 1.57, tolerance_abs=0.01) == 1.0
    assert numeric_match("The quick ratio is 1.59", 1.57, tolerance_abs=0.01) == 0.0
    assert numeric_match("Value 1.57", 1.57, tolerance_rel=0.005) == 1.0
    assert numeric_match("Value 140", 100, tolerance_rel=0.5) == 1.0
    assert numeric_match("No number here", 1.57, tolerance_abs=0.01) == 0.0


def test_numbers_parse_comma_grouped_values() -> None:
    assert numbers("US$ 2,113 million and 2.113 billion") == [2113.0, 2.113]


def test_numeric_match_converts_explicit_scales_to_gold_scale() -> None:
    assert numeric_match("2,113 million", 2113, scale="millions") == 1.0
    assert numeric_match("US$ 2.113 billion", 2113, scale="millions") == 1.0
    assert numeric_match("2.113 million", 2113, scale="millions") == 0.0
    assert numeric_match("24.6%", 24.6, scale="percent") == 1.0


def test_numeric_match_accepts_bare_printed_thousands_forms() -> None:
    gold_2025 = 115_453_086
    gold_2024 = 118_420_045
    for printed, gold in (
        ("115,453,086", gold_2025),
        ("115,453 million", gold_2025),
        ("115.45 billion", gold_2025),
        ("118,420,045", gold_2024),
        ("118,420 million", gold_2024),
        ("118.42 billion", gold_2024),
    ):
        assert numeric_match(printed, gold, scale="thousands", tolerance_rel=0.005) == 1.0, printed


def test_recall_hit_and_mrr() -> None:
    ranked = ["d3", "d1", "d2"]
    assert recall_at_k(ranked, ["d1", "d2"], 2) == 0.5
    assert recall_at_k(ranked, ["d1", "d2"], 3) == 1.0
    assert hit_at_k(ranked, ["d2"], 1) == 0.0
    assert hit_at_k(ranked, ["d2"], 3) == 1.0
    assert mrr(ranked, ["d1"]) == pytest.approx(0.5)
    assert mrr(ranked, ["missing"]) == 0.0


def test_metrics_handle_empty_inputs() -> None:
    assert recall_at_k([], ["d1"], 5) == 0.0
    assert recall_at_k(["d1"], [], 5) == 0.0
    assert hit_at_k(["d1"], ["d1"], 0) == 0.0
    assert mean([]) == 0.0
    assert citation_coverage("", []) == 0.0


def test_citation_coverage_counts_expected_doc_ids() -> None:
    answer = "Profit rose [sbp_aar_2025, p. 12]."
    assert citation_coverage(answer, ["sbp_aar_2025"]) == 1.0
    assert citation_coverage(answer, ["sbp_aar_2025", "bank_ar_2025"]) == 0.5


def test_abstention_detection() -> None:
    refusal = "The provided documents do not contain\n enough information to answer this."
    assert abstained(refusal) == 1.0
    assert abstained("Profit after taxation was Rs. 1,234 million.") == 0.0
    assert abstained("") == 0.0
