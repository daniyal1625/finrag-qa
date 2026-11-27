from __future__ import annotations

from finrag.ui.safety import (
    POOR_TEXT_THRESHOLD,
    UNSUPPORTED_FIGURE_WARNING,
    build_document_vocabulary,
    is_poor_page,
    page_text_quality,
    unsupported_figure_warning,
)


def test_number_present_in_chunk_does_not_warn() -> None:
    assert unsupported_figure_warning(
        "Revenue was 100 million.", ["Revenue was 100 million in FY25."]
    ) is False
    assert unsupported_figure_warning(
        "Revenue was Rs. 1 billion.", ["Revenue was 1,000 million."]
    ) is False


def test_absent_number_warns() -> None:
    assert unsupported_figure_warning(
        "Revenue was 999 million.", ["Revenue was 100 million in FY25."]
    ) is True


def test_percentages_and_years_use_the_same_grounding_check() -> None:
    block = ["Real GDP grew by 3.0 percent in FY25."]
    assert unsupported_figure_warning("Growth was 3.0% in FY25.", block) is False
    assert unsupported_figure_warning("Growth was 9.9% in FY25.", block) is True
    year_block = ["FY ended June 30, 2025."]
    assert unsupported_figure_warning("The year was 2025.", year_block) is False
    assert unsupported_figure_warning("The year was 2027.", year_block) is True


def test_abstained_answer_never_warns() -> None:
    assert (
        unsupported_figure_warning(
            "The provided documents do not contain enough information to answer this. 999",
            [],
            abstained=True,
        )
        is False
    )
    assert UNSUPPORTED_FIGURE_WARNING == (
        "This figure was not found in the retrieved pages. Treat it as unverified."
    )


def test_quality_score_separates_garbled_and_clean_text() -> None:
    corpus = [
        "Annual report revenue profit margin cash flow.",
        "Annual report revenue profit margin cash flow grows.",
        "Annual report revenue profit margin cash flow statement.",
    ]
    vocabulary = build_document_vocabulary(corpus)
    clean = "Annual report revenue profit margin cash flow."
    garbled = "Approxinuting I Savings WDP Ax B Wtstimated Iniomul m3"
    assert page_text_quality(clean, vocabulary) == 1.0
    assert page_text_quality(garbled, vocabulary) == 0.0
    assert is_poor_page(garbled, vocabulary) is True
    assert is_poor_page(clean, vocabulary) is False
    assert page_text_quality("", vocabulary) == 0.0
    assert 0.0 < POOR_TEXT_THRESHOLD < 1.0
