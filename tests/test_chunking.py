from __future__ import annotations

import pytest

from finrag.chunking.chunker import (
    chunk_pages,
    chunk_text,
    estimate_tokens,
    normalize_text,
    repeated_line_keys,
    split_sentences,
    strip_repeated_lines,
)

CONFIG = {"target_tokens": 40, "max_tokens": 50, "overlap_tokens": 10}


def test_estimate_tokens_is_ceil_chars_over_four() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("   ") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_tokens("a" * 400) == 100


def test_normalize_text_keeps_paragraphs_and_trims_space() -> None:
    raw = "  Heading   with\tspaces \r\n\r\n Body line  \n"
    assert normalize_text(raw) == "Heading with spaces\n\nBody line"


def test_split_sentences_never_returns_empties() -> None:
    text = "First sentence. Second one! Third?  "
    assert split_sentences(text) == ["First sentence.", "Second one!", "Third?"]


def test_split_sentences_keeps_abbreviations_and_decimals_together() -> None:
    text = "Profit was Rs. 50.1 billion. The bank Ltd. reported growth."
    assert split_sentences(text) == [
        "Profit was Rs. 50.1 billion.",
        "The bank Ltd. reported growth.",
    ]


def test_chunk_text_respects_max_tokens_and_is_deterministic() -> None:
    text = " ".join(
        f"This is sentence number {i} with some numbers 1,234 and words." for i in range(60)
    )
    chunks = chunk_text(text, **CONFIG)
    assert len(chunks) > 1
    assert chunks == chunk_text(text, **CONFIG)
    assert all(estimate_tokens(chunk) <= CONFIG["max_tokens"] for chunk in chunks)


def test_chunk_text_hard_splits_overlong_sentences() -> None:
    text = "word " * 500  # no sentence punctuation at all
    chunks = chunk_text(text, target_tokens=50, max_tokens=60, overlap_tokens=10)
    assert chunks
    assert all(estimate_tokens(chunk) <= 60 for chunk in chunks)


def test_chunk_overlap_repeats_tail_sentences() -> None:
    text = (
        "Alpha sentence is here. Beta sentence is here. Gamma sentence is here. "
        "Delta sentence is here. Epsilon sentence is here."
    )
    chunks = chunk_text(text, target_tokens=20, max_tokens=24, overlap_tokens=6)
    assert len(chunks) >= 2
    first_tail = chunks[0].split(".")[-2].strip()
    assert first_tail in chunks[1]


def test_chunk_text_rejects_bad_sizes() -> None:
    with pytest.raises(ValueError):
        chunk_text("text", target_tokens=0, max_tokens=10, overlap_tokens=0)
    with pytest.raises(ValueError):
        chunk_text("text", target_tokens=10, max_tokens=5, overlap_tokens=0)
    with pytest.raises(ValueError):
        chunk_text("text", target_tokens=10, max_tokens=20, overlap_tokens=10)


def test_chunk_pages_produces_stable_ids_and_page_numbers() -> None:
    pages = [
        {"page": 1, "text": "Page one has a sentence. " * 8},
        {"page": 2, "text": "Page two has another sentence. " * 8},
    ]
    chunks = chunk_pages("doc_a", pages, **CONFIG, min_chunk_chars=0)
    assert chunks == chunk_pages("doc_a", pages, **CONFIG, min_chunk_chars=0)
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert all(chunk.chunk_id.startswith(f"doc_a:p{chunk.page:04d}:c") for chunk in chunks)
    assert all(chunk.n_tokens == estimate_tokens(chunk.text) for chunk in chunks)


def test_chunk_pages_drops_short_fragments() -> None:
    pages = [{"page": 1, "text": "Tiny."}, {"page": 2, "text": "Long enough sentence here. " * 10}]
    chunks = chunk_pages("doc_b", pages, **CONFIG, min_chunk_chars=80)
    assert all(len(chunk.text) >= 80 for chunk in chunks)


def test_repeated_headers_are_detected_and_removed() -> None:
    pages = [
        f"Annual Report 2025\nPage {i} content about finance and results." for i in range(1, 5)
    ]
    keys = repeated_line_keys(pages)
    assert "annual report 2025" in keys
    cleaned = strip_repeated_lines(pages[0], keys)
    assert cleaned.startswith("Page 1 content")
