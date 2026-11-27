"""Fast tests for the pure Stage 4 helpers (no models, no network)."""

from __future__ import annotations

from finrag.chunking.audit import is_number_heavy, median, percentile
from finrag.chunking.table_aware import (
    _is_real_section,
    _is_running_header,
    _looks_like_statement_table,
    context_header,
    guess_scope,
    normalize_for_search,
    overlaps,
    pack_units,
    statement_title,
    table_body,
)
from finrag.chunking.tables import _plausible, guess_title, guess_units
from finrag.chunking.tokenizer import HeuristicTokenizer
from finrag.indexing.stage4 import basic_embedding_text, improved_metadata, text_hash
from finrag.ingest.sources import Source

SOURCE = Source(
    id="lucky_ar_2025",
    title="Lucky Cement Limited - Annual Report 2025",
    filename="lucky.pdf",
    status="ready",
    company="Lucky Cement",
    report_label="Annual Report 2025",
    period="FY ended June 30, 2025",
)

TOKENIZER = HeuristicTokenizer()


def test_normalize_for_search_ligatures_and_dashes() -> None:
    assert normalize_for_search("pro\ufb01t \ufb02ow") == "profit flow"
    assert normalize_for_search("\u2013450 and \u221212.5") == "-450 and -12.5"
    assert normalize_for_search("range \u2013 5") == "range \u2013 5"
    raw = "pro\ufb01t \u2013450"
    assert normalize_for_search(raw) != raw  # raw text is never mutated


def test_guess_scope_prefers_explicit_standalone() -> None:
    assert guess_scope("Unconsolidated Statement of Profit or Loss") == "unconsolidated"
    assert guess_scope("standalone financial statements") == "unconsolidated"
    assert guess_scope("Consolidated Statement of Operations") == "consolidated"
    assert guess_scope("Revenue by segment") == "unknown"


def test_context_header_uses_manifest_fields() -> None:
    assert context_header(SOURCE, 292, "Financial statements") == (
        "[Lucky Cement | Annual Report 2025 | FY ended June 30, 2025 | "
        "page 292 | Financial statements]"
    )


def test_running_header_and_junk_sections_are_dropped() -> None:
    assert _is_running_header("15 Annual Report 2025", SOURCE, 15)
    assert not _is_running_header("Sohni Dharti Remittance Account", SOURCE, 26)
    for junk in ("•", "iii", "A-8", "2025", "Annual Report 2025", "Note (Rupees in '000)"):
        assert not _is_real_section(junk, SOURCE, 15)
    assert _is_real_section("Notes to the Consolidated Financial Statements", SOURCE, 15)


def test_statement_table_detection_separates_real_statements() -> None:
    real = [
        ["Mark-up earned", "Rs. Mln", "122,737", "449,629"],
        ["Mark-up expensed", "Rs. Mln", "61,221", "82,667"],
        ["Total assets", "Rs. Mln", "1,190,084", "1,168,508"],
    ]
    incidental = [
        ["S. No", "Key Audit Matter", "Page No."],
        ["6", "Analysis of the Financial Information", "95-99"],
        ["6.01", "Credit loss allowance against advances", "358-363"],
    ]
    assert _looks_like_statement_table(real)
    assert not _looks_like_statement_table(incidental)


def test_statement_title_handles_line_break() -> None:
    page = "Consolidated Statement of\nProfit or Loss\nFor the year ended June 30, 2025"
    assert statement_title(page, "weak cached title").startswith("Consolidated Statement")
    assert statement_title("Revenue by segment", "weak cached title") == "weak cached title"


def test_table_body_splits_header_and_rows() -> None:
    title, units, header, rows = table_body(
        {"title": "P&L", "units": "Rupees in thousand", "rows": [["Item", "2025"], ["Sales", "100"]]}
    )
    assert (title, units, header, rows) == ("P&L", "Rupees in thousand", "Item | 2025", ["Sales | 100"])


def test_pack_units_repeats_prefix_and_respects_total_budget() -> None:
    prefix = "[header]"
    parts = pack_units(
        [f"row {i} " + "x" * 30 for i in range(20)],
        prefix,
        TOKENIZER,
        target=16,
        limit=20,
        overlap=2,
    )
    assert len(parts) > 1
    assert all(TOKENIZER.count(f"{prefix}\n{part}") <= 20 for part in parts)
    assert "row 0" in parts[0]
    assert "row 19" in parts[-1]


def test_bbox_overlap_ignores_touching_edges() -> None:
    assert overlaps((0, 0, 10, 10), (5, 5, 15, 15))
    assert not overlaps((0, 0, 10, 10), (10, 0, 20, 10))


def test_table_guards_and_units() -> None:
    assert not _plausible((("100", "200"), ("300", "400")))  # numeric-only chart
    assert _plausible((("Item", "2025"), ("Sales", "100")))
    assert guess_units("(PKR in '000') revenue") == "Rupees in thousand"
    assert guess_units("USD in millions") == "USD in millions"
    assert guess_units("no units here") == ""
    assert guess_title("Consolidated Statement of Profit or Loss\nFor 2025", "") == (
        "Consolidated Statement Of Profit Or Loss"
    )


def test_percentiles_and_number_heavy() -> None:
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert median([1, 2, 3]) == 2
    assert is_number_heavy("1,234,567" * 3)
    assert not is_number_heavy("Revenue grew by 9 percent")


def test_stage4_helpers_are_deterministic() -> None:
    chunk = {"doc_id": "x", "page": 3, "text": "Sales 100", "n_tokens": 3}
    assert basic_embedding_text(chunk) == "x (page 3): Sales 100"
    assert text_hash("m", "text") == text_hash("m", "text")
    assert text_hash("m", "text") != text_hash("other", "text")
    improved = {
        **chunk,
        "chunk_type": "table",
        "units": "Rupees in thousand",
        "scope": "consolidated",
        "section": "P&L",
    }
    assert improved_metadata(improved)["scope"] == "consolidated"
