from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from finrag.eval.gold_entry import (
    ENTRY_COLUMNS,
    GOLD_COLUMNS,
    check_row,
    check_rows,
    computable_formula,
    is_filled,
    number_on_pages,
    number_variants,
    parse_must_include,
    parse_operands,
    parse_pages,
    read_gold_csv,
    recompute,
    template_rows,
    to_number,
    update_questions_yaml,
    write_template_csv,
)
from finrag.ingest.parse import extract_pages, read_pages, write_pages


def synthetic_pages(tmp_path: Path) -> list[dict]:
    """A tiny 3-page PDF: text, image-only, text (no network, no model)."""
    import pymupdf

    pdf = tmp_path / "synthetic.pdf"
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_text((72, 72), "Revenue was 1,234.5 million in FY2025.")
    page.insert_text((72, 96), "A deferred balance of (1,234) was recorded.")
    page.insert_text((72, 120), "Yes, Data Center sales rose 16 percent.")
    page.insert_text((72, 144), "GDP growth was 2.5 in FY2025 and 1.5 in FY2024.")
    document.new_page()  # deliberately blank: image-only page 2
    last = document.new_page(width=612, height=792)
    last.insert_text((72, 72), "Scaled reserves were 1.2 billion in FY2025.")
    document.save(pdf)
    document.close()

    records = extract_pages(pdf, "synthetic_doc", fallback_to_pdfplumber=False)
    out = tmp_path / "synthetic.pages.jsonl"
    write_pages(records, out)
    return read_pages(out)


def questions() -> list[dict]:
    return [
        {
            "id": "bank-001",
            "doc_id": "synthetic_doc",
            "qtype": "lookup",
            "category": "bank",
            "question": "What was revenue?",
            "answer_type": "number",
            "tolerance_rel": 0.005,
        },
        {
            "id": "bank-002",
            "doc_id": "synthetic_doc",
            "qtype": "derived",
            "category": "bank",
            "question": "How much did GDP growth change?",
            "answer_type": "number",
            "formula": "FY2025 GDP growth minus FY2024 GDP growth",
            "tolerance_abs": 0.1,
        },
        {
            "id": "bank-003",
            "doc_id": "synthetic_doc",
            "qtype": "text",
            "category": "bank",
            "question": "Which segment grew?",
            "answer_type": "text",
        },
    ]


def text_of(pages: list[dict], number: int) -> str:
    return str(pages[number - 1]["text"])


def test_template_rows_select_the_right_questions_and_leave_entry_cells_blank() -> None:
    rows = template_rows(
        [
            {"id": "sbp-002", "doc_id": "sbp_aar_2025", "qtype": "lookup", "question": "Q2"},
            {
                "id": "sbp-001",
                "doc_id": "sbp_aar_2025",
                "qtype": "derived",
                "question": "  Q1  ",
                "formula": "a - b",
            },
            {"id": "fb-amd-1", "doc_id": "sbp_aar_2025", "qtype": "text", "category": "financebench"},
            {"id": "unans-1", "doc_id": "sbp_aar_2025", "qtype": "unanswerable"},
            {"id": "bank-001", "doc_id": "bank_ar_2025", "qtype": "lookup"},
        ],
        "sbp_aar_2025",
    )
    assert [row["id"] for row in rows] == ["sbp-001", "sbp-002"]
    assert rows[0]["question"] == "Q1"
    assert rows[0]["formula"] == "a - b"
    assert all(rows[0][column] == "" for column in ENTRY_COLUMNS)
    assert set(rows[0]) == set(GOLD_COLUMNS)


def test_write_template_csv_roundtrips_and_never_overwrites(tmp_path: Path) -> None:
    rows = template_rows(questions(), "synthetic_doc")
    path = tmp_path / "gold_input" / "synthetic_doc.csv"
    assert write_template_csv(path, rows) == path
    assert path.read_text(encoding="utf-8").splitlines()[0] == ",".join(GOLD_COLUMNS)
    assert [row["id"] for row in read_gold_csv(path)] == ["bank-001", "bank-002", "bank-003"]
    with pytest.raises(FileExistsError):
        write_template_csv(path, rows)


def test_csv_cell_conventions_parse() -> None:
    assert parse_must_include("yes|16%; Data Center| Cloud ") == [
        ["yes", "16%"],
        ["Data Center", "Cloud"],
    ]
    assert parse_operands("1,234.5; (1,234); 2.5") == ["1,234.5", "(1,234)", "2.5"]
    assert parse_pages("3, 5, 3, x") == ([3, 5], ["x"])
    assert parse_pages("") == ([], [])
    assert to_number("(1,234)") == -1234.0
    assert to_number("24.6%") == 24.6
    assert to_number("n/a") is None
    assert is_filled({"gold_value": "", "period": "FY2025"}) is True
    assert is_filled({column: "" for column in ENTRY_COLUMNS}) is False


def test_number_spellings_match_the_synthetic_pdf(tmp_path: Path) -> None:
    pages = synthetic_pages(tmp_path)
    first = text_of(pages, 1)
    third = text_of(pages, 3)
    assert {"1,234.5", "1234.5"} <= number_variants("1,234.5")
    assert "-1234" in number_variants("(1,234)")
    assert number_on_pages("1,234.5", [first])
    assert number_on_pages("1234.5", [first])
    assert number_on_pages("(1,234)", [first])
    assert number_on_pages("1,200", [third])  # 1.2 billion stored as 1,200 million
    assert not number_on_pages("9,999", [first, third])


def base_numeric_row() -> dict[str, str]:
    return {
        **{column: "" for column in GOLD_COLUMNS},
        "id": "bank-001",
        "qtype": "lookup",
        "gold_value": "1,234.5",
        "unit": "PKR million",
        "scale": "millions",
        "period": "FY2025",
        "gold_pages_pdf": "1",
        "evidence": "Revenue was 1,234.5 million in FY2025.",
    }


def test_numeric_row_passes_and_reports_every_failure(tmp_path: Path) -> None:
    pages = [str(record["text"]) for record in synthetic_pages(tmp_path)]
    index = {question["id"]: question for question in questions()}
    passed = check_row(base_numeric_row(), index, "synthetic_doc", page_texts=pages)
    assert passed.ok, passed.failures
    assert passed.proposed["gold_value"] == 1234.5
    assert passed.proposed["gold_pages_pdf"] == [1]
    assert passed.proposed["verified"] is False

    cases = {
        "page 99 out of range": {"gold_pages_pdf": "99"},
        "image-only page(s): 2": {"gold_pages_pdf": "2"},
        "missing unit": {"unit": ""},
        "missing period": {"period": ""},
        "value not on cited page: 9,999": {"gold_value": "9,999"},
        "evidence exceeds 12 words": {"evidence": " ".join(["word"] * 13)},
        "bad page token(s): x": {"gold_pages_pdf": "x"},
    }
    for expected, override in cases.items():
        outcome = check_row({**base_numeric_row(), **override}, index, "synthetic_doc", pages)
        assert not outcome.ok, expected
        assert any(expected in failure for failure in outcome.failures), (expected, outcome.failures)


def test_numeric_row_allows_and_stores_blank_scale(tmp_path: Path) -> None:
    pages = [str(record["text"]) for record in synthetic_pages(tmp_path)]
    index = {question["id"]: question for question in questions()}
    row = {**base_numeric_row(), "scale": ""}
    outcome = check_row(row, index, "synthetic_doc", pages)
    assert outcome.ok, outcome.failures
    assert outcome.proposed["scale"] == ""


def test_derived_row_recomputes_formula_with_0_01_tolerance(tmp_path: Path) -> None:
    pages = [str(record["text"]) for record in synthetic_pages(tmp_path)]
    index = {question["id"]: question for question in questions()}
    assert computable_formula("a - b")
    assert not computable_formula("FY2025 GDP growth minus FY2024 GDP growth")
    assert recompute("(a-b)/b*100", ["2.5", "1.5"]) == pytest.approx(66.6667)
    assert recompute("(a-b)/b*100", ["58,775,408", "63,465,674"]) == pytest.approx(
        -7.39024, abs=1e-5
    )
    assert recompute("a/b*100", ["36.00", "45.73"]) == pytest.approx(78.72294, abs=1e-5)

    row = {
        **{column: "" for column in GOLD_COLUMNS},
        "id": "bank-002",
        "qtype": "derived",
        "formula": "a - b",
        "gold_value": "1",
        "unit": "percentage points",
        "scale": "percent",
        "period": "FY2024 to FY2025",
        "gold_pages_pdf": "1",
        "operands": "2.5; 1.5",
    }
    passed = check_row(row, index, "synthetic_doc", pages)
    assert passed.ok, passed.failures

    wrong = check_row({**row, "gold_value": "5"}, index, "synthetic_doc", pages)
    assert any("formula gives 1, gold_value is 5" in f for f in wrong.failures)

    prose = check_row(
        {**row, "formula": "FY2025 GDP growth minus FY2024 GDP growth"},
        index,
        "synthetic_doc",
        pages,
    )
    assert any("derived formula is not computable" in f for f in prose.failures)

    computed_off_page = check_row(
        {**row, "gold_value": "1.005"},
        index,
        "synthetic_doc",
        pages,
    )
    assert computed_off_page.ok, computed_off_page.failures

    strict_tolerance = check_row(
        {**row, "gold_value": "1.02"},
        index,
        "synthetic_doc",
        pages,
    )
    assert any("formula gives 1, gold_value is 1.02" in f for f in strict_tolerance.failures)


def test_text_row_checks_every_any_of_group(tmp_path: Path) -> None:
    pages = [str(record["text"]) for record in synthetic_pages(tmp_path)]
    index = {question["id"]: question for question in questions()}
    row = {
        **{column: "" for column in GOLD_COLUMNS},
        "id": "bank-003",
        "qtype": "text",
        "gold_text": "Yes, Data Center sales rose",
        "must_include": "yes|no; Data Center|Cloud",
        "period": "FY2025",
        "gold_pages_pdf": "1",
        "evidence": "Data Center sales rose 16 percent.",
    }
    passed = check_row(row, index, "synthetic_doc", pages)
    assert passed.ok, passed.failures
    assert passed.proposed["must_include"] == [["yes", "no"], ["Data Center", "Cloud"]]

    failed = check_row({**row, "must_include": "yes|no; EMEA|APAC"}, index, "synthetic_doc", pages)
    assert any("must_include not on cited page" in f for f in failed.failures)


def test_id_doc_and_overwrite_guards(tmp_path: Path) -> None:
    pages = [str(record["text"]) for record in synthetic_pages(tmp_path)]
    questions_list = questions()
    questions_list[0]["gold_value"] = 1234.5
    index = {question["id"]: question for question in questions_list}
    outcome = check_row(base_numeric_row(), index, "synthetic_doc", pages)
    assert any("already filled; use --force" in f for f in outcome.failures)
    forced = check_row(base_numeric_row(), index, "synthetic_doc", pages, force=True)
    assert not any("already filled" in f for f in forced.failures)

    wrong_doc = check_row(base_numeric_row(), index, "other_doc", pages)
    assert any("belongs to document" in f for f in wrong_doc.failures)
    unknown = check_row({**base_numeric_row(), "id": "nope"}, index, "synthetic_doc", pages)
    assert any("does not exist" in f for f in unknown.failures)
    confirmed = check_row(base_numeric_row(), index, "synthetic_doc", pages, force=True, confirm=True)
    assert confirmed.proposed["verified"] is True
    assert all(isinstance(outcome, type(confirmed)) for outcome in check_rows(questions_list, [], "synthetic_doc", pages))


def test_update_questions_yaml_only_touches_the_named_block() -> None:
    text = (
        "# header comment\n"
        "questions:\n"
        "  - id: bank-001\n"
        "    qtype: lookup\n"
        "    gold_value: null\n"
        "    question: >\n"
        "      What was revenue?\n"
        "  - id: bank-002\n"
        "    qtype: derived\n"
        "    gold_value: null\n"
    )
    updated = update_questions_yaml(text, {"bank-001": {"gold_value": 1234, "verified": False}})
    assert "# header comment" in updated
    assert "    gold_value: 1234\n" in updated
    assert "    verified: false\n" in updated
    assert "    qtype: derived\n    gold_value: null\n" in updated
    assert updated.endswith("\n")

    payload = yaml.safe_load(updated)["questions"]
    assert payload[0]["gold_value"] == 1234
    assert payload[0]["verified"] is False
    assert payload[1]["gold_value"] is None


def test_apply_roundtrip_writes_only_passing_rows(tmp_path: Path) -> None:
    pages = synthetic_pages(tmp_path)
    page_texts = [str(record["text"]) for record in pages]
    questions_yaml = (
        "questions:\n"
        "  - id: bank-001\n"
        "    doc_id: synthetic_doc\n"
        "    qtype: lookup\n"
        "    gold_value: null\n"
        "    gold_pages_pdf: []\n"
        "    verified: false\n"
        "    period: FY2025\n"
        "  - id: bank-002\n"
        "    doc_id: synthetic_doc\n"
        "    qtype: derived\n"
        "    gold_value: null\n"
        "    gold_pages_pdf: []\n"
        "    verified: false\n"
        "    period: FY2025\n"
    )
    csv_path = tmp_path / "gold.csv"
    rows = [
        base_numeric_row(),
        {
            **{column: "" for column in GOLD_COLUMNS},
            "id": "bank-002",
            "qtype": "derived",
            "gold_value": "9,999",  # not on the page: must not be written
            "unit": "percent",
            "scale": "percent",
            "period": "FY2025",
            "gold_pages_pdf": "1",
        },
    ]
    write_template_csv(csv_path, rows)
    outcomes = check_rows(
        yaml.safe_load(questions_yaml)["questions"], read_gold_csv(csv_path), "synthetic_doc", page_texts
    )
    assert [outcome.ok for outcome in outcomes] == [True, False]
    updated = update_questions_yaml(questions_yaml, {o.id: o.proposed for o in outcomes if o.ok})
    saved = yaml.safe_load(updated)["questions"]
    assert saved[0]["gold_value"] == 1234.5
    assert saved[0]["gold_pages_pdf"] == [1]
    assert saved[0]["verified"] is False
    assert saved[0]["operands"] == []
    assert saved[1]["gold_value"] is None
    assert saved[1]["gold_pages_pdf"] == []
