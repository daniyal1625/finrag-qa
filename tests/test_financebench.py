from __future__ import annotations

from finrag.eval.financebench import build_candidates, count_questions


def test_count_questions_groups_by_doc_name() -> None:
    rows = [
        {"doc_name": "A_2020_10K"},
        {"doc_name": "A_2020_10K"},
        {"doc_name": "B_2021_10K"},
        {"doc_name": ""},
    ]
    assert count_questions(rows) == {"A_2020_10K": 2, "B_2021_10K": 1}


def test_build_candidates_sorts_by_count_then_name_and_bounds_results() -> None:
    questions = [
        {"doc_name": "A_2020_10K"},
        {"doc_name": "A_2020_10K"},
        {"doc_name": "B_2021_10K"},
        {"doc_name": "C_2022_10K"},
        {"doc_name": "C_2022_10K"},
    ]
    docs = [
        {"doc_name": "A_2020_10K", "company": "Alpha", "doc_type": "10k", "doc_period": "2020"},
        {"doc_name": "C_2022_10K", "company": "Charlie"},
    ]
    rows = build_candidates(questions, docs, {"C_2022_10K.pdf": 1234567}, top_n=2)
    assert [row["doc_name"] for row in rows] == ["A_2020_10K", "C_2022_10K"]
    assert rows[0]["company"] == "Alpha"
    assert rows[0]["doc_type"] == "10k"
    assert rows[0]["pdf_url"].endswith("/A_2020_10K.pdf")
    assert rows[1]["bytes"] == 1234567


def test_build_candidates_handles_missing_metadata() -> None:
    rows = build_candidates([{"doc_name": "Z_2019_10K"}], [], top_n=10)
    assert rows[0]["company"] == ""
    assert rows[0]["pdf"] == "Z_2019_10K.pdf"
