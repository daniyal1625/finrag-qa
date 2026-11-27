from __future__ import annotations

from datetime import date

import pytest

from finrag.config import PROJECT_ROOT, load_settings
from finrag.eval.run_eval import load_questions
from finrag.generation.guards import (
    date_guard_abstains,
    load_period_end_dates,
    period_end_dates_from_manifest,
    question_period_dates,
)

JUNE = date(2025, 6, 30)
DECEMBER = date(2022, 12, 31)


def test_period_end_dates_from_manifest() -> None:
    payload = {
        "documents": [
            {"id": "a", "period_end_date": "2025-06-30"},
            {"id": "b", "period_end_date": "2022-12-31"},
            {"id": "no-date"},
        ]
    }
    assert period_end_dates_from_manifest(payload) == {"a": JUNE, "b": DECEMBER}


def test_invalid_period_end_date_is_not_swallowed() -> None:
    with pytest.raises(ValueError, match="invalid period_end_date"):
        period_end_dates_from_manifest({"documents": [{"id": "a", "period_end_date": "June"}]})


def test_repository_manifest_has_all_five_period_end_dates() -> None:
    dates = load_period_end_dates(str(PROJECT_ROOT / "data" / "sources.yaml"))
    assert dates == {
        "lucky_ar_2025": date(2025, 6, 30),
        "sbp_aar_2025": date(2025, 6, 30),
        "bank_ar_2025": date(2025, 12, 31),
        "sec_10k_a": date(2022, 12, 31),
        "sec_10k_b": date(2022, 12, 31),
    }


@pytest.mark.parametrize(
    ("question", "reference", "expected"),
    [
        ("FY2027", JUNE, [date(2027, 6, 30)]),
        ("FY27", JUNE, [date(2027, 6, 30)]),
        ("2026", JUNE, [date(2026, 6, 30)]),
        ("June 30, 2027", JUNE, [date(2027, 6, 30)]),
        ("year ending June 30, 2027", JUNE, [date(2027, 6, 30)]),
        ("30 June 2027", JUNE, [date(2027, 6, 30)]),
        ("FY22", DECEMBER, [date(2022, 12, 31)]),
        ("Annual Report 2025", JUNE, []),
        ("2025 Annual Report", JUNE, []),
        ("State Bank Annual Report FY2025", JUNE, []),
        (
            "According to Annual Report 2025, what was revenue in FY2025?",
            JUNE,
            [date(2025, 6, 30)],
        ),
        (
            "from the year ended June 30, 2024 to the year ended June 30, 2025",
            JUNE,
            [date(2024, 6, 30), date(2025, 6, 30)],
        ),
    ],
)
def test_question_period_dates(
    question: str, reference: date, expected: list[date]
) -> None:
    assert question_period_dates(question, reference) == expected


def test_date_guard_on_the_four_synthetic_cases() -> None:
    dates = load_period_end_dates(str(PROJECT_ROOT / "data" / "sources.yaml"))
    assert date_guard_abstains(
        "What will Lucky Cement net revenue be for the year ending June 30, 2027?",
        "lucky_ar_2025",
        dates,
    )
    assert date_guard_abstains(
        "What was Pakistan's real GDP growth in FY2031?", "sbp_aar_2025", dates
    )
    assert not date_guard_abstains(
        "What was HBL's profit after tax for 2025?", "bank_ar_2025", dates
    )
    assert not date_guard_abstains(
        "What was real GDP growth for FY2025?", "sbp_aar_2025", dates
    )


def test_date_guard_ignores_unknown_docs_and_titles() -> None:
    dates = {"sbp_aar_2025": JUNE}
    assert not date_guard_abstains("FY2031", "unknown_doc", dates)
    assert not date_guard_abstains("Annual Report 2025", "sbp_aar_2025", dates)
    assert not date_guard_abstains("FY2025", "sbp_aar_2025", dates)


def test_date_guard_would_not_abstain_on_any_dev_answerable_question() -> None:
    settings = load_settings()
    dates = load_period_end_dates(str(settings.sources_path))
    rows = [
        row
        for row in load_questions(settings.questions_path, split="dev")
        if str(row.get("qtype") or "").lower() != "unanswerable"
    ]
    assert len(rows) == 23
    fired = [
        str(row["id"])
        for row in rows
        if date_guard_abstains(str(row["question"]), row.get("doc_id"), dates)
    ]
    assert fired == []
