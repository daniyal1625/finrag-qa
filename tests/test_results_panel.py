from __future__ import annotations

import pytest

from finrag.config import load_settings
from finrag.eval.score import is_manual, is_unanswerable, wilson_interval
from finrag.ui.replay import (
    HEADLINE_COLUMNS,
    LATENCY_COLUMNS,
    PAIRED_COLUMNS,
    RESULTS_NOTES,
    load_results_panel,
    parse_summary,
)
from finrag.ui.safety import POOR_TEXT_THRESHOLD, poor_page_counts
from finrag.ui.saved_examples import (
    REPLAY_ANSWERS_FILE,
    RUN_DIRECTORY,
    load_question_and_answer_rows,
)

SYSTEMS = (("llm_alone", "llm_alone"), ("basic", "basic"), ("improved_guarded", "improved"))


@pytest.fixture(scope="module")
def panel():
    return load_results_panel()


def test_results_tables_equal_summary_tables(panel) -> None:
    settings = load_settings()
    summary = (settings.results_dir / RUN_DIRECTORY / "summary.md").read_text(encoding="utf-8")
    parsed = parse_summary(summary)
    assert panel.tables == parsed

    groups = (
        (parsed.headline, HEADLINE_COLUMNS),
        (parsed.paired, PAIRED_COLUMNS),
        (parsed.latency, LATENCY_COLUMNS),
    )
    for rows, columns in groups:
        assert rows
        for row in rows:
            for column in columns:
                assert row[column] in panel.markdown


def test_answerable_accuracy_uses_k_n_and_intervals(panel) -> None:
    questions, answers, _, _ = load_question_and_answer_rows()
    by_id: dict[str, dict[str, dict]] = {}
    for row in answers:
        by_id.setdefault(str(row.get("id") or ""), {})[str(row.get("system") or "")] = row

    for label, system in SYSTEMS:
        successes = 0
        total = 0
        for question in questions:
            if is_manual(question) or is_unanswerable(question):
                continue
            row = by_id[str(question.get("id") or "")][system]
            total += 1
            successes += int((row.get("score") or {}).get("correct") is True)
        low, high = wilson_interval(successes, total)
        expected = (
            f"{label}: {successes / total:.3f} [{low:.3f}, {high:.3f}] ({successes}/{total})"
        )
        assert expected in panel.markdown
        item = next(item for item in panel.answerable if item.label == label)
        assert (item.k, item.n) == (successes, total)


def test_results_source_is_replay_export_when_present(panel) -> None:
    settings = load_settings()
    replay_path = settings.results_dir / RUN_DIRECTORY / REPLAY_ANSWERS_FILE
    if not replay_path.is_file():
        pytest.skip(f"{replay_path} is not present")
    assert f"`{REPLAY_ANSWERS_FILE}`" in panel.markdown
    assert "`answers.jsonl`" not in panel.markdown


def test_results_notes_are_exact(panel) -> None:
    assert RESULTS_NOTES == (
        "n=55; intervals are 95 percent; only the SBP rows and bank-003 were checked "
        "by a human; the date guard accounts for 4 of the 5 unanswerable abstentions; "
        "run 1 was discarded because of a prompt leak (see eval/results/run1_prompt_leak)"
    )
    assert RESULTS_NOTES in panel.markdown


def test_results_notes_include_poor_page_counts(panel) -> None:
    counts = poor_page_counts()
    assert panel.poor_pages == counts
    expected = "; ".join(
        f"{label}: {counts[doc_id]}"
        for doc_id, label in (
            ("bank_ar_2025", "bank"),
            ("lucky_ar_2025", "lucky"),
            ("sbp_aar_2025", "sbp"),
            ("sec_10k_a", "AMD"),
            ("sec_10k_b", "AmEx"),
        )
    )
    note = (
        "Poor-text pages (parsed pages only, quality < "
        f"{POOR_TEXT_THRESHOLD:.2f}): {expected}"
    )
    assert note in panel.markdown
