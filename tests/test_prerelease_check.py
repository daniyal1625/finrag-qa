"""Pure-function tests for the short-README pre-release checker."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "prerelease_check", ROOT / "scripts" / "prerelease_check.py"
)
checker = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(checker)

README = (ROOT / "README.md").read_text(encoding="utf-8")


def _remove_block(text: str, start_marker: str) -> str:
    start = text.index(start_marker)
    end = text.index("\n\n", start)
    return text[:start] + text[end + 2 :]


def test_correct_short_readme_passes() -> None:
    assert checker.check_retrieval_numbers(README) == []
    assert checker.check_generation_numbers(README) == []


def test_changed_retrieval_number_fails() -> None:
    broken = README.replace(
        "| Correct page in top 5 | 0.333", "| Correct page in top 5 | 0.434"
    )
    assert broken != README
    failures = checker.check_retrieval_numbers(broken)
    assert any("retrieval number differs" in failure for failure in failures)


def test_changed_paired_retrieval_number_fails() -> None:
    broken = README.replace(
        "+0.296 [+0.074, +0.519]", "+0.396 [+0.074, +0.519]"
    )
    assert broken != README
    failures = checker.check_retrieval_numbers(broken)
    assert any("paired retrieval numbers differ" in failure for failure in failures)


def test_changed_generation_number_fails() -> None:
    broken = README.replace(
        "| Overall accuracy (52 auto-graded) | 5.8%",
        "| Overall accuracy (52 auto-graded) | 6.8%",
    )
    assert broken != README
    failures = checker.check_generation_numbers(broken)
    assert any("generation rate differs" in failure for failure in failures)


def test_changed_paired_generation_number_fails() -> None:
    broken = README.replace(
        "supported citations **+27.3**", "supported citations **+28.3**"
    )
    assert broken != README
    failures = checker.check_generation_numbers(broken)
    assert any("paired generation numbers differ" in failure for failure in failures)


def test_missing_retrieval_table_fails() -> None:
    broken = _remove_block(README, "| | Basic | Improved | Difference |")
    with pytest.raises(ValueError, match="Basic"):
        checker.check_retrieval_numbers(broken)


def test_missing_generation_table_fails() -> None:
    broken = _remove_block(README, "| | LLM alone | Basic RAG | Improved RAG |")
    with pytest.raises(ValueError, match="Improved RAG"):
        checker.check_generation_numbers(broken)


def test_missing_paired_sentence_fails() -> None:
    broken = _remove_block(README, "Improved minus basic (paired bootstrap):")
    failures = checker.check_generation_numbers(broken)
    assert any("paired generation sentence is missing" in f for f in failures)
