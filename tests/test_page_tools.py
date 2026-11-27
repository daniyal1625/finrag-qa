from __future__ import annotations

import importlib.util

from finrag.config import PROJECT_ROOT

SCRIPTS = PROJECT_ROOT / "scripts"


def _load(name: str):
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_find_pages_snippet_is_single_line_and_bounded() -> None:
    find_pages = _load("find_pages")
    assert find_pages.snippet("  a\n b \t c  ", width=10) == "a b c"
    long = "word " * 100
    assert len(find_pages.snippet(long, width=200)) == 200


def test_find_pages_score_counts_hits_and_bonuses() -> None:
    find_pages = _load("find_pages")
    score, hits, numbers = find_pages.score_page("Revenue 100 200 300 400 500 600 700 800", ["revenue"])
    assert hits == 1
    assert numbers == 8
    # 1 keyword hit + 2 all-keywords bonus + 1 density bonus + 1 for >=8 numbers
    assert score == 5


def test_find_pages_all_keywords_bonus_only_when_all_present() -> None:
    find_pages = _load("find_pages")
    both = find_pages.score_page("revenue and tax 10 20 30 40 50 60 70 80", ["revenue", "tax"])
    one = find_pages.score_page("revenue only 10 20 30 40 50 60 70 80", ["revenue", "tax"])
    assert both[0] - one[0] == 3  # 1 extra hit + 2 all-keywords bonus


def test_find_pages_numeric_boost_is_capped_and_deterministic() -> None:
    find_pages = _load("find_pages")
    text = " ".join(str(i) for i in range(200))
    first = find_pages.score_page(text, ["nothing"])
    second = find_pages.score_page(text, ["nothing"])
    assert first == second
    assert first[2] == 200
    # +3 cap for numeric density, +2 for >=20 numbers
    assert first[0] == 5


def test_find_pages_ignores_empty_keywords() -> None:
    find_pages = _load("find_pages")
    assert find_pages.score_page("anything", ["", "   "]) == (0, 0, 0)


def test_show_page_render_table_handles_none_and_newlines() -> None:
    show_page = _load("show_page")
    rendered = show_page.render_table([["a", None], ["b\nc", "d"]])
    assert rendered == "a | \nb c | d"


def test_scripts_exist_and_expose_a_cli() -> None:
    for name in ("show_page", "find_pages"):
        module = _load(name)
        assert hasattr(module, "main")
        assert hasattr(module, "build_parser")
