"""Rank pages by keyword hits, with a deterministic boost for number-heavy pages.

Usage:
    make find-pages ARGS="lucky_ar_2025 'revenue' 'June 30, 2026'"
    make find-pages ARGS="bank_ar_2025 'total assets' '2026' --top 15"

Scoring (page text from ``data/processed/<doc_id>.pages.jsonl``, pure function):
    +1 for every case-insensitive occurrence of each keyword (phrases allowed)
    +2 when every keyword appears on the page
    +min(3, numeric_tokens // 8)  (tables/financial statements are number-heavy)
    +2 when the page has >=20 numeric tokens, +1 when it has >=8
Ties break on the lower 1-based page number, so runs are reproducible.

This is a discovery aid, not a source of gold answers: it prints only a short
snippet (200 characters by default; use ``--snippet-width 150`` for compact
evidence). Verify any candidate page with `make show-page`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.config import load_settings
from finrag.ingest.parse import pages_path, read_pages
from finrag.ingest.sources import load_manifest

NUMERIC = re.compile(r"\d[\d,]*(?:\.\d+)?%?")


def snippet(text: str, width: int = 200) -> str:
    """Single-line preview of ``text`` (pure, unit-tested)."""
    return " ".join(text.split())[:width]


def numeric_tokens(text: str) -> int:
    return len(NUMERIC.findall(text))


def score_page(text: str, keywords: list[str]) -> tuple[int, int, int]:
    """Return ``(score, keyword_hits, numeric_token_count)``."""
    lowered = text.lower()
    usable = [kw.strip().lower() for kw in keywords if kw.strip()]
    hits = 0
    matched = 0
    for needle in usable:
        found = lowered.count(needle)
        hits += found
        matched += 1 if found else 0

    numbers = numeric_tokens(text)
    score = hits
    if usable and matched == len(usable):
        score += 2
    score += min(3, numbers // 8)
    score += 2 if numbers >= 20 else 1 if numbers >= 8 else 0
    return score, hits, numbers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rank PDF pages by keyword hits.")
    parser.add_argument("doc_id", help="corpus document id, e.g. lucky_ar_2025")
    parser.add_argument("keywords", nargs="+", help="keywords/phrases (quote multi-word phrases)")
    parser.add_argument("--top", type=int, default=20, help="number of pages to print")
    parser.add_argument(
        "--snippet-width",
        type=int,
        default=200,
        help="maximum characters per snippet (default 200; use 150 for evidence)",
    )
    parser.add_argument("--config", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)

    manifest = load_manifest(settings.sources_path)
    if manifest.get(args.doc_id) is None:
        raise SystemExit(
            f"unknown doc_id {args.doc_id!r}; known ids: "
            f"{', '.join(sorted(doc.id for doc in manifest.documents))}"
        )
    keywords = [kw for kw in args.keywords if kw.strip()]
    if not keywords:
        raise SystemExit("at least one non-empty keyword is required")

    parsed = pages_path(settings, args.doc_id)
    if not parsed.exists():
        raise SystemExit(f"missing {parsed}; run `make parse` first")
    pages = read_pages(parsed)

    ranked: list[tuple[int, int, int, int, str]] = []
    for record in pages:
        score, hits, numbers = score_page(record["text"], keywords)
        ranked.append((-score, int(record["page"]), hits, numbers, record["text"]))
    ranked.sort(key=lambda row: (row[0], row[1]))

    print(
        f"doc_id={args.doc_id}  pages={len(pages)}  keywords={keywords}  "
        f"top={args.top}  (1-based PDF pages)"
    )
    print(f"{'page':>5} {'score':>5} {'hits':>5} {'nums':>5}  snippet")
    shown = 0
    for negative_score, page, hits, numbers, text in ranked:
        if hits == 0 or shown >= args.top:
            continue
        print(
            f"{page:>5} {-negative_score:>5} {hits:>5} {numbers:>5}  "
            f"{snippet(text, width=args.snippet_width).encode('ascii', 'replace').decode()}"
        )
        shown += 1
    if shown == 0:
        print("no page contains any keyword")
    return 0


if __name__ == "__main__":
    sys.exit(main())
