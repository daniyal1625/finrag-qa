"""Print one 1-based PDF page: parsed text plus any tables detected in the PDF.

Usage:
    make show-page ARGS="lucky_ar_2025 4"
    make show-page ARGS="bank_ar_2025 125"

The text comes from the cached ``data/processed/<doc_id>.pages.jsonl``; tables are read
straight from the pinned PDF with pdfplumber, so this tool is read-only and makes no
derived artefact. A page with no detectable table is reported as such.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.config import load_settings
from finrag.ingest.parse import pages_path, read_pages
from finrag.ingest.sources import load_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Show text and tables for one PDF page.")
    parser.add_argument("doc_id", help="corpus document id, e.g. lucky_ar_2025")
    parser.add_argument("page", type=int, help="1-based PDF page number")
    parser.add_argument("--config", default=None)
    return parser


def render_table(table: list[list[str | None]]) -> str:
    """Pipe-delimited rows, with empty cells for None (pure, unit-tested)."""
    return "\n".join(
        " | ".join("" if cell is None else str(cell).replace("\n", " ") for cell in row)
        for row in table
    )


def extract_tables(pdf_path: Path, page: int) -> list[str]:
    """Return rendered tables from ``page`` (1-based); errors propagate verbatim."""
    import pdfplumber

    with pdfplumber.open(pdf_path) as document:
        if page < 1 or page > len(document.pages):
            raise ValueError(
                f"page {page} is outside the PDF (1-{len(document.pages)}): {pdf_path}"
            )
        return [render_table(table) for table in document.pages[page - 1].extract_tables()]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)

    manifest = load_manifest(settings.sources_path)
    source = manifest.get(args.doc_id)
    if source is None:
        raise SystemExit(
            f"unknown doc_id {args.doc_id!r}; known ids: "
            f"{', '.join(sorted(doc.id for doc in manifest.documents))}"
        )

    parsed = pages_path(settings, args.doc_id)
    if not parsed.exists():
        raise SystemExit(f"missing {parsed}; run `make parse` first")
    records = [rec for rec in read_pages(parsed) if int(rec["page"]) == args.page]
    if not records:
        raise SystemExit(f"page {args.page} is not in {parsed}")

    text = records[0]["text"]
    print(f"doc_id={args.doc_id}  page={args.page} (1-based PDF page)  chars={len(text)}")
    print(f"source={source.title}")
    print("-" * 72)
    print(text if text else "[page has no text layer]")
    print("-" * 72)

    pdf_path = settings.raw_dir / source.filename
    if not pdf_path.exists():
        print(f"[PDF not present at {pdf_path}; run `make download` to see tables]")
        return 0

    tables = extract_tables(pdf_path, args.page)
    if not tables:
        print("tables: none detected on this page")
    else:
        for index, rendered in enumerate(tables, start=1):
            print(f"--- table {index} ---")
            print(rendered if rendered.strip() else "[empty table]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
