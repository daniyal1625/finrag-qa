"""Cached, resumable PDF table extraction.

pdfplumber is the primary extractor; PyMuPDF ``find_tables`` is the fallback for pages
where pdfplumber finds nothing. Only pages with a text layer are scanned. At most three
worker processes are used, one PDF handle per worker, and each document is written to
one JSONL file atomically so a rerun resumes instead of redoing work.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from finrag.config import Settings, load_settings
from finrag.ingest.parse import pages_path, read_pages
from finrag.ingest.sources import load_manifest
from finrag.logging_utils import configure_logging, timed

logger = logging.getLogger("finrag.tables")

_UNITS_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\bRupees?\s+in\s+['\u2018\u2019\"]?000['\u2018\u2019\"]?\b"), "Rupees in thousand"),
    (re.compile(r"(?i)\bRupees?\s+in\s+(thousands?|millions?|billions?)\b"), "Rupees in {}"),
    (re.compile(r"(?i)\bRs\.?\s+in\s+(thousands?|millions?|billions?)\b"), "Rupees in {}"),
    (re.compile(r"(?i)\bPKR\s+in\s+['\u2018\u2019\"]?000['\u2018\u2019\"]?"), "Rupees in thousand"),
    (re.compile(r"(?i)\bPKR\s+in\s+(thousands?|millions?|billions?)\b"), "Rupees in {}"),
    (re.compile(r"(?i)\b(?:USD|US\$)\s+in\s+(thousands?|millions?|billions?)\b"), "USD in {}"),
    (re.compile(r"(?i)\b(?:Rs\.?|PKR|USD|US\$)\s+(?:in\s+)?(mln|mio|mn)\b"), "in millions"),
    (re.compile(r"(?i)\b(?:Rs\.?|PKR|USD|US\$)\s+in\s+(thousands?|millions?|billions?)\b"), "in {}"),
    (re.compile(r"(?i)\(\s*(thousands?|millions?|billions?)\b"), "({})"),
    (re.compile(r"(?i)\bin\s+(thousands?|millions?|billions?)\b"), "in {}"),
)


@dataclass(frozen=True)
class TableRecord:
    doc_id: str
    page: int
    bbox: tuple[float, float, float, float]
    rows: tuple[tuple[str, ...], ...]
    title: str
    units: str
    extractor: str


def guess_units(text: str) -> str:
    """Return a units phrase copied from the page, or '' when not stated."""
    for pattern, template in _UNITS_PATTERNS:
        match = pattern.search(text)
        if match:
            word = match.group(1).lower() if match.groups() else ""
            return template.format(word)
    return ""


_STATEMENT_RE = re.compile(
    r"(?i)\b(?:consolidated|unconsolidated|standalone)?\s*"
    r"(?:statement of profit (?:and|or) loss|profit and loss account|income statement|"
    r"statement of financial position|balance sheet|statement of cash flows?|"
    r"statement of changes in equity|statements? of operations|"
    r"statements? of comprehensive income)\b"
)


def guess_title(text_above: str, page_text: str) -> str:
    """Guess a table title: a named financial statement, else a heading above it."""
    for text in (text_above, page_text):
        match = _STATEMENT_RE.search(text)
        if match:
            return " ".join(match.group(0).split()).title()
    lines = [line.strip() for line in text_above.splitlines() if line.strip()]
    for line in reversed(lines):
        if guess_units(line):
            continue  # a units line is not a title
        letters = sum(char.isalpha() for char in line)
        if len(line) <= 110 and letters >= 4 and not line[-1:].isdigit():
            return line.rstrip(":")
    return ""


def _clean_rows(rows: Any) -> tuple[tuple[str, ...], ...]:
    cleaned: list[tuple[str, ...]] = []
    for row in rows or []:
        cells = tuple("" if cell is None else " ".join(str(cell).split()) for cell in row)
        if any(cells):
            cleaned.append(cells)
    return tuple(cleaned)


def _plausible(rows: tuple[tuple[str, ...], ...]) -> bool:
    """Reject numeric-only chart fragments: keep real, labelled tables."""
    if len(rows) < 2 or max((len(row) for row in rows), default=0) < 2:
        return False
    return any(
        any(char.isalpha() for char in cell)
        for row in rows
        for cell in row
    )


def _extract_page(pdfplumber_page: Any, pymupdf_page: Any) -> list[tuple[Any, Any, str]]:
    """Return (bbox, rows, extractor) pairs for one page."""
    found: list[tuple[Any, Any, str]] = []
    # find_tables() returns Table objects carrying both .bbox and .extract();
    # extract_tables() returns bare cell lists with no coordinates.
    for table in pdfplumber_page.find_tables():
        rows = _clean_rows(table.extract())
        if _plausible(rows):
            found.append((tuple(float(v) for v in table.bbox), rows, "pdfplumber"))
    if found:
        return found
    for table in pymupdf_page.find_tables():
        rows = _clean_rows(table.extract())
        if _plausible(rows):
            found.append((tuple(float(v) for v in table.bbox), rows, "pymupdf"))
    return found


def _worker(job: tuple[str, str, list[int]]) -> tuple[list[dict], list[int]]:
    """Process a shard of pages in one worker process; opens each PDF once.

    A bad page is logged with its full traceback and recorded, never silently
    skipped, so one malformed table cannot abort a whole document.
    """
    doc_id, pdf_path, pages = job
    import pdfplumber
    import pymupdf

    records: list[dict] = []
    failed: list[int] = []
    with pdfplumber.open(pdf_path) as pdf_plumb, pymupdf.open(pdf_path) as pdf_fitz:
        for page_no in pages:
            try:
                plumb_page = pdf_plumb.pages[page_no - 1]
                fitz_page = pdf_fitz.load_page(page_no - 1)
                page_text = " ".join(str(fitz_page.get_text("text") or "").split())
                if not page_text:
                    continue  # image-only page: nothing to extract
                for bbox, rows, extractor in _extract_page(plumb_page, fitz_page):
                    # Both pdfplumber and PyMuPDF report bbox[1] as a distance
                    # from the page top, so the region above is (0, 0, width, y0).
                    height = float(plumb_page.height)
                    y0 = min(max(0.0, float(bbox[1])), height)
                    crop = (0.0, 0.0, float(plumb_page.width), y0)
                    above = (
                        plumb_page.crop(crop).extract_text() or ""
                        if crop[3] - crop[1] > 0.5 and crop[2] - crop[0] > 0.5
                        else ""
                    )
                    units_text = f"{above}\n{page_text}"
                    records.append(
                        asdict(
                            TableRecord(
                                doc_id=doc_id,
                                page=page_no,
                                bbox=tuple(bbox),
                                rows=rows,
                                title=guess_title(above, page_text),
                                units=guess_units(units_text),
                                extractor=extractor,
                            )
                        )
                    )
            except Exception:
                logger.exception("table extraction failed for %s page %d", doc_id, page_no)
                failed.append(page_no)
    return records, failed


def tables_path(settings: Settings, doc_id: str) -> Path:
    return settings.processed_dir / f"{doc_id}.tables.jsonl"


def read_tables(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_tables(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _shards(pages: list[int], n_workers: int) -> list[list[int]]:
    """Round-robin shards keep adjacent pages spread over workers deterministically."""
    shards: list[list[int]] = [[] for _ in range(n_workers)]
    for index, page in enumerate(pages):
        shards[index % n_workers].append(page)
    return [shard for shard in shards if shard]


def extract_document_tables(
    settings: Settings, doc_id: str, pdf_path: Path, *, force: bool = False
) -> tuple[Path, dict]:
    """Extract and cache tables for one document; returns (path, timing info)."""
    out = tables_path(settings, doc_id)
    pages_file = pages_path(settings, doc_id)
    if not force and out.exists():
        out_mtime = out.stat().st_mtime
        if out_mtime >= pdf_path.stat().st_mtime and (
            not pages_file.exists() or out_mtime >= pages_file.stat().st_mtime
        ):
            records = read_tables(out)
            logger.info("skip tables %s (%d cached)", doc_id, len(records))
            return out, {
                "seconds": 0.0,
                "tables": len(records),
                "pages": 0,
                "cached": True,
                "failed_pages": [],
            }

    text_pages = [
        int(page["page"])
        for page in read_pages(pages_file)
        if str(page.get("text") or "").strip()
    ]
    with timed(f"extract tables {doc_id} ({len(text_pages)} text pages)", logger) as t:
        workers = min(settings.chunking.table_workers, max(1, len(text_pages)))
        jobs = [
            (doc_id, str(pdf_path), shard)
            for shard in _shards(text_pages, workers)
        ]
        records: list[dict] = []
        failed: list[int] = []
        if len(jobs) == 1:
            partial, partial_failed = _worker(jobs[0])
            records.extend(partial)
            failed.extend(partial_failed)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for partial, partial_failed in pool.map(_worker, jobs):
                    records.extend(partial)
                    failed.extend(partial_failed)
        records.sort(key=lambda row: (int(row["page"]), float(row["bbox"][1]), float(row["bbox"][0])))
        write_tables(records, out)

    info = {
        "seconds": round(t.get("seconds", 0.0), 3),
        "tables": len(records),
        "pages": len(text_pages),
        "cached": False,
        "workers": workers,
        "failed_pages": sorted(failed),
    }
    logger.info(
        "%s: %d tables from %d text pages in %.2fs",
        doc_id,
        len(records),
        len(text_pages),
        info["seconds"],
    )
    return out, info


def extract_all_tables(
    settings: Settings, *, only: list[str] | None = None, force: bool = False
) -> dict[str, dict]:
    settings.ensure_dirs()
    manifest = load_manifest(settings.sources_path)
    timings: dict[str, dict] = {}
    for source in manifest.documents:
        if only is not None and source.id not in only:
            continue
        pdf = settings.raw_dir / source.filename
        if not pdf.exists():
            logger.warning("skip tables %s: %s not downloaded", source.id, pdf)
            continue
        if not pages_path(settings, source.id).exists():
            logger.warning("skip tables %s: no parsed pages (run make parse)", source.id)
            continue
        _, info = extract_document_tables(settings, source.id, pdf, force=force)
        timings[source.id] = info
        # Persist after each document so a mid-run failure keeps completed timings.
        write_timings(settings, timings)
    return timings


def write_timings(settings: Settings, timings: dict[str, dict]) -> Path:
    report = settings.processed_dir / "tables.timing.json"
    report.write_text(json.dumps(timings, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--config", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    configure_logging(settings.project.log_level)
    timings = extract_all_tables(settings, only=args.only, force=args.force)
    if not timings:
        logger.error("no tables extracted")
        return 1
    for doc_id, info in sorted(timings.items()):
        print(f"{doc_id}: {info['tables']} tables, {info['seconds']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
