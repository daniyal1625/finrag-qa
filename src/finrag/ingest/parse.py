"""PDF -> page-level JSONL extraction.

Two extractors are supported: PyMuPDF (fast, default) and pdfplumber (slower, better
for some complex tables). Results are cached per document and skipped when the output
is newer than the PDF, so ``make parse`` is resumable.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from finrag.config import Settings, load_settings
from finrag.ingest.sources import SourceManifest, load_manifest
from finrag.logging_utils import configure_logging, timed

logger = logging.getLogger("finrag.parse")


@dataclass
class PageRecord:
    doc_id: str
    page: int  # 1-based
    text: str
    extractor: str

    @property
    def chars(self) -> int:
        return len(self.text)


def clean_page_text(text: str) -> str:
    """Normalise line endings and strip trailing spaces, keeping paragraph breaks."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip()


def extract_pages(
    pdf_path: Path,
    doc_id: str,
    *,
    extractor: str = "pymupdf",
    fallback_to_pdfplumber: bool = True,
    min_page_chars: int = 20,
) -> list[PageRecord]:
    """Extract one record per page. Raises on unreadable PDFs (no silent empties)."""
    if extractor == "pymupdf":
        records = _extract_pymupdf(pdf_path, doc_id)
    elif extractor == "pdfplumber":
        records = _extract_pdfplumber(pdf_path, doc_id)
    else:
        raise ValueError(f"unsupported extractor: {extractor!r}")

    if extractor == "pymupdf" and fallback_to_pdfplumber:
        thin = [rec for rec in records if rec.chars < min_page_chars]
        if thin:
            logger.info(
                "%s: %d page(s) under %d chars, retrying those with pdfplumber",
                doc_id,
                len(thin),
                min_page_chars,
            )
            retry = {
                rec.page: rec
                for rec in _extract_pdfplumber(pdf_path, doc_id, pages=[r.page for r in thin])
            }
            merged: list[PageRecord] = []
            for record in records:
                candidate_page = retry.get(record.page)
                merged.append(
                    candidate_page
                    if candidate_page is not None and candidate_page.chars > record.chars
                    else record
                )
            records = merged
    return records


def _extract_pymupdf(
    pdf_path: Path, doc_id: str, pages: list[int] | None = None
) -> list[PageRecord]:
    import pymupdf

    out: list[PageRecord] = []
    with pymupdf.open(pdf_path) as doc:
        indices = [p - 1 for p in pages] if pages else range(doc.page_count)
        for index in indices:
            text = clean_page_text(doc.load_page(index).get_text("text"))
            out.append(PageRecord(doc_id=doc_id, page=index + 1, text=text, extractor="pymupdf"))
    return out


def _extract_pdfplumber(
    pdf_path: Path, doc_id: str, pages: list[int] | None = None
) -> list[PageRecord]:
    import pdfplumber

    out: list[PageRecord] = []
    with pdfplumber.open(pdf_path) as doc:
        indices = [p - 1 for p in pages] if pages else range(len(doc.pages))
        for index in indices:
            page = doc.pages[index]
            text = clean_page_text(page.extract_text() or "")
            out.append(PageRecord(doc_id=doc_id, page=index + 1, text=text, extractor="pdfplumber"))
    return out


def pages_path(settings: Settings, doc_id: str) -> Path:
    return settings.processed_dir / f"{doc_id}.pages.jsonl"


def write_pages(records: list[PageRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for record in records:
            payload = asdict(record)
            payload["chars"] = record.chars
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_pages(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"parsed pages not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_document(
    source_pdf: Path, doc_id: str, settings: Settings, *, force: bool = False
) -> Path:
    out = pages_path(settings, doc_id)
    if not force and out.exists() and out.stat().st_mtime >= source_pdf.stat().st_mtime:
        logger.info("skip parse %s (cached %s)", doc_id, out.name)
        return out
    with timed(f"parse {doc_id} ({source_pdf.name})", logger) as t:
        records = extract_pages(
            source_pdf,
            doc_id,
            extractor=settings.parse.extractor,
            fallback_to_pdfplumber=settings.parse.fallback_to_pdfplumber,
            min_page_chars=settings.parse.min_page_chars,
        )
        write_pages(records, out)
        empty = sum(1 for r in records if r.chars == 0)
        logger.info(
            "%s: %d pages, %d empty, %d chars total (%.1fs)",
            doc_id,
            len(records),
            empty,
            sum(r.chars for r in records),
            t.get("seconds", 0.0),
        )
    return out


def parse_all(settings: Settings, manifest: SourceManifest, *, force: bool = False) -> list[Path]:
    settings.ensure_dirs()
    outputs: list[Path] = []
    for source in manifest.documents:
        pdf = settings.raw_dir / source.filename
        if not pdf.exists():
            logger.warning("skip %s: %s not downloaded yet", source.id, pdf)
            continue
        outputs.append(parse_document(pdf, source.id, settings, force=force))
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract page text from downloaded PDFs.")
    parser.add_argument("--only", nargs="*", default=None, help="restrict to these doc ids")
    parser.add_argument("--force", action="store_true", help="re-parse even when cached")
    parser.add_argument("--config", default=None, help="alternative config.yaml")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    configure_logging(settings.project.log_level)
    manifest = load_manifest(settings.sources_path)
    if args.only:
        manifest = type(manifest)(
            documents=tuple(d for d in manifest.documents if d.id in args.only)
        )
    outputs = parse_all(settings, manifest, force=args.force)
    if not outputs:
        logger.error("nothing parsed: no PDFs in %s (run `make download`)", settings.raw_dir)
        return 1
    for path in outputs:
        print(f"ok  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
