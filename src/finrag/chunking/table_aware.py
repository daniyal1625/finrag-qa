"""Improved, table-aware chunking.

Tables are kept intact (with a repeated title/units/header in every part); narrative
text is packed on paragraph/heading boundaries. Table areas are masked out of the
narrative using the cached pdfplumber/PyMuPDF bounding boxes. Headings are detected
with PyMuPDF span sizes above the page's median body size. Every chunk carries a
context header; ``search_text`` is normalised for embedding/BM25 while ``text`` keeps
the raw page wording for display.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from finrag.chunking.tables import guess_units, read_tables, tables_path
from finrag.chunking.tokenizer import TokenCounter
from finrag.config import Settings, load_settings
from finrag.ingest.parse import pages_path, read_pages
from finrag.ingest.sources import Source, load_manifest
from finrag.logging_utils import configure_logging, timed

logger = logging.getLogger("finrag.chunking.table_aware")

LIGATURES = {"\ufb01": "fi", "\ufb02": "fl"}
DASH_BEFORE_DIGIT = re.compile(r"(?<![\w.])([\u2013\u2212])(?=\d)")
MISSING_UNITS = "Units not stated"
FALLBACK_SECTION = "Overview"
STATEMENT_SECTION = "Financial statements"
_STATEMENT_RE = re.compile(
    r"(?i)\b(?:consolidated|unconsolidated|standalone)?\s*"
    r"(?:statement of profit (?:and|or) loss|profit and loss account|income statement|"
    r"statement of financial position|balance sheet|statement of cash flows?|"
    r"statement of changes in equity|statements? of operations|"
    r"statements? of comprehensive income)\b"
)


@dataclass(frozen=True)
class ImprovedChunk:
    chunk_id: str
    doc_id: str
    page: int
    chunk_type: str
    units: str
    scope: str
    section: str
    text: str
    search_text: str
    n_tokens: int


# -- pure helpers -----------------------------------------------------------
def normalize_for_search(text: str) -> str:
    """Ligatures -> ASCII, leading en dash/minus before a digit -> '-'."""
    for glyph, ascii_form in LIGATURES.items():
        text = text.replace(glyph, ascii_form)
    return DASH_BEFORE_DIGIT.sub("-", text)


def context_header(source: Source, page: int, section: str) -> str:
    """The provenance line prepended to both display and search text."""
    company = source.company or source.publisher or source.id
    report = source.report_label or source.title
    period = source.period or "period unknown"
    return f"[{company} | {report} | {period} | page {page} | {section or 'body'}]"


def guess_scope(text: str) -> str:
    """Consolidated/unconsolidated from a page or table title; otherwise unknown."""
    lowered = text.lower()
    if "unconsolidated" in lowered or "standalone" in lowered:
        return "unconsolidated"
    if "consolidated" in lowered:
        return "consolidated"
    return "unknown"


def _joined_row(row: Any) -> str:
    return " | ".join(" ".join(str(cell or "").split()) for cell in row)


def statement_title(page_text: str, cached_title: str) -> str:
    """Prefer a named statement line (including a 2-3 line wrap) over a weak cached title."""
    lines = [" ".join(line.split()) for line in page_text.splitlines() if line.strip()]
    for size in (1, 2, 3):
        for index in range(len(lines) - size + 1):
            compact = " ".join(lines[index : index + size])
            if len(compact) > 140:
                continue
            match = _STATEMENT_RE.search(compact)
            if match:
                return match.group(0).strip().title()
    return cached_title


def table_body(record: dict) -> tuple[str, str, str, list[str]]:
    """Return (title, units, header row, data rows) for one cached table."""
    rows = [tuple(row) for row in record.get("rows", []) if row]
    title = str(record.get("title") or "Table").strip() or "Table"
    units = str(record.get("units") or MISSING_UNITS).strip() or MISSING_UNITS
    header = _joined_row(rows[0]) if rows else ""
    data = [_joined_row(row) for row in rows[1:]]
    return title, units, header, data


def pack_units(
    units: list[str], prefix: str, tokenizer: TokenCounter, *, target: int, limit: int, overlap: int
) -> list[str]:
    """Pack whole lines into token-budgeted parts, repeating ``prefix`` in each part."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    prefix_tokens = tokenizer.count(prefix)
    parts: list[str] = []
    current: list[str] = []
    current_tokens = prefix_tokens

    def flush() -> None:
        if current:
            parts.append("\n".join(current))

    # Reserve room for the carried overlap so prefix + overlap + split part <= limit.
    room = max(1, limit - prefix_tokens - overlap - 1)
    for unit in units:
        pieces = (
            tokenizer.split(unit, room)
            if tokenizer.count(unit) > room
            else [unit]
        )
        for piece in pieces:
            size = tokenizer.count(piece) + 1  # one separator newline
            if current and current_tokens + size > target:
                flush()
                carried: list[str] = []
                used = 0
                for previous in reversed(current):
                    cost = tokenizer.count(previous) + 1
                    if used + cost > overlap:
                        break
                    carried.insert(0, previous)
                    used += cost
                current, current_tokens = carried, prefix_tokens + used
            current.append(piece)
            current_tokens += size
    flush()
    return parts


def overlaps(bbox_a: tuple[float, float, float, float], bbox_b: tuple[float, float, float, float]) -> bool:
    """True when two PDF bboxes intersect (a small tolerance avoids edge touches)."""
    return not (
        bbox_a[2] <= bbox_b[0] + 1
        or bbox_b[2] <= bbox_a[0] + 1
        or bbox_a[3] <= bbox_b[1] + 1
        or bbox_b[3] <= bbox_a[1] + 1
    )


def page_blocks(
    pdf_path: Path,
    page_no: int,
    table_bboxes: list[tuple[float, float, float, float]],
    *,
    font_headings: bool = True,
) -> list[tuple[str, bool]]:
    """PyMuPDF text blocks excluding table areas, labelled as heading or body.

    ``font_headings=False`` keeps the historical heuristic used for section
    diagnostics; the default uses span sizes above the page's median body size.
    """
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        page = doc.load_page(page_no - 1)
        raw = page.get_text("dict")
        sizes = [
            float(span["size"])
            for block in raw["blocks"]
            if block.get("type") == 0
            for line in block.get("lines", [])
            for span in line.get("spans", [])
        ]
        body_size = statistics.median(sizes) if sizes else 10.0
        blocks: list[tuple[str, bool]] = []
        for block in raw["blocks"]:
            if block.get("type") != 0:
                continue
            bbox = tuple(float(value) for value in block["bbox"])
            if any(overlaps(bbox, table_bbox) for table_bbox in table_bboxes):
                continue
            text = "\n".join(
                "".join(str(span["text"]) for span in line.get("spans", []))
                for line in block.get("lines", [])
            ).strip()
            if not text:
                continue
            sizes_here = [
                float(span["size"])
                for line in block.get("lines", [])
                for span in line.get("spans", [])
            ]
            is_heading = (
                font_headings
                and bool(sizes_here)
                and max(sizes_here) > body_size * 1.1
                and len(text) <= 160
            )
            blocks.append((text, is_heading))
        return blocks


def _clean_label(text: str) -> str:
    """Normalise a detected heading/title to a short, non-empty section name."""
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    if not lines:
        return ""
    label = " ".join(lines[0].split())
    return label[:120]


def _is_running_header(text: str, source: Source, page_no: int) -> bool:
    """True for page-number/report-name fragments that are not real content."""
    compact = " ".join(str(text).split())
    if not compact:
        return True
    for phrase in (
        source.report_label,
        source.title,
        source.company,
        source.publisher,
        source.period,
    ):
        if phrase:
            compact = compact.replace(" ".join(str(phrase).split()), " ")
    return not re.sub(r"[\d\W]+", " ", compact, flags=re.UNICODE).strip()


_NUMERIC_CELL_RE = re.compile(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?")
_FINANCIAL_KEYWORDS = (
    "assets",
    "liabilities",
    "cash",
    "deposits",
    "equity",
    "revenue",
    "sales",
    "profit",
    "taxation",
    "mark-up",
    "income",
    "expenses",
    "investments",
    "financial position",
    "profit and loss",
    "balance sheet",
)


def _looks_like_statement_table(rows: list[list[Any]] | tuple[tuple[Any, ...], ...]) -> bool:
    """Separate real financial statements from tables merely titled like one."""
    numeric_rows = 0
    parts: list[str] = []
    for row in list(rows)[:8]:
        cells = [str(cell or "") for cell in row]
        parts.extend(cells)
        if sum(len(_NUMERIC_CELL_RE.findall(cell)) for cell in cells) >= 2:
            numeric_rows += 1
    blob = " ".join(parts).lower()
    return numeric_rows >= 3 and any(word in blob for word in _FINANCIAL_KEYWORDS)


def _is_real_section(section: str, source: Source, page: int) -> bool:
    section = re.sub(r"[\s\u00a0]+", " ", str(section or "")).strip().lower()
    if len(section) < 3 or section == "body":
        return False
    report = (source.report_label or source.title or "").strip().lower()
    company = (source.company or source.publisher or source.id or "").strip().lower()
    period = (source.period or "").strip().lower()
    running_header = f"{company} | {report} | {period} | page {page}"
    generic = {
        report,
        company,
        period,
        running_header,
        "table",
        "table of contents",
        "annual report",
        "form 10-k",
        f"annual report {page}",
        f"form {page}",
    }
    if section in generic:
        return False
    if "annual report" in section or "form 10-k" in section:
        return False
    if any(
        phrase in section
        for phrase in ("rupees in", "pkr in", "usd in", "rs. in", "in '000", "in \u2018000")
    ):
        return False
    if re.fullmatch(r"[\d\W_]+", section):
        return False
    if re.fullmatch(r"(?:[ivxlcdm]{1,6}|[a-z]-?\d*|appendix\s+[a-z0-9]+)", section):
        return False
    return not re.fullmatch(
        r"(?:20\d{2}|\d{1,2}\.\d+(?:\.\d+)*\.?|\(?rupees?[^)]*\)?)", section
    )


def _nearby_units(
    pdf_path: Path,
    page_no: int,
    bbox: tuple[float, float, float, float],
    page_text: str,
) -> str:
    """Closest units line above a table bbox; page-wide fallback only when needed."""
    import pymupdf

    candidates: list[tuple[float, float, str]] = []
    with pymupdf.open(pdf_path) as doc:
        page = doc.load_page(page_no - 1)
        for block in page.get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                text = " ".join(str(span["text"]) for span in line.get("spans", [])).strip()
                phrase = guess_units(text)
                if not phrase:
                    continue
                line_bbox = tuple(float(value) for value in line["bbox"])
                if line_bbox[3] > bbox[1] + 2:  # must sit above the table
                    continue
                horizontal = 0.0
                if line_bbox[2] < bbox[0]:
                    horizontal = bbox[0] - line_bbox[2]
                elif line_bbox[0] > bbox[2]:
                    horizontal = line_bbox[0] - bbox[2]
                distance = (bbox[1] - line_bbox[3]) + horizontal
                candidates.append((distance, line_bbox[3], phrase))
    if candidates:
        return sorted(candidates, key=lambda item: (item[0], -item[1], item[2]))[0][2]
    return guess_units(page_text)


# -- document build ---------------------------------------------------------
def improved_fingerprint(settings: Settings, doc_ids: list[str]) -> str:
    digest = hashlib.sha256()
    for doc_id in sorted(doc_ids):
        for path in (pages_path(settings, doc_id), tables_path(settings, doc_id)):
            digest.update(doc_id.encode())
            if path.exists():
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    cfg = {**settings.chunking.model_dump(), "embedding": settings.models.embedding}
    # Stage 5b: units recovery and section labelling changed the build logic.
    digest.update(b"stage5b-units-sections-v10")
    digest.update(json.dumps(cfg, sort_keys=True).encode())
    return digest.hexdigest()[:16]


def chunks_path_improved(settings: Settings) -> Path:
    return settings.processed_dir / "chunks_improved.jsonl"


def _make_chunk(
    source: Source,
    doc_id: str,
    page: int,
    suffix: str,
    chunk_type: str,
    units: str,
    scope: str,
    section: str,
    body: str,
    tokenizer: TokenCounter,
) -> ImprovedChunk:
    header = context_header(source, page, section)
    raw_text = f"{header}\n{body}"
    search_text = f"{header}\n{normalize_for_search(body)}"
    return ImprovedChunk(
        chunk_id=f"{doc_id}:p{page:04d}:{suffix}",
        doc_id=doc_id,
        page=page,
        chunk_type=chunk_type,
        units=units,
        scope=scope,
        section=section,
        text=raw_text,
        search_text=search_text,
        n_tokens=tokenizer.count(search_text),
    )


def build_document_chunks(
    source: Source,
    settings: Settings,
    tokenizer: TokenCounter,
    pdf_path: Path,
) -> list[ImprovedChunk]:
    """Build improved chunks for one document from cached pages + tables."""
    pages = {int(row["page"]): str(row.get("text") or "") for row in read_pages(pages_path(settings, source.id))}
    tables_by_page: dict[int, list[dict]] = {}
    table_file = tables_path(settings, source.id)
    if table_file.exists():
        for record in read_tables(table_file):
            tables_by_page.setdefault(int(record["page"]), []).append(record)

    cfg = settings.chunking
    chunks: list[ImprovedChunk] = []
    last_section = FALLBACK_SECTION
    last_statement_units = MISSING_UNITS
    for page_no in sorted(pages):
        if not pages[page_no].strip():
            continue
        page_tables = sorted(
            tables_by_page.get(page_no, []),
            key=lambda row: (float(row["bbox"][1]), float(row["bbox"][0])),
        )
        bboxes = [tuple(float(value) for value in row["bbox"]) for row in page_tables]
        blocks = [
            (text, is_heading)
            for text, is_heading in page_blocks(pdf_path, page_no, bboxes, font_headings=True)
            if not _is_running_header(text, source, page_no)
        ]

        # Group narrative blocks by the nearest larger-font heading, carrying the
        # last real section across pages that have no heading of their own.
        sections: list[tuple[str, list[str]]] = []
        current_section = last_section
        current_units: list[str] = []
        for text, is_heading in blocks:
            if is_heading:
                candidate = _clean_label(text)
                if _is_real_section(candidate, source, page_no):
                    if current_units:
                        sections.append((current_section, current_units))
                        current_units = []
                    current_section = candidate
                    last_section = candidate
                    continue
            current_units.append(text)
        if current_units:
            sections.append((current_section, current_units))

        for section, units in sections:
            header = context_header(source, page_no, section)
            for part in pack_units(
                units,
                header,
                tokenizer,
                target=cfg.improved_target_tokens,
                limit=cfg.table_max_tokens,
                overlap=cfg.improved_overlap_tokens,
            ):
                chunks.append(
                    _make_chunk(
                        source,
                        source.id,
                        page_no,
                        f"t{len(chunks):03d}",
                        "text",
                        MISSING_UNITS,
                        guess_scope(part),
                        section,
                        part,
                        tokenizer,
                    )
                )

        table_section = sections[-1][0] if sections else current_section
        for index, record in enumerate(page_tables):
            title, units, header_row, data_rows = table_body(record)
            rows = list(record.get("rows") or [])
            statement_on_page = statement_title(pages[page_no], "")
            is_statement = bool(
                _STATEMENT_RE.search(title)
                and statement_on_page
                and _looks_like_statement_table(rows)
            )
            if _STATEMENT_RE.search(title) and not is_statement:
                title = "Table"
            else:
                title = statement_title(pages[page_no], title)
            # Cached units can be empty for PyMuPDF tables whose "(Rupees in '000)"
            # marker sits outside the table bbox; recover the closest line above it,
            # then the table header, then the last real statement's units in this doc.
            if not str(record.get("units") or "").strip():
                header_blob = " ".join(
                    str(cell) for row in rows[:3] for cell in row if cell
                )
                units = (
                    guess_units(header_blob)
                    or _nearby_units(
                        pdf_path,
                        page_no,
                        tuple(float(value) for value in record["bbox"]),
                        pages[page_no],
                    )
                    or guess_units(pages[page_no])
                    or MISSING_UNITS
                )
            if is_statement and units == MISSING_UNITS:
                units = last_statement_units
            if is_statement and units != MISSING_UNITS:
                last_statement_units = units
            title_label = _clean_label(title)
            if _is_real_section(title_label, source, page_no):
                section = title_label
            elif is_statement:
                section = STATEMENT_SECTION
            else:
                section = table_section
            table_header = context_header(source, page_no, section)
            page_scope = guess_scope(f"{title}\n{pages[page_no][:600]}")
            # A malformed extraction can put a whole table in the first row. Repeating
            # that as a "header" would exhaust the budget before any data is added,
            # so demote oversized first rows to ordinary data rows.
            if header_row and tokenizer.count(header_row) > cfg.table_max_tokens // 4:
                data_rows = [header_row, *data_rows]
                header_row = ""
            heading_lines = [line for line in (title, units, header_row) if line]
            table_prefix = "\n".join([table_header, *heading_lines])
            for part_index, part in enumerate(
                pack_units(
                    data_rows,
                    table_prefix,
                    tokenizer,
                    target=cfg.table_max_tokens,
                    limit=cfg.table_max_tokens,
                    overlap=0,
                )
            ):
                body = "\n".join([*heading_lines, part])
                chunks.append(
                    _make_chunk(
                        source,
                        source.id,
                        page_no,
                        f"b{index:03d}p{part_index:02d}",
                        "table",
                        units,
                        page_scope,
                        section,
                        body,
                        tokenizer,
                    )
                )
    return chunks


def build_improved_chunks(
    settings: Settings,
    tokenizer: TokenCounter,
    *,
    only: list[str] | None = None,
    force: bool = False,
) -> list[ImprovedChunk]:
    """Resumable build of all improved chunks into chunks_improved.jsonl."""
    settings.ensure_dirs()
    manifest = load_manifest(settings.sources_path)
    sources = [
        source
        for source in manifest.documents
        if (only is None or source.id in only)
        and (settings.raw_dir / source.filename).exists()
        and pages_path(settings, source.id).exists()
    ]
    out = chunks_path_improved(settings)
    meta_path = settings.processed_dir / "chunks_improved.meta.json"
    fingerprint = improved_fingerprint(settings, [source.id for source in sources])
    if out.exists() and meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") == fingerprint:
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
            logger.info("skip improved chunking (%d chunks, fingerprint %s)", len(rows), fingerprint)
            return [ImprovedChunk(**row) for row in rows]

    all_chunks: list[ImprovedChunk] = []
    with timed(f"build improved chunks for {len(sources)} document(s)", logger) as t:
        for source in sources:
            pdf = settings.raw_dir / source.filename
            doc_chunks = build_document_chunks(source, settings, tokenizer, pdf)
            logger.info("%s: %d improved chunks", source.id, len(doc_chunks))
            all_chunks.extend(doc_chunks)

    # Fail loudly rather than silently indexing chunks the embedder would truncate.
    oversize = [chunk for chunk in all_chunks if chunk.n_tokens > settings.chunking.table_max_tokens]
    if oversize:
        example = oversize[0]
        raise RuntimeError(
            f"{len(oversize)} improved chunk(s) exceed {settings.chunking.table_max_tokens} "
            f"wordpieces; first: {example.chunk_id} ({example.n_tokens})"
        )

    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for chunk in all_chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    tmp.replace(out)
    meta_path.write_text(
        json.dumps(
            {
                "fingerprint": fingerprint,
                "documents": [source.id for source in sources],
                "n_chunks": len(all_chunks),
                "embedding_model": settings.models.embedding,
                "seconds": round(t.get("seconds", 0.0), 3),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return all_chunks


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
    from finrag.chunking.tokenizer import WordPieceTokenizer

    tokenizer = WordPieceTokenizer.load(
        settings.models.embedding, max_seq_length=settings.models.embedding_max_seq_length
    )
    chunks = build_improved_chunks(settings, tokenizer, only=args.only, force=args.force)
    print(f"improved chunks: {len(chunks)} -> {chunks_path_improved(settings)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
