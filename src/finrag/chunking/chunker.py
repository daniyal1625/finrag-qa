"""Deterministic, dependency-light chunking (pure functions).

Token counts use a documented heuristic (~4 characters per token) instead of a model
tokenizer: chunk boundaries must be reproducible without downloading anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from finrag.chunking.tokenizer import TokenCounter
from finrag.config import Settings, load_settings
from finrag.ingest.parse import pages_path, read_pages
from finrag.ingest.sources import load_manifest
from finrag.logging_utils import configure_logging, timed

logger = logging.getLogger("finrag.chunking")

CHARS_PER_TOKEN = 4.0
SENTENCE_RE = re.compile(r"(?<=[.!?;:])\s+")
SPACE_RE = re.compile(r"[ \t\u00a0]+")
WORD_RE = re.compile(r"\w+", re.UNICODE)

# Financial prose is full of abbreviations whose full stop is not a sentence end.
ABBREVIATIONS = (
    "Rs",
    "Mr",
    "Mrs",
    "Ms",
    "Dr",
    "No",
    "Nos",
    "Pvt",
    "Ltd",
    "Co",
    "Corp",
    "Inc",
    "St",
    "vs",
    "etc",
    "approx",
    "Fig",
    "Art",
    "Sec",
    "Vol",
    "p",
    "pp",
)
ABBREVIATION_RE = re.compile(r"\b(" + "|".join(ABBREVIATIONS) + r")\.\s+")
PROTECTED_DOT = "\u2024"  # one-dot leader: not matched by SENTENCE_RE


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    page: int
    text: str
    n_tokens: int

    @property
    def n_chars(self) -> int:
        return len(self.text)


def estimate_tokens(text: str) -> int:
    """Heuristic token count: ceil(chars / 4), 0 for empty text."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / CHARS_PER_TOKEN))


def normalize_text(text: str) -> str:
    """Collapse runs of spaces/tabs, keep paragraph breaks, trim blank edges."""
    lines = [SPACE_RE.sub(" ", line).strip() for line in text.replace("\r\n", "\n").split("\n")]
    cleaned: list[str] = []
    for line in lines:
        if not line and (not cleaned or not cleaned[-1]):
            continue  # drop leading and repeated blank lines
        cleaned.append(line)
    while cleaned and not cleaned[-1]:
        cleaned.pop()
    return "\n".join(cleaned)


def split_sentences(text: str) -> list[str]:
    """Split on sentence punctuation followed by whitespace.

    Abbreviations such as ``Rs.`` / ``Ltd.`` and decimal points do not end a sentence.
    Never returns empty strings.
    """
    stripped = text.strip()
    if not stripped:
        return []
    protected = ABBREVIATION_RE.sub(lambda match: f"{match.group(1)}{PROTECTED_DOT} ", stripped)
    parts = [part for part in SENTENCE_RE.split(protected) if part.strip()]
    return [part.replace(PROTECTED_DOT, ".").strip() for part in parts]


def repeated_line_keys(
    pages: Iterable[str], *, min_pages: int = 3, max_chars: int = 80
) -> set[str]:
    """Short lines (headers/footers/page numbers) appearing on many pages."""
    counter: Counter[str] = Counter()
    page_list = list(pages)
    for text in page_list:
        seen_on_page: set[str] = set()
        for line in text.split("\n"):
            key = " ".join(line.split()).lower()
            if not key or len(key) > max_chars or key.isdigit():
                continue
            if key not in seen_on_page:
                counter[key] += 1
                seen_on_page.add(key)
    threshold = max(min_pages, math.ceil(len(page_list) * 0.5)) if len(page_list) > 1 else min_pages
    return {line for line, count in counter.items() if count >= threshold}


def strip_repeated_lines(text: str, keys: set[str]) -> str:
    kept = [line for line in text.split("\n") if " ".join(line.split()).lower() not in keys]
    return "\n".join(kept).strip()


def chunk_text(
    text: str,
    *,
    target_tokens: int,
    max_tokens: int,
    overlap_tokens: int,
    tokenizer: TokenCounter | None = None,
) -> list[str]:
    """Greedy sentence packing with token-budgeted overlap.

    Guarantees: no chunk exceeds ``max_tokens`` (long sentences are hard-split),
    chunks are non-empty, and the same input always yields the same output. When a
    real wordpiece tokenizer is supplied it replaces the chars/4 test heuristic.
    """
    if target_tokens <= 0 or max_tokens < target_tokens:
        raise ValueError("require 0 < target_tokens <= max_tokens")
    if overlap_tokens >= target_tokens:
        raise ValueError("overlap_tokens must be < target_tokens")

    count = tokenizer.count if tokenizer is not None else estimate_tokens
    sentences = split_sentences(normalize_text(text))
    if not sentences:
        return []

    max_chars = int(max_tokens * CHARS_PER_TOKEN)
    units: list[str] = []
    for sentence in sentences:
        if count(sentence) <= max_tokens:
            units.append(sentence)
            continue
        if tokenizer is not None:
            units.extend(tokenizer.split(sentence, max_tokens))
            continue
        for start in range(0, len(sentence), max_chars):
            piece = sentence[start : start + max_chars].strip()
            if piece:
                units.append(piece)

    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for unit in units:
        unit_tokens = count(unit)
        if current and current_tokens + unit_tokens > target_tokens:
            chunks.append(" ".join(current))
            current, current_tokens = _carry_overlap(current, overlap_tokens, count)
            # Keep the hard cap even when overlap + a long unit would exceed it.
            while current and current_tokens + unit_tokens > max_tokens:
                dropped = current.pop(0)
                current_tokens -= count(dropped)
        current.append(unit)
        current_tokens += unit_tokens

    if current:
        chunks.append(" ".join(current))

    if tokenizer is None:
        return chunks
    capped: list[str] = []
    for chunk in chunks:
        if count(chunk) <= max_tokens:
            capped.append(chunk)
        else:
            capped.extend(tokenizer.split(chunk, max_tokens))
    return capped


def _carry_overlap(
    sentences: list[str], overlap_tokens: int, count: Callable[[str], int]
) -> tuple[list[str], int]:
    """Take trailing sentences worth <= overlap_tokens as the next chunk's prefix."""
    carried: list[str] = []
    used = 0
    for sentence in reversed(sentences):
        tokens = count(sentence)
        if used + tokens > overlap_tokens:
            break
        carried.insert(0, sentence)
        used += tokens
    return carried, used


def chunk_pages(
    doc_id: str,
    pages: list[dict],
    *,
    target_tokens: int,
    max_tokens: int,
    overlap_tokens: int,
    min_chunk_chars: int = 0,
    drop_repeated_headers: bool = True,
    tokenizer: TokenCounter | None = None,
) -> list[Chunk]:
    """Chunk each page independently so every citation has an exact page number."""
    texts = [normalize_text(str(page.get("text", ""))) for page in pages]
    keys = repeated_line_keys(texts) if drop_repeated_headers else set()
    count = tokenizer.count if tokenizer is not None else estimate_tokens

    chunks: list[Chunk] = []
    for page, text in zip(pages, texts, strict=True):
        page_no = int(page.get("page", 0))
        cleaned = strip_repeated_lines(text, keys) if keys else text
        for index, chunk_body in enumerate(
            chunk_text(
                cleaned,
                target_tokens=target_tokens,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
                tokenizer=tokenizer,
            )
        ):
            if len(chunk_body) < min_chunk_chars:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}:p{page_no:04d}:c{index:03d}",
                    doc_id=doc_id,
                    page=page_no,
                    text=chunk_body,
                    n_tokens=count(chunk_body),
                )
            )
    return chunks


def chunks_path(settings: Settings) -> Path:
    return settings.processed_dir / "chunks.jsonl"


def write_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_chunks(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"chunks file not found: {path} (run `make index`)")
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def chunks_fingerprint(doc_ids: list[str], settings: Settings) -> str:
    """Fingerprint of the chunking inputs: parsed page files + chunk settings."""
    digest = hashlib.sha256()
    for doc_id in sorted(doc_ids):
        path = pages_path(settings, doc_id)
        digest.update(doc_id.encode())
        if path.exists():
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    cfg = settings.chunking.model_dump()
    digest.update(settings.models.embedding.encode())
    digest.update(json.dumps(cfg, sort_keys=True).encode())
    return digest.hexdigest()[:16]


def build_all_chunks(
    settings: Settings, *, force: bool = False, tokenizer: TokenCounter | None = None
) -> list[Chunk]:
    settings.ensure_dirs()
    manifest = load_manifest(settings.sources_path)
    docs = [src.id for src in manifest.documents if pages_path(settings, src.id).exists()]
    if not docs:
        raise FileNotFoundError(
            f"no parsed pages in {settings.processed_dir}; run `make parse` first"
        )

    out = chunks_path(settings)
    meta_path = settings.processed_dir / "chunks.meta.json"
    fingerprint = chunks_fingerprint(docs, settings)
    if out.exists() and meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") == fingerprint:
            chunks = [Chunk(**row) for row in read_chunks(out)]
            logger.info("skip chunking (%d chunks, fingerprint %s)", len(chunks), fingerprint)
            return chunks

    with timed(f"chunk {len(docs)} document(s)", logger) as t:
        all_chunks: list[Chunk] = []
        for doc_id in docs:
            pages = read_pages(pages_path(settings, doc_id))
            doc_chunks = chunk_pages(
                doc_id,
                pages,
                target_tokens=settings.chunking.target_tokens,
                max_tokens=settings.chunking.max_tokens,
                overlap_tokens=settings.chunking.overlap_tokens,
                min_chunk_chars=settings.chunking.min_chunk_chars,
                drop_repeated_headers=settings.chunking.drop_repeated_headers,
                tokenizer=tokenizer,
            )
            logger.info("%s: %d pages -> %d chunks", doc_id, len(pages), len(doc_chunks))
            all_chunks.extend(doc_chunks)

    write_chunks(all_chunks, out)
    meta_path.write_text(
        json.dumps(
            {
                "fingerprint": fingerprint,
                "documents": docs,
                "n_chunks": len(all_chunks),
                "settings": settings.chunking.model_dump(),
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
    parser = argparse.ArgumentParser(description="Split parsed pages into overlapping chunks.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--config", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    configure_logging(settings.project.log_level)
    from finrag.chunking.tokenizer import WordPieceTokenizer

    tokenizer = WordPieceTokenizer.load(
        settings.models.embedding,
        max_seq_length=settings.models.embedding_max_seq_length,
    )
    chunks = build_all_chunks(settings, force=args.force, tokenizer=tokenizer)
    print(f"chunks: {len(chunks)} -> {chunks_path(settings)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
