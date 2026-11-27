"""Display-only safety warnings for the Gradio demo.

Nothing in this module changes an answer, a score, a stored result, retrieval or
generation. It only decides whether the UI should add a visible caution next to
text that is shown verbatim.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Container, Iterable, Mapping, Sequence
from functools import lru_cache
from typing import Any

from finrag.config import Settings, load_settings
from finrag.eval.score import NumberCandidate, extract_number_candidates, number_in_text
from finrag.ingest.parse import pages_path, read_pages
from finrag.ingest.sources import load_manifest

UNSUPPORTED_FIGURE_WARNING = (
    "This figure was not found in the retrieved pages. Treat it as unverified."
)
POOR_TEXT_WARNING = (
    "The text of this page is poorly extracted (scanned). Check the page image."
)

# Calibrated on parsed pages only (no question labels): a repeated-word vocabulary
# built from the same document flags empty/image pages and OCR noise while leaving
# ordinary prose, including proper names, mostly above the line. See docs/decisions.md.
POOR_TEXT_THRESHOLD = 0.80
VOCAB_MIN_COUNT = 3

_WORD_RE = re.compile(r"[A-Za-z]{3,}")
# The scorer's value-form regex treats a trailing "." after a number as a numeric
# boundary (``2025.`` does not match ``2025``). Display-only grounding strips just
# that sentence punctuation, never a thousands separator or a decimal point.
_TRAILING_NUMBER_PUNCT_RE = re.compile(r"(?<=\d)[.,](?=\s|$)")


def alphabetic_tokens(text: Any) -> list[str]:
    """Lower-case alphabetic tokens of length >= 3 (pure, deterministic)."""
    return [match.group(0).lower() for match in _WORD_RE.finditer(str(text or ""))]


def build_document_vocabulary(
    page_texts: Iterable[Any], min_count: int = VOCAB_MIN_COUNT
) -> frozenset[str]:
    """Words seen at least ``min_count`` times in one document's parsed text."""
    counts: Counter[str] = Counter()
    for text in page_texts:
        counts.update(alphabetic_tokens(text))
    return frozenset(token for token, count in counts.items() if count >= min_count)


def page_text_quality(text: Any, vocabulary: Container[str]) -> float:
    """Share of length>=3 alphabetic tokens that recur in the document vocabulary.

    Empty or token-free pages score 0.0. Higher is cleaner.
    """
    tokens = alphabetic_tokens(text)
    if not tokens:
        return 0.0
    return sum(token in vocabulary for token in tokens) / len(tokens)


def is_poor_page(
    text: Any, vocabulary: Container[str], threshold: float = POOR_TEXT_THRESHOLD
) -> bool:
    """True when a page's parsed text falls below the calibrated threshold."""
    return page_text_quality(text, vocabulary) < threshold


def _fiscal_year_raw(answer_text: str, candidate: NumberCandidate) -> str | None:
    """Return a scorer candidate's raw year when it is written as a fiscal year.

    The scorer extracts ``25`` from ``FY25``. That is a year, not a bare figure, so
    the grounding check also accepts the same ``FY25`` spelling in a retrieved block.
    """
    raw = candidate.raw.strip()
    if re.fullmatch(r"(?:19|20)\d{2}", raw):
        return raw
    if re.fullmatch(r"\d{2}", raw) and re.search(
        r"\b(?:FY|fiscal\s+year)\s*'?" + re.escape(raw) + r"\b",
        answer_text,
        re.IGNORECASE,
    ):
        return raw
    return None


def _year_in_text(raw_year: str, text: str) -> bool:
    """True for the verbatim fiscal-year spelling or its expanded 4-digit form."""
    if re.search(
        r"\b(?:FY|fiscal\s+year)\s*'?" + re.escape(raw_year) + r"\b",
        text,
        re.IGNORECASE,
    ):
        return True
    if len(raw_year) == 2:
        expanded = f"20{int(raw_year):02d}"
        return number_in_text(text, float(expanded)) or bool(
            re.search(r"\bfy\s*" + expanded + r"\b", text, re.IGNORECASE)
        )
    return False


def unsupported_figure_warning(
    answer_text: Any,
    retrieved_texts: Sequence[Any],
    *,
    abstained: bool = False,
    value_field: Any = None,
) -> bool:
    """True when any scorer-v2 number candidate is absent from all retrieved blocks.

    Percentages and years are ordinary candidates here: they warn only when their
    own value forms (verbatim, comma-stripped or scale-shifted, via the scorer's
    ``number_in_text``) are absent. A fiscal-year spelling such as ``FY25`` is also
    accepted in a block, because the scorer extracts it as the candidate ``25``.
    Abstentions are always skipped.
    """
    if abstained:
        return False
    answer = str(answer_text or "")
    candidates = extract_number_candidates(answer, value_field)
    if not candidates:
        return False
    texts = [_TRAILING_NUMBER_PUNCT_RE.sub(" ", str(text or "")) for text in retrieved_texts]

    def grounded(candidate: NumberCandidate) -> bool:
        if any(number_in_text(text, candidate.number) for text in texts):
            return True
        year = _fiscal_year_raw(answer, candidate)
        return year is not None and any(_year_in_text(year, text) for text in texts)

    return any(not grounded(candidate) for candidate in candidates)


@lru_cache(maxsize=8)
def load_document_page_texts(doc_id: str) -> Mapping[int, str]:
    """Read one document's parsed pages once, keyed by 1-based PDF page."""
    settings = load_settings()
    path = pages_path(settings, doc_id)
    if not path.exists():
        return {}
    return {
        int(record["page"]): str(record.get("text") or "")
        for record in read_pages(path)
        if record.get("page") is not None
    }


@lru_cache(maxsize=8)
def load_document_vocabulary(doc_id: str) -> frozenset[str]:
    """Build the document-local vocabulary used by the page-quality check."""
    return build_document_vocabulary(load_document_page_texts(doc_id).values())


def page_text_quality_for(doc_id: str, page: Any) -> float | None:
    """Quality of a numbered page from an indexed document, or None if unknown."""
    try:
        page_number = int(page)
    except (TypeError, ValueError):
        return None
    text = load_document_page_texts(str(doc_id)).get(page_number)
    if text is None:
        return None
    return page_text_quality(text, load_document_vocabulary(str(doc_id)))


def page_has_poor_text(doc_id: Any, page: Any) -> bool:
    """True for a cited/searched page that should carry the scanned-page warning."""
    if doc_id in (None, ""):
        return False
    quality = page_text_quality_for(str(doc_id), page)
    return quality is not None and quality < POOR_TEXT_THRESHOLD


def poor_page_counts(settings: Settings | None = None) -> dict[str, int]:
    """Count below-threshold pages per document, in manifest order."""
    resolved = settings or load_settings()
    counts: dict[str, int] = {}
    for source in sorted(load_manifest(resolved.sources_path).documents, key=lambda row: row.id):
        texts = load_document_page_texts(source.id)
        vocabulary = build_document_vocabulary(texts.values())
        counts[source.id] = sum(
            is_poor_page(text, vocabulary) for text in texts.values()
        )
    return counts
