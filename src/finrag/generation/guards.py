"""Stage 7c deterministic abstention guards.

Pure parsing helpers live here so they can be unit-tested without a model, an index
or the network. The only I/O is :func:`load_period_end_dates`, which reads the public
source manifest cached by path.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# "Annual Report 2025" is a document label, not the period being asked about. Strip
# the whole title span so the year inside it cannot trigger the guard.
_TITLE_YEAR_RE = re.compile(
    r"\b(?:annual|interim|quarterly|semi[- ]annual)\s+report\b"
    r"(?:\s+(?:for|of|as\s+at|dated))?"
    r"[^.?!;,]*?(?:FY\s*'?|fiscal\s+year\s+)?((?:19|20)\d{2})\b"
    r"|\b(?:FY\s*'?|fiscal\s+year\s+)?((?:19|20)\d{2})\s+"
    r"(?:annual|interim|quarterly)\s+report\b",
    re.IGNORECASE,
)

_MONTH = (
    r"(?:January|February|March|April|May|June|July|August|September|October|"
    r"November|December|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?"
)
_PERIOD_TOKEN_RE = re.compile(
    r"\b(?P<fy>FY\s*'?\d{4}\b|FY\s*'?\d{2}\b)"
    rf"|\b(?P<full>{_MONTH}\s+\d{{1,2}},?\s+(?:19|20)\d{{2}}"
    rf"|\d{{1,2}}\s+{_MONTH}\s*,?\s+(?:19|20)\d{{2}})"
    r"|\b(?P<bare>(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_DATE_FORMATS = ("%B %d %Y", "%b %d %Y", "%d %B %Y", "%d %b %Y")


def period_end_dates_from_manifest(payload: Mapping[str, Any]) -> dict[str, date]:
    """doc_id -> period end date from a parsed ``sources.yaml`` mapping."""
    result: dict[str, date] = {}
    for document in payload.get("documents") or []:
        if not isinstance(document, Mapping):
            continue
        doc_id = document.get("id")
        raw = document.get("period_end_date")
        if not doc_id or raw in (None, ""):
            continue
        try:
            result[str(doc_id)] = date.fromisoformat(str(raw).strip())
        except ValueError as exc:
            raise ValueError(
                f"invalid period_end_date for {doc_id!r}: {raw!r} ({type(exc).__name__}: {exc})"
            ) from exc
    return result


@lru_cache(maxsize=8)
def load_period_end_dates(path: str | Path) -> dict[str, date]:
    """Load period end dates from a source manifest, cached by path."""
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise ValueError(f"source manifest {path} is not a mapping")
    return period_end_dates_from_manifest(payload)


def _year_end(year: int, reference: date | None) -> date:
    """Period end for a bare year: the document's own month/day where possible."""
    if reference is None:
        return date(year, 12, 31)
    try:
        return date(year, reference.month, reference.day)
    except ValueError:  # 29 February in a non-leap year
        return date(year, reference.month, reference.day - 1)


def _parse_full_date(token: str) -> date | None:
    from datetime import datetime

    cleaned = " ".join(token.replace(",", " ").split()).replace("Sept", "Sep")
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def question_period_dates(question: str, reference: date | None = None) -> list[date]:
    """All period dates a question asks about, sorted and de-duplicated.

    Handles ``FY2027``, ``FY27``, bare ``2026``, ``June 30, 2027`` and
    ``year ending ...`` forms. Report-title years are ignored. A bare year or FY
    label inherits the report's month/day (``reference``), fiscal 2025 of a June
    report therefore ends 2025-06-30, not 2025-12-31.
    """
    cleaned = _TITLE_YEAR_RE.sub(" ", str(question or ""))
    dates: set[date] = set()
    for match in _PERIOD_TOKEN_RE.finditer(cleaned):
        if match.group("full"):
            parsed = _parse_full_date(match.group("full"))
            if parsed is not None:
                dates.add(parsed)
            continue
        if match.group("fy"):
            digits = re.search(r"\d+", match.group("fy"))
            if digits is None:
                continue
            value = int(digits.group(0))
            if len(digits.group(0)) == 2:
                value += 2000 if value <= 49 else 1900
            dates.add(_year_end(value, reference))
            continue
        dates.add(_year_end(int(match.group("bare")), reference))
    return sorted(dates)


def date_guard_abstains(
    question: str, doc_id: str | None, period_end_dates: Mapping[str, date]
) -> bool:
    """True when any asked period lies after the document's period end date."""
    if doc_id is None:
        return False
    end = period_end_dates.get(str(doc_id))
    if end is None:
        return False
    return any(period > end for period in question_period_dates(question, end))
