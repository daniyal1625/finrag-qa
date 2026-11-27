"""Typed access to ``data/sources.yaml``.

The corpus manifest is data, not code: parsing/serialising it is pure and tested.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

READY = "ready"
PENDING = "pending_confirmation"
BLOCKED = "blocked"
VALID_STATUSES = {READY, PENDING, BLOCKED}


@dataclass(frozen=True)
class Source:
    id: str
    title: str
    filename: str
    status: str
    url: str | None = None
    publisher: str = ""
    company: str = ""
    report_label: str = ""
    period: str = ""
    kind: str = "unknown"
    market: str = ""
    min_pages: int = 1
    cover_keywords: tuple[str, ...] = ()
    notes: str = ""
    # Optional pins. ``None`` means "not pinned yet" (first download).
    expected_pages: int | None = None
    expected_sha256: str | None = None
    verify_pages: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_downloadable(self) -> bool:
        return self.status == READY and bool(self.url)

    @property
    def cover_text_hint(self) -> str:
        return " ".join(self.cover_keywords) or self.title


@dataclass(frozen=True)
class SourceManifest:
    documents: tuple[Source, ...]

    def get(self, doc_id: str) -> Source:
        for doc in self.documents:
            if doc.id == doc_id:
                return doc
        raise KeyError(f"unknown document id: {doc_id!r}")

    def by_status(self, status: str) -> tuple[Source, ...]:
        return tuple(doc for doc in self.documents if doc.status == status)


def parse_manifest(payload: dict[str, Any]) -> SourceManifest:
    """Validate and convert a decoded ``sources.yaml`` mapping."""
    if "documents" not in payload or not isinstance(payload["documents"], list):
        raise ValueError("sources file must contain a top-level 'documents' list")

    sources: list[Source] = []
    seen: set[str] = set()
    for index, raw in enumerate(payload["documents"]):
        if not isinstance(raw, dict):
            raise ValueError(f"documents[{index}] must be a mapping")
        for key in ("id", "title", "filename", "status"):
            if not raw.get(key):
                raise ValueError(f"documents[{index}] is missing required key {key!r}")
        status = str(raw["status"])
        if status not in VALID_STATUSES:
            raise ValueError(
                f"documents[{index}] has invalid status {status!r}; expected one of {sorted(VALID_STATUSES)}"
            )
        doc_id = str(raw["id"])
        if doc_id in seen:
            raise ValueError(f"duplicate document id {doc_id!r}")
        seen.add(doc_id)
        if status == READY and not raw.get("url"):
            raise ValueError(f"document {doc_id!r} is 'ready' but has no url")

        known = {
            "id",
            "title",
            "filename",
            "status",
            "url",
            "publisher",
            "company",
            "report_label",
            "period",
            "kind",
            "market",
            "min_pages",
            "cover_keywords",
            "notes",
            "expected_pages",
            "expected_sha256",
            "verify_pages",
        }
        expected_sha = raw.get("expected_sha256")
        sources.append(
            Source(
                id=doc_id,
                title=str(raw["title"]),
                filename=str(raw["filename"]),
                status=status,
                url=str(raw["url"]) if raw.get("url") else None,
                publisher=str(raw.get("publisher", "")),
                company=str(raw.get("company", "")),
                report_label=str(raw.get("report_label", "")),
                period=str(raw.get("period", "")),
                kind=str(raw.get("kind", "unknown")),
                market=str(raw.get("market", "")),
                min_pages=int(raw.get("min_pages", 1)),
                cover_keywords=tuple(str(k) for k in raw.get("cover_keywords", []) or []),
                notes=str(raw.get("notes", "")).strip(),
                expected_pages=int(raw["expected_pages"]) if raw.get("expected_pages") else None,
                expected_sha256=_clean_sha(expected_sha, doc_id),
                verify_pages=int(raw["verify_pages"]) if raw.get("verify_pages") else None,
                extra={k: v for k, v in raw.items() if k not in known},
            )
        )
    return SourceManifest(documents=tuple(sources))


def _clean_sha(value: Any, doc_id: str) -> str | None:
    """Validate an optional sha256 pin so a typo cannot silently disable pinning."""
    if value is None or str(value).strip() == "":
        return None
    digest = str(value).strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"document {doc_id!r} has an invalid expected_sha256: {value!r}")
    return digest


def load_manifest(path: Path | str) -> SourceManifest:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"sources manifest not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    return parse_manifest(payload)
