"""Idempotent, resumable downloader for the public corpus.

Design notes
------------
* Only documents with ``status: ready`` in ``data/sources.yaml`` are fetched.
  ``pending_confirmation`` and ``blocked`` entries are reported, never guessed.
* Every completed download is hashed (sha256) and recorded in
  ``data/raw/manifest.lock.json``. Re-running skips anything already verified.
* Interrupted transfers resume from a ``.part`` file with an HTTP Range request.
* If the server refuses scripted access (401/403/429, or HTML instead of a PDF) we
  stop, print manual instructions and mark the source blocked. No header spoofing.
* After download the first ``verify_pages`` pages are checked for the expected
  keywords and the page count is compared with ``min_pages``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from finrag.config import Settings, load_settings
from finrag.ingest.sources import BLOCKED, PENDING, READY, Source, SourceManifest, load_manifest
from finrag.logging_utils import configure_logging, timed

logger = logging.getLogger("finrag.download")

CHUNK_BYTES = 1 << 20  # 1 MiB
PDF_MAGIC = b"%PDF"
HASH_MISMATCH = "hash_mismatch"


# --------------------------------------------------------------------------- #
# pure helpers (unit-tested)
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    """Streaming sha256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def looks_like_pdf(head: bytes | None, content_type: str | None = None) -> bool:
    """True when the payload starts with the PDF magic number.

    Some servers lie about ``Content-Type``, so magic bytes are authoritative and
    ``content_type`` is only accepted as a documented fallback for future use.
    """
    return bool(head is not None and head.startswith(PDF_MAGIC))


def cover_matches(text: str, keywords: tuple[str, ...]) -> bool:
    """Case-insensitive check that all keywords appear in the cover text."""
    if not keywords:
        return True
    haystack = " ".join(text.lower().split())
    return all(keyword.lower() in haystack for keyword in keywords)


def format_bytes(num: int) -> str:
    size = float(num)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


# --------------------------------------------------------------------------- #
# manifest lock
# --------------------------------------------------------------------------- #
def read_lock(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"documents": {}}
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    payload.setdefault("documents", {})
    return payload


def write_lock(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    tmp.replace(path)


def is_current(entry: dict[str, Any] | None, path: Path) -> bool:
    """A download is current when file exists and its sha256 matches the lock."""
    if not entry or not path.exists():
        return False
    expected = entry.get("sha256")
    if not expected:
        return False
    return sha256_file(path) == expected


# --------------------------------------------------------------------------- #
# transfer
# --------------------------------------------------------------------------- #
@dataclass
class DownloadResult:
    doc_id: str
    status: str  # downloaded | skipped | blocked | failed | pending
    path: str | None = None
    sha256: str | None = None
    bytes: int | None = None
    pages: int | None = None
    verified: bool | None = None
    message: str = ""


def _fetch(source: Source, dest: Path, settings: Settings) -> tuple[str, str]:
    """Download ``source.url`` to ``dest`` resumably. Returns (status, message)."""
    part = dest.with_suffix(dest.suffix + ".part")
    headers = {"User-Agent": settings.ingest.user_agent, "Accept": "application/pdf,*/*"}

    offset = part.stat().st_size if part.exists() else 0
    if offset:
        headers["Range"] = f"bytes={offset}-"
        logger.info("resuming %s at %s", source.id, format_bytes(offset))

    last_error = ""
    for attempt in range(1, settings.ingest.retries + 1):
        try:
            with requests.get(
                source.url,
                headers=headers,
                stream=True,
                timeout=settings.ingest.timeout_s,
                allow_redirects=True,
            ) as response:
                if response.status_code in {401, 403, 429}:
                    return BLOCKED, (
                        f"HTTP {response.status_code} {response.reason} from {source.url}. "
                        "The server refuses automated access; download manually (see below)."
                    )
                if response.status_code == 416 and offset:
                    logger.warning("server rejected resume range for %s; restarting", source.id)
                    part.unlink(missing_ok=True)
                    offset = 0
                    headers.pop("Range", None)
                    continue
                if response.status_code == 206 and offset:
                    mode = "ab"
                elif response.status_code == 200:
                    mode = "wb"
                    offset = 0
                else:
                    return "failed", (
                        f"HTTP {response.status_code} {response.reason} from {source.url} "
                        f"(attempt {attempt}/{settings.ingest.retries})"
                    )

                content_type = response.headers.get("Content-Type", "")
                first = next(response.iter_content(CHUNK_BYTES), b"")
                if not looks_like_pdf(first):
                    snippet = first[:200].decode("utf-8", errors="replace")
                    return BLOCKED, (
                        f"expected a PDF but got {content_type or 'unknown content-type'} "
                        f"from {source.url}. First bytes: {snippet!r}"
                    )

                downloaded = offset
                with part.open(mode) as handle:
                    handle.write(first)
                    downloaded += len(first)
                    for chunk in response.iter_content(CHUNK_BYTES):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if downloaded % (20 * CHUNK_BYTES) < CHUNK_BYTES:
                            logger.info("%s %s", source.id, format_bytes(downloaded))
                part.replace(dest)
                return "downloaded", f"{format_bytes(downloaded)} -> {dest.name}"
        except requests.RequestException as exc:  # network error: retry with backoff
            last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "%s attempt %d/%d failed: %s",
                source.id,
                attempt,
                settings.ingest.retries,
                last_error,
            )
            if attempt < settings.ingest.retries:
                time.sleep(settings.ingest.backoff_s * attempt)
    return "failed", last_error or "unknown download failure"


def verify_pdf(path: Path, source: Source, settings: Settings) -> tuple[int, bool, str]:
    """Check page count, pinned page count and cover keywords.

    Returns ``(pages, verified, message)``. The keyword window is
    ``source.verify_pages`` when set, otherwise ``settings.ingest.verify_pages``.
    """
    import pymupdf

    window = source.verify_pages or settings.ingest.verify_pages
    try:
        with pymupdf.open(path) as doc:
            pages = doc.page_count
            cover = "\n".join(
                doc.load_page(i).get_text("text") for i in range(min(window, pages))
            )
    except Exception as exc:
        return 0, False, f"cannot open PDF: {type(exc).__name__}: {exc}"

    problems: list[str] = []
    if pages < max(source.min_pages, settings.ingest.min_pages):
        problems.append(
            f"page_count {pages} < expected minimum "
            f"{max(source.min_pages, settings.ingest.min_pages)}"
        )
    if source.expected_pages is not None and pages != source.expected_pages:
        problems.append(f"page_count {pages} != pinned {source.expected_pages}")
    if source.cover_keywords and not cover_matches(cover, source.cover_keywords):
        preview = " ".join(cover.split())[:200]
        problems.append(
            f"cover text (pages 1-{window}) missing {list(source.cover_keywords)}; got: {preview!r}"
        )
    if problems:
        return pages, False, "; ".join(problems)
    return pages, True, f"page count {pages} and cover text (pages 1-{window}) match"


def manual_instructions(source: Source, dest: Path) -> str:
    return (
        "\n"
        "  MANUAL DOWNLOAD REQUIRED\n"
        f"  document : {source.title}\n"
        f"  url      : {source.url}\n"
        f"  save as  : {dest}\n"
        "  Open the URL in a normal browser, save the PDF to that exact path, then re-run\n"
        "  `make download`. The file will be hashed and verified; nothing is uploaded.\n"
        "  Do not work around access controls (no 401/403/429 bypass, no header spoofing).\n"
    )


def download_source(
    source: Source,
    settings: Settings,
    *,
    force: bool = False,
    lock: dict[str, Any] | None = None,
) -> DownloadResult:
    if source.status != READY:
        return DownloadResult(
            doc_id=source.id,
            status="pending",
            message=f"status={source.status}; not downloaded until the user confirms a source",
        )
    if not source.url:
        return DownloadResult(doc_id=source.id, status="pending", message="no url configured")

    dest = settings.raw_dir / source.filename
    entry = (lock or {}).get("documents", {}).get(source.id)
    if not force and is_current(entry, dest):
        digest = entry["sha256"]
        if source.expected_sha256 and digest != source.expected_sha256:
            message = (
                f"local file sha256 {digest} does not match the manifest pin "
                f"{source.expected_sha256}; refusing to use it. Re-download with "
                "`make download ARGS=--force` only after confirming the source."
            )
            logger.error("%s %s", source.id, message)
            return DownloadResult(
                doc_id=source.id,
                status=HASH_MISMATCH,
                sha256=digest,
                bytes=dest.stat().st_size,
                verified=False,
                message=message,
            )
        logger.info(
            "skip %s (sha256 matches lock, %s)", source.id, format_bytes(dest.stat().st_size)
        )
        return DownloadResult(
            doc_id=source.id,
            status="skipped",
            path=str(dest),
            sha256=entry["sha256"],
            bytes=dest.stat().st_size,
            pages=entry.get("pages"),
            verified=entry.get("verified"),
            message="already downloaded and verified",
        )

    with timed(f"download {source.id}", logger) as t:
        status, message = _fetch(source, dest, settings)
    if status != "downloaded":
        result = DownloadResult(doc_id=source.id, status=status, message=message)
        if lock is not None:
            lock["documents"][source.id] = {
                **asdict(result),
                "url": source.url,
                "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "seconds": round(t.get("seconds", 0.0), 3),
            }
        return result

    pages, verified, verify_message = verify_pdf(dest, source, settings)
    digest = sha256_file(dest)
    size = dest.stat().st_size

    if source.expected_sha256 and digest != source.expected_sha256:
        rejected = dest.with_suffix(dest.suffix + ".rejected")
        dest.replace(rejected)
        message = (
            f"sha256 mismatch: manifest pins {source.expected_sha256}, server served "
            f"{digest}. The file was moved to {rejected.name} and will NOT be used. "
            "The URL now serves a different file - confirm the source before re-running."
        )
        logger.error("%s %s", source.id, message)
        result = DownloadResult(
            doc_id=source.id,
            status=HASH_MISMATCH,
            sha256=digest,
            bytes=size,
            pages=pages,
            verified=False,
            message=message,
        )
        if lock is not None:
            lock["documents"][source.id] = {
                **asdict(result),
                "url": source.url,
                "status": "needs_review",
                "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        return result

    result = DownloadResult(
        doc_id=source.id,
        status="downloaded",
        path=str(dest),
        sha256=digest,
        bytes=size,
        pages=pages,
        verified=verified,
        message=f"{message}; {verify_message}",
    )
    if not verified:
        logger.error("%s verification FAILED: %s", source.id, verify_message)
        print(manual_instructions(source, dest), file=sys.stderr)

    if lock is not None:
        lock["documents"][source.id] = {
            "doc_id": source.id,
            "title": source.title,
            "url": source.url,
            "filename": source.filename,
            "status": "downloaded",
            "sha256": digest,
            "bytes": size,
            "pages": pages,
            "verified": verified,
            "verification": verify_message,
            "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "seconds": round(t.get("seconds", 0.0), 3),
        }
    return result


def run_downloads(
    settings: Settings,
    manifest: SourceManifest,
    *,
    only: list[str] | None = None,
    force: bool = False,
) -> list[DownloadResult]:
    settings.ensure_dirs()
    lock = read_lock(settings.manifest_path)
    results: list[DownloadResult] = []

    for source in manifest.documents:
        if only and source.id not in only:
            continue
        if source.status == PENDING:
            logger.warning("%s: %s", source.id, source.notes or "awaiting user confirmation")
            results.append(DownloadResult(doc_id=source.id, status="pending", message=source.notes))
            continue
        if source.status == BLOCKED:
            logger.error("%s is blocked: %s", source.id, source.notes)
            print(manual_instructions(source, settings.raw_dir / source.filename), file=sys.stderr)
            results.append(DownloadResult(doc_id=source.id, status="blocked", message=source.notes))
            continue

        result = download_source(source, settings, force=force, lock=lock)
        results.append(result)
        if result.status == BLOCKED:
            print(manual_instructions(source, settings.raw_dir / source.filename), file=sys.stderr)
        if result.verified is False:
            lock["documents"].setdefault(result.doc_id, {})["status"] = "needs_review"
        write_lock(settings.manifest_path, lock)
        if result.status == HASH_MISMATCH:
            logger.error(
                "%s: stopping the run because the pinned hash did not match (%s)",
                result.doc_id,
                result.message,
            )
            break

    write_lock(settings.manifest_path, lock)
    return results


def summarise(results: list[DownloadResult]) -> str:
    lines = ["", f"{'doc':22} {'status':13} {'pages':>5} {'size':>10}  verified  message"]
    for res in results:
        size = format_bytes(res.bytes) if res.bytes else "-"
        pages = str(res.pages) if res.pages is not None else "-"
        verified = {True: "yes", False: "NO", None: "-"}[res.verified]
        lines.append(
            f"{res.doc_id:22} {res.status:13} {pages:>5} {size:>10}  {verified:8}  {res.message}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download the public corpus (idempotent).")
    parser.add_argument("--only", nargs="*", default=None, help="restrict to these doc ids")
    parser.add_argument("--force", action="store_true", help="re-download even if the lock matches")
    parser.add_argument("--config", default=None, help="alternative config.yaml")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    configure_logging(settings.project.log_level)
    manifest = load_manifest(settings.sources_path)
    results = run_downloads(settings, manifest, only=args.only, force=args.force)
    print(summarise(results))
    failures = [r for r in results if r.status in {"failed", HASH_MISMATCH} or r.verified is False]
    if failures:
        logger.error("%d document(s) need attention", len(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
