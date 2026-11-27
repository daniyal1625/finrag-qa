"""Print page-text quality calibration from parsed pages only.

No question labels, gold answers, stored results or LLM calls are used. The
score is document-relative repeated-word coverage; see finrag.ui.safety and
docs/decisions.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.config import load_settings
from finrag.ingest.parse import pages_path, read_pages
from finrag.ingest.sources import load_manifest
from finrag.ui.safety import (
    POOR_TEXT_THRESHOLD,
    build_document_vocabulary,
    page_text_quality,
)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))]


def preview(text: str, width: int = 120) -> str:
    return " ".join(text.split())[:width].encode("ascii", "replace").decode()


def main() -> int:
    settings = load_settings()
    documents = sorted(load_manifest(settings.sources_path).documents, key=lambda row: row.id)
    all_rows: list[tuple[float, str, int, str]] = []
    all_scores: list[float] = []

    print(
        f"Page-text quality = share of length>=3 alphabetic tokens recurring "
        f">=3 times in the same document; threshold={POOR_TEXT_THRESHOLD:.2f}"
    )
    for doc in documents:
        records = [(int(row["page"]), str(row.get("text") or "")) for row in read_pages(pages_path(settings, doc.id))]
        vocabulary = build_document_vocabulary(text for _, text in records)
        rows = [
            (page_text_quality(text, vocabulary), doc.id, page, text)
            for page, text in records
        ]
        scores = [row[0] for row in rows]
        all_scores.extend(scores)
        all_rows.extend(rows)
        low_pages = [page for score, _, page, _ in sorted(rows, key=lambda row: row[0])[:10]]
        print(
            f"{doc.id}: pages={len(scores)} min={min(scores):.3f} "
            f"p05={percentile(scores, 0.05):.3f} median={percentile(scores, 0.50):.3f} "
            f"mean={sum(scores) / len(scores):.3f} max={max(scores):.3f} "
            f"poor={sum(score < POOR_TEXT_THRESHOLD for score in scores)}"
        )
        print(f"  10 lowest page numbers: {low_pages}")

    print(
        f"ALL: pages={len(all_scores)} min={min(all_scores):.3f} "
        f"p01={percentile(all_scores, 0.01):.3f} p05={percentile(all_scores, 0.05):.3f} "
        f"p10={percentile(all_scores, 0.10):.3f} median={percentile(all_scores, 0.50):.3f} "
        f"p90={percentile(all_scores, 0.90):.3f} max={max(all_scores):.3f}"
    )
    print("20 lowest pages (score doc page: first 120 characters):")
    for score, doc_id, page, text in sorted(all_rows, key=lambda row: (row[0], row[1], row[2]))[:20]:
        print(f"  {score:.3f} {doc_id} p.{page}: {preview(text)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
