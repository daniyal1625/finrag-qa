"""FinanceBench sampling helpers (pure): question counts and candidate joining."""

from __future__ import annotations

RAW_BASE = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
PDF_BASE = f"{RAW_BASE}/pdfs"
CONTENTS_API = "https://api.github.com/repos/patronus-ai/financebench/contents/pdfs"
DATA_FILES = ("financebench_open_source.jsonl", "financebench_document_information.jsonl")


def count_questions(question_rows: list[dict]) -> dict[str, int]:
    """Questions per document name (rows without a doc_name are ignored)."""
    counts: dict[str, int] = {}
    for row in question_rows:
        doc_name = str(row.get("doc_name") or "").strip()
        if doc_name:
            counts[doc_name] = counts.get(doc_name, 0) + 1
    return counts


def build_candidates(
    question_rows: list[dict],
    document_rows: list[dict],
    sizes: dict[str, int] | None = None,
    *,
    top_n: int = 10,
) -> list[dict]:
    """Join question counts with document metadata, sorted by count desc then name."""
    counts = count_questions(question_rows)
    info = {str(row.get("doc_name")): row for row in document_rows}
    sizes = sizes or {}

    candidates: list[dict] = []
    for doc_name, count in counts.items():
        meta = info.get(doc_name, {})
        file_name = doc_name if doc_name.lower().endswith(".pdf") else f"{doc_name}.pdf"
        candidates.append(
            {
                "doc_name": doc_name,
                "questions": count,
                "company": meta.get("company", ""),
                "doc_type": meta.get("doc_type", ""),
                "doc_period": meta.get("doc_period", ""),
                "gics_sector": meta.get("gics_sector", ""),
                "pdf": file_name,
                "pdf_url": f"{PDF_BASE}/{file_name}",
                "bytes": sizes.get(file_name),
            }
        )
    candidates.sort(key=lambda item: (-item["questions"], item["doc_name"]))
    return candidates[:top_n]
