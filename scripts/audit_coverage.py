"""Stage 5 step 1: retrieval-free chunk coverage audit. Prints failures; fixes nothing."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from finrag.chunking.chunker import chunks_path, read_chunks
from finrag.chunking.table_aware import chunks_path_improved
from finrag.chunking.tables import read_tables, tables_path
from finrag.config import load_settings
from finrag.eval.retrieval_eval import audit_coverage, format_coverage
from finrag.eval.run_eval import load_questions
from finrag.ingest.parse import pages_path, read_pages
from finrag.logging_utils import configure_logging


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    configure_logging(settings.project.log_level)

    questions = [
        row
        for row in load_questions(settings.questions_path)
        if row.get("qtype") != "unanswerable" and row.get("category") != "unanswerable"
    ]
    basic_path = chunks_path(settings)
    improved_path = chunks_path_improved(settings)
    basic = read_chunks(basic_path)
    improved = read_chunks(improved_path)
    doc_ids = sorted({str(row.get("doc_id")) for row in questions})
    page_texts: dict[tuple[str, int], str] = {}
    table_texts: dict[tuple[str, int], list[str]] = {}
    for doc_id in doc_ids:
        pages = pages_path(settings, doc_id)
        if pages.exists():
            for row in read_pages(pages):
                page_texts[(doc_id, int(row["page"]))] = str(row.get("text") or "")
        table_path = tables_path(settings, doc_id)
        if table_path.exists():
            for row in read_tables(table_path):
                key = (doc_id, int(row["page"]))
                flat = "\n".join(
                    " | ".join(str(cell or "") for cell in line)
                    for line in row.get("rows", [])
                    if line
                )
                table_texts.setdefault(key, []).append(flat)
    report = audit_coverage(
        basic, improved, questions, page_texts=page_texts, table_texts=table_texts
    )
    print(format_coverage(report))

    settings.results_dir.mkdir(parents=True, exist_ok=True)
    out = settings.results_dir / "coverage_audit.json"
    payload = {
        "n_questions": len(questions),
        "config_fingerprint": settings.fingerprint(),
        "sha256": {
            "questions": sha256_file(settings.questions_path),
            "chunks_basic": sha256_file(basic_path),
            "chunks_improved": sha256_file(improved_path),
        },
        "summary": {
            "basic_chunks": report.basic_total,
            "improved_chunks": report.improved_total,
            "improved_table_chunks": report.table_total,
            "improved_table_chunks_with_units": report.table_with_units,
            "failing_question_ids": [row.qid for row in report.rows if row.failures],
            "n_system_failures": sum(len(row.failures) for row in report.rows),
            "diagnosis_counts": report.diagnosis_counts or {},
        },
        "rows": [row.__dict__ for row in report.rows],
    }
    out.write_text(json.dumps(payload, indent=2, default=list) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
