"""Validate a filled gold-entry CSV and apply passing rows to eval/questions.yaml.

Usage:
    make gold-apply DOC=sbp_aar_2025
    make gold-apply DOC=sbp_aar_2025 ARGS="--confirm"
    make gold-apply DOC=sbp_aar_2025 ARGS="--force"
    make gold-apply DOC=sbp_aar_2025 ARGS="--dry-run"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.config import load_settings
from finrag.eval.gold_entry import check_rows, read_gold_csv, update_questions_yaml
from finrag.ingest.parse import pages_path, read_pages


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Apply checked gold-entry rows for one document.")
    parser.add_argument("doc_id", help="corpus document id, e.g. sbp_aar_2025")
    parser.add_argument("--confirm", action="store_true", help="set verified: true on passing rows")
    parser.add_argument("--force", action="store_true", help="overwrite already-filled gold fields")
    parser.add_argument(
        "--dry-run", action="store_true", help="run every check but write nothing"
    )
    parser.add_argument("--config", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    settings = load_settings(args.config)
    csv_path = settings.resolve(settings.paths.eval_dir) / "gold_input" / f"{args.doc_id}.csv"
    if not csv_path.exists():
        print(f"error: gold CSV not found: {csv_path}", file=sys.stderr)
        return 1

    questions_text = settings.questions_path.read_text(encoding="utf-8")
    payload = yaml.safe_load(questions_text) or {}
    rows = read_gold_csv(csv_path)
    page_records = read_pages(pages_path(settings, args.doc_id))
    page_texts = [str(record.get("text") or "") for record in page_records]

    outcomes = check_rows(
        payload.get("questions", []),
        rows,
        args.doc_id,
        page_texts,
        confirm=args.confirm,
        force=args.force,
    )
    if not outcomes:
        print("no filled rows in the CSV; eval/questions.yaml untouched")
        return 0

    prefix = "DRY-RUN " if args.dry_run else ""
    for outcome in outcomes:
        if outcome.ok:
            print(f"{prefix}PASS  {outcome.id}")
            continue
        for failure in outcome.failures:
            print(f"{prefix}FAIL  {outcome.id}: {failure}")

    passing = {outcome.id: outcome.proposed for outcome in outcomes if outcome.ok}
    if not passing:
        print("no passing rows; eval/questions.yaml untouched")
        return 1

    if args.dry_run:
        verb = "confirmed" if args.confirm else "applied"
        print(
            f"dry-run: {len(passing)} row(s) would be {verb}; {settings.questions_path} untouched"
        )
        return 0 if all(outcome.ok for outcome in outcomes) else 1

    updated = update_questions_yaml(questions_text, passing)
    settings.questions_path.write_text(updated, encoding="utf-8")
    verb = "confirmed" if args.confirm else "applied"
    print(f"{verb} {len(passing)} row(s) to {settings.questions_path}")
    return 0 if all(outcome.ok for outcome in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
