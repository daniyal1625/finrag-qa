"""Write an unfilled gold-entry CSV for one document (delegates to finrag.eval.gold_entry).

Usage:
    make gold-template DOC=sbp_aar_2025
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.config import load_settings
from finrag.eval.gold_entry import template_rows, write_template_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a gold-entry template CSV for one document.")
    parser.add_argument("doc_id", help="corpus document id, e.g. sbp_aar_2025")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    settings = load_settings(args.config)
    payload = yaml.safe_load(settings.questions_path.read_text(encoding="utf-8")) or {}
    rows = template_rows(payload.get("questions", []), args.doc_id)
    if not rows:
        print(f"error: no gold-entry questions for doc_id {args.doc_id!r}", file=sys.stderr)
        return 1

    out_dir = settings.resolve(settings.paths.eval_dir) / "gold_input"
    try:
        path = write_template_csv(out_dir / f"{args.doc_id}.csv", rows)
    except FileExistsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
