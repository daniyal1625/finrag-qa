"""Audit cached chunks with the real all-MiniLM-L6-v2 wordpiece tokenizer."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.chunking.audit import (
    SequenceLengthCounter,
    as_rows,
    format_table,
    length_stats,
)
from finrag.chunking.chunker import chunks_path, read_chunks
from finrag.chunking.tokenizer import WordPieceTokenizer
from finrag.config import load_settings
from finrag.logging_utils import configure_logging, timed

OLD_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", default=None, help="override the cached chunks JSONL")
    parser.add_argument("--config", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    configure_logging(settings.project.log_level)

    path = Path(args.chunks) if args.chunks else chunks_path(settings)
    rows = read_chunks(path)
    if not rows:
        raise ValueError(f"no chunks to audit in {path}")

    with timed(f"audit {len(rows)} chunks with {OLD_MODEL}") as t:
        # SentenceTransformer's effective limit, not the tokenizer's 512 sentinel.
        tokenizer = WordPieceTokenizer.load(OLD_MODEL, max_seq_length=256)
        counter = SequenceLengthCounter(tokenizer)
        by_doc: dict[str, list[str]] = defaultdict(list)
        for row in rows:
            by_doc[str(row["doc_id"])].append(str(row["text"]))
        stats = [
            length_stats(doc_id, texts, counter, limit=tokenizer.max_seq_length)
            for doc_id, texts in sorted(by_doc.items())
        ]
        overall = length_stats(
            "ALL",
            (str(row["text"]) for row in rows),
            counter,
            limit=tokenizer.max_seq_length,
        )

    print(
        f"tokenizer={OLD_MODEL} max_seq_length={tokenizer.max_seq_length} "
        f"(counts include CLS/SEP)"
    )
    print(format_table([*stats, overall], limit=tokenizer.max_seq_length))
    print(f"seconds={t.get('seconds', 0.0):.2f}")
    out = settings.processed_dir / "chunk_audit_minilm.json"
    out.write_text(
        json.dumps(
            {
                "model": OLD_MODEL,
                "max_seq_length": tokenizer.max_seq_length,
                "counted_with_special_tokens": True,
                "number_heavy_threshold": 0.40,
                "seconds": round(t.get("seconds", 0.0), 3),
                "rows": as_rows([*stats, overall]),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
