"""`make index`: build chunks (cached), the BM25 cache and the Chroma collection."""

from __future__ import annotations

import argparse
import json
import logging

from finrag.chunking.chunker import build_all_chunks
from finrag.config import Settings, load_settings
from finrag.logging_utils import configure_logging, timed
from finrag.retrieval.bm25 import BM25Retriever
from finrag.retrieval.dense import DenseRetriever

logger = logging.getLogger("finrag.index")


def build_index(settings: Settings, *, force: bool = False, skip_dense: bool = False) -> dict:
    from finrag.chunking.tokenizer import WordPieceTokenizer

    settings.ensure_dirs()
    tokenizer = WordPieceTokenizer.load(
        settings.models.embedding,
        max_seq_length=settings.models.embedding_max_seq_length,
    )
    chunks = build_all_chunks(settings, force=force, tokenizer=tokenizer)
    rows = [
        {
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "page": chunk.page,
            "text": chunk.text,
            "n_tokens": chunk.n_tokens,
        }
        for chunk in chunks
    ]

    with timed("build bm25", logger):
        bm25 = BM25Retriever.load(rows, meta_path=settings.bm25_dir / "meta.json")

    embedded = 0
    if not skip_dense:
        with timed("build dense index", logger) as t:
            embedded = DenseRetriever(settings).build(rows, force=force)
    else:
        t = {}

    summary = {
        "n_chunks": len(rows),
        "n_documents": len({row["doc_id"] for row in rows}),
        "bm25": "ready",
        "dense": "skipped" if skip_dense else f"{len(bm25.chunks)} chunks, {embedded} new",
        "dense_seconds": round(t.get("seconds", 0.0), 3),
    }
    (settings.index_dir / "index.meta.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build retrieval indexes.")
    parser.add_argument("--force", action="store_true", help="re-chunk and re-embed everything")
    parser.add_argument("--skip-dense", action="store_true", help="BM25 only (fast, no model)")
    parser.add_argument("--config", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    configure_logging(settings.project.log_level)
    summary = build_index(settings, force=args.force, skip_dense=args.skip_dense)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
