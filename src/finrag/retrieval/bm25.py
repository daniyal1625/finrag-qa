"""Sparse BM25 retrieval over cached chunks.

The index itself is cheap to rebuild (~ms for thousands of chunks), so it is not
pickled. The chunk file is the cache; ``data/index/bm25/meta.json`` only records what
was built for observability.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from rank_bm25 import BM25Okapi

from finrag.retrieval import Hit
from finrag.retrieval.scoring import tokenize

logger = logging.getLogger("finrag.bm25")

K1 = 1.5
B = 0.75


class BM25Retriever:
    def __init__(self, chunks: list[dict]) -> None:
        if not chunks:
            raise ValueError("cannot build a BM25 index without chunks")
        self.chunks = chunks
        self.tokenized = [tokenize(str(chunk["text"])) for chunk in chunks]
        self.index = BM25Okapi(self.tokenized, k1=K1, b=B)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.index.get_scores(tokens)
        ranked = sorted(
            zip(self.chunks, scores, strict=True),
            key=lambda item: (-float(item[1]), str(item[0]["chunk_id"])),
        )
        return [
            Hit(
                chunk_id=str(chunk["chunk_id"]),
                doc_id=str(chunk["doc_id"]),
                page=int(chunk["page"]),
                text=str(chunk["text"]),
                score=float(score),
                source="bm25",
            )
            for chunk, score in ranked[:k]
        ]

    def save_meta(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "n_chunks": len(self.chunks),
                    "n_docs": len({chunk["doc_id"] for chunk in self.chunks}),
                    "tokenizer": "finrag.retrieval.scoring.tokenize",
                    "k1": K1,
                    "b": B,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, chunks: list[dict], meta_path: Path | None = None) -> BM25Retriever:
        retriever = cls(chunks)
        if meta_path is not None:
            retriever.save_meta(meta_path)
        return retriever
