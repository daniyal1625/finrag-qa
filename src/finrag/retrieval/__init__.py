"""Retrieval: sparse BM25, dense Chroma, and weighted reciprocal-rank fusion."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Hit:
    """A retrieved chunk with its score and provenance."""

    chunk_id: str
    doc_id: str
    page: int
    text: str
    score: float
    source: str = "hybrid"  # bm25 | dense | hybrid
    # Stage 5 adds the chunk kind so table and narrative hits can be separated.
    # The default keeps every existing (keyword-based) construction valid.
    chunk_type: str = "text"

    def citation(self, title: str | None = None) -> str:
        label = title or self.doc_id
        return f"{label}, p. {self.page}"
