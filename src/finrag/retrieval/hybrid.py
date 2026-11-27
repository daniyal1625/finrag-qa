"""Weighted hybrid retrieval built on reciprocal-rank fusion."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from finrag.config import Settings
from finrag.retrieval import Hit
from finrag.retrieval.bm25 import BM25Retriever
from finrag.retrieval.dense import DenseRetriever
from finrag.retrieval.scoring import rrf_fuse

logger = logging.getLogger("finrag.hybrid")


class HybridRetriever:
    """Combines BM25 and dense rankings; ``hybrid: false`` uses dense only."""

    def __init__(
        self,
        settings: Settings,
        bm25: BM25Retriever | None,
        dense: DenseRetriever | None,
    ) -> None:
        self.settings = settings
        self.bm25 = bm25
        self.dense = dense
        if not settings.retrieval.hybrid and dense is None:
            raise ValueError("dense retrieval is required when retrieval.hybrid is false")

    def search(self, query: str, top_k: int | None = None) -> list[Hit]:
        k = top_k or self.settings.retrieval.top_k
        candidate_k = max(self.settings.retrieval.candidate_k, k)

        pools: list[list[Hit]] = []
        rankings: list[list[str]] = []
        weights: list[float] = []

        if self.settings.retrieval.hybrid and self.bm25 is not None:
            sparse_hits = self.bm25.search(query, k=candidate_k)
            pools.append(sparse_hits)
            rankings.append([hit.chunk_id for hit in sparse_hits])
            weights.append(self.settings.retrieval.bm25_weight)

        if self.dense is not None:
            dense_hits = self.dense.search(query, k=candidate_k)
            pools.append(dense_hits)
            rankings.append([hit.chunk_id for hit in dense_hits])
            weights.append(self.settings.retrieval.dense_weight)

        if not rankings:
            return []
        if len(rankings) == 1:
            return pools[0][:k]

        by_id = {hit.chunk_id: hit for pool in pools for hit in pool}
        fused = rrf_fuse(rankings, weights=weights, k=self.settings.retrieval.rrf_k)
        hits: list[Hit] = []
        for chunk_id, score in fused[:k]:
            base = by_id[chunk_id]
            hits.append(
                Hit(
                    chunk_id=base.chunk_id,
                    doc_id=base.doc_id,
                    page=base.page,
                    text=base.text,
                    score=score,
                    source="hybrid",
                )
            )
        return hits


def build_retriever(
    settings: Settings,
    *,
    chunks: Sequence[dict] | None = None,
    need_dense: bool | None = None,
) -> HybridRetriever:
    """Construct a retriever from cached chunks without touching the network.

    BM25 is always available (cheap). Dense loads a model + Chroma on first use, so it
    can be skipped for smoke tests or when only BM25 is desired.
    """
    from finrag.chunking.chunker import chunks_path, read_chunks

    chunk_rows = list(chunks) if chunks is not None else read_chunks(chunks_path(settings))
    bm25 = BM25Retriever(chunk_rows)
    dense: DenseRetriever | None = None
    if need_dense is None:
        need_dense = True
    if need_dense or not settings.retrieval.hybrid:
        dense = DenseRetriever(settings)
    return HybridRetriever(settings, bm25=bm25, dense=dense)
