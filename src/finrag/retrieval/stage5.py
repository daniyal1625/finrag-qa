"""Stage 5: one retrieval interface over the Stage 4 basic/improved indexes.

All variants expose ``retrieve(query, doc_ids=None, k) -> list[Hit]``. The document
filter is real: dense uses a Chroma ``where`` clause, BM25 masks scores for chunks
outside the requested documents before sorting. ``retrieve_timed`` is the same call
with a timing breakdown (embedding, dense search, BM25, rerank).

No network calls happen here beyond the one-off public model downloads done by the
evaluation script. No LLM is involved; reranking is a local cross-encoder.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from finrag.config import Settings
from finrag.retrieval import Hit
from finrag.retrieval.scoring import rrf_fuse, tokenize

logger = logging.getLogger("finrag.retrieval.stage5")

BASIC = "basic"
IMPROVED = "improved"
RERANK_MAX_LENGTH = 512

# Stage 5b: strip only the leading "In <company>'s <report name>," phrase and a
# handful of trailing no-answer boilerplate clauses. Scope, period and metric words
# are deliberately left untouched.
_LEADING_REPORT_RE = re.compile(
    r"^\s*In\s+(?:the\s+)?[^,]+?(?:'s|s')?\s*"
    r"(?:(?:annual|annualized|annualised)\s+report|form\s+10-k)\s*(?:FY)?\s*\d{2,4}\s*,?\s*",
    re.IGNORECASE,
)
_TRAILING_BOILERPLATE_RE = re.compile(
    r"\s*(?:please|if)\b.*(?:not useful|not relevant|please state|explain why).*$",
    re.IGNORECASE,
)
_SCOPE_WORDS = {
    "consolidated": "consolidated",
    "consolidating": "consolidated",
    "standalone": "unconsolidated",
    "unconsolidated": "unconsolidated",
}

# Variant -> index family, participating retrievers and optional cross-encoder.
# ``reranker`` is a config key name on ``settings.models`` (default or alternate).
VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "dense_basic": {"chunks": BASIC, "dense": True, "bm25": False, "reranker": None},
    "dense_improved": {"chunks": IMPROVED, "dense": True, "bm25": False, "reranker": None},
    "bm25_improved": {"chunks": IMPROVED, "dense": False, "bm25": True, "reranker": None},
    "hybrid_improved": {"chunks": IMPROVED, "dense": True, "bm25": True, "reranker": None},
    "hybrid_rerank_improved": {
        "chunks": IMPROVED,
        "dense": True,
        "bm25": True,
        "reranker": "reranker",
    },
    "hybrid_rerank_improved_alt": {
        "chunks": IMPROVED,
        "dense": True,
        "bm25": True,
        "reranker": "reranker_alt",
    },
    "hybrid_rerank_basic": {
        "chunks": BASIC,
        "dense": True,
        "bm25": True,
        "reranker": "reranker",
    },
    "dense_rerank_improved": {
        "chunks": IMPROVED,
        "dense": True,
        "bm25": False,
        "reranker": "reranker",
    },
}


def variant_names() -> list[str]:
    """Stable variant order (insertion order of :data:`VARIANT_SPECS`)."""
    return list(VARIANT_SPECS)


def reranker_model(settings: Settings, variant: str) -> str | None:
    """Configured model name for a variant's cross-encoder, if it has one."""
    spec = VARIANT_SPECS[variant]
    key = spec["reranker"]
    return str(getattr(settings.models, key)) if key else None


def processed_query(
    query: str,
    doc_ids: Sequence[str] | None,
    settings: Settings,
    variant: str,
) -> str:
    """Stage 5b query cleanup: enabled only for the improved pipeline with a doc filter."""
    if (
        str(spec_chunks(variant)) != IMPROVED
        or not doc_ids
        or not settings.retrieval.stage5b_strip_boilerplate
    ):
        return query
    text = _LEADING_REPORT_RE.sub("", str(query), count=1).strip()
    text = _TRAILING_BOILERPLATE_RE.sub("", text).strip()
    return text or str(query)


def spec_chunks(variant: str) -> str:
    return str(VARIANT_SPECS[variant]["chunks"])


def query_scope(query: str) -> str | None:
    """Scope explicitly requested by a query, if any."""
    lowered = str(query).lower()
    # "unconsolidated" contains "consolidated"; check it first.
    for word in ("unconsolidated", "standalone", "consolidated"):
        if re.search(rf"\b{word}\b", lowered):
            return _SCOPE_WORDS[word]
    return None


def adjust_scope_scores(hits: list[Hit], query: str, settings: Settings, variant: str) -> list[Hit]:
    """Multiply fused scores for known, different chunk scope; never filter."""
    if str(spec_chunks(variant)) != IMPROVED or not settings.retrieval.stage5b_scope_adjust:
        return hits
    scope = query_scope(query)
    if scope is None:
        return hits
    penalty = float(settings.retrieval.stage5b_scope_penalty)
    adjusted: list[Hit] = []
    for hit in hits:
        # Improved chunk headers repeat the scope-bearing statement title first.
        head = " ".join(hit.text.splitlines()[:3]).lower()
        chunk_scope = query_scope(head)
        score = hit.score * penalty if chunk_scope and chunk_scope != scope else hit.score
        adjusted.append(
            Hit(
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                page=hit.page,
                text=hit.text,
                score=score,
                source=hit.source,
                chunk_type=hit.chunk_type,
            )
        )
    return adjusted


@dataclass
class RetrievalTimings:
    """Per-query seconds. ``embedding_s`` is query encoding, not the Chroma lookup."""

    embedding_s: float = 0.0
    dense_search_s: float = 0.0
    bm25_s: float = 0.0
    rerank_s: float = 0.0
    total_s: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "embedding_s": self.embedding_s,
            "dense_search_s": self.dense_search_s,
            "bm25_s": self.bm25_s,
            "rerank_s": self.rerank_s,
            "total_s": self.total_s,
        }


class Stage5Retriever:
    """One interface for all Stage 5 retrieval variants."""

    def __init__(
        self,
        settings: Settings,
        variant: str,
        *,
        embedder: Any | None = None,
        rerank_cache_path: Path | None = None,
        keep_hits: bool = False,
    ) -> None:
        if variant not in VARIANT_SPECS:
            raise ValueError(f"unknown Stage 5 variant {variant!r}")
        self.settings = settings
        self.variant = variant
        self.spec = VARIANT_SPECS[variant]
        self.model_name = reranker_model(settings, variant)
        self._embedder = embedder
        self._reranker: Any | None = None
        self._collection: Any | None = None
        self._bm25: dict[str, Any] | None = None
        self.last_timings = RetrievalTimings()
        self.last_candidate_count = 0
        self.rerank_cache_path = rerank_cache_path
        self.rerank_cache: dict[str, float] = {}
        self.rerank_cache_hits = 0
        self.keep_hits = keep_hits
        self.hits_by_query: dict[tuple[str, str], list[Hit]] = {}
        if rerank_cache_path is not None and rerank_cache_path.exists():
            with rerank_cache_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        entry = json.loads(line)
                        self.rerank_cache[str(entry["key"])] = float(entry["score"])

    def save_rerank_cache(self) -> None:
        if self.rerank_cache_path is None:
            return
        self.rerank_cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.rerank_cache_path.with_suffix(self.rerank_cache_path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            for key, score in sorted(self.rerank_cache.items()):
                handle.write(json.dumps({"key": key, "score": score}, sort_keys=True) + "\n")
        tmp.replace(self.rerank_cache_path)

    # -- lazy resources -----------------------------------------------------
    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            logger.info(
                "loading embedder %s on %s for %s",
                self.settings.models.embedding,
                self.settings.models.device,
                self.variant,
            )
            self._embedder = SentenceTransformer(
                self.settings.models.embedding, device=self.settings.models.device
            )
            self._embedder.max_seq_length = self.settings.models.embedding_max_seq_length
        return self._embedder

    @property
    def collection(self) -> Any:
        if self._collection is None:
            import chromadb

            name = str(self.spec["chunks"])
            self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.settings.chroma_dir))
            self._collection = client.get_collection(name=name)
            logger.info(
                "variant %s using Chroma collection '%s' (%d chunks)",
                self.variant,
                name,
                self._collection.count(),
            )
        return self._collection

    @property
    def bm25(self) -> dict[str, Any]:
        if self._bm25 is None:
            path = self.settings.index_dir / f"bm25_{self.spec['chunks']}.pkl"
            if not path.exists():
                raise FileNotFoundError(f"{path} not found (run `make build-stage4-index`)")
            with path.open("rb") as handle:
                self._bm25 = pickle.load(handle)
            chunks = self._bm25.get("chunks", [])
            logger.info(
                "variant %s using %s (%d chunks)",
                self.variant,
                path.name,
                len(chunks),
            )
        return self._bm25

    @property
    def reranker(self) -> Any:
        if self._reranker is None:
            if not self.model_name:
                raise RuntimeError(f"variant {self.variant!r} has no cross-encoder")
            from sentence_transformers import CrossEncoder

            logger.info("loading reranker %s on cpu for %s", self.model_name, self.variant)
            self._reranker = CrossEncoder(
                self.model_name, device="cpu", max_length=RERANK_MAX_LENGTH
            )
        return self._reranker

    # -- individual retrievers ---------------------------------------------
    def _dense_hits(
        self, query: str, doc_ids: Sequence[str] | None, k: int, timings: RetrievalTimings
    ) -> list[Hit]:
        if not query.strip():
            return []
        instruction = self.settings.models.embedding_query_instruction
        text = f"{instruction}{query}" if instruction else query

        start = time.perf_counter()
        vector = self.embedder.encode(
            [text],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]
        timings.embedding_s += time.perf_counter() - start

        where: dict[str, Any] | None = None
        if doc_ids:
            allowed = sorted(set(doc_ids))
            where = (
                {"doc_id": allowed[0]}
                if len(allowed) == 1
                else {"doc_id": {"$in": allowed}}
            )
        start = time.perf_counter()
        result = self.collection.query(
            query_embeddings=[vector.tolist()],
            n_results=max(1, k),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        timings.dense_search_s += time.perf_counter() - start

        ids = result.get("ids", [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        hits: list[Hit] = []
        for chunk_id, document, meta, distance in zip(
            ids, documents, metadatas, distances, strict=True
        ):
            meta = meta or {}
            hits.append(
                Hit(
                    chunk_id=str(chunk_id),
                    doc_id=str(meta.get("doc_id", "unknown")),
                    page=int(meta.get("page", 0)),
                    text=str(document),
                    score=1.0 - float(distance),
                    source="dense",
                    chunk_type=str(meta.get("chunk_type", "text")),
                )
            )
        return hits

    def _bm25_hits(
        self, query: str, doc_ids: Sequence[str] | None, k: int, timings: RetrievalTimings
    ) -> list[Hit]:
        tokens = tokenize(query)
        if not tokens:
            return []
        allowed = set(doc_ids) if doc_ids else None
        start = time.perf_counter()
        scores = self.bm25["index"].get_scores(tokens)
        ranked: list[tuple[float, dict[str, Any]]] = []
        for chunk, raw_score in zip(self.bm25["chunks"], scores, strict=True):
            # Real doc filtering: mask every chunk outside the requested documents.
            score = float(raw_score)
            if allowed is not None and str(chunk["doc_id"]) not in allowed:
                score = float("-inf")
            ranked.append((score, chunk))
        ranked.sort(key=lambda item: (-item[0], str(item[1]["chunk_id"])))
        hits = [
            Hit(
                chunk_id=str(chunk["chunk_id"]),
                doc_id=str(chunk["doc_id"]),
                page=int(chunk["page"]),
                text=str(chunk.get("search_text") or chunk["text"]),
                score=score,
                source="bm25",
                chunk_type=str(chunk.get("chunk_type", "text")),
            )
            for score, chunk in ranked
            if score != float("-inf")
        ][:k]
        timings.bm25_s += time.perf_counter() - start
        return hits

    # -- unified interface --------------------------------------------------
    def retrieve_timed(
        self, query: str, doc_ids: Sequence[str] | None = None, k: int = 5
    ) -> tuple[list[Hit], RetrievalTimings]:
        """Retrieve with a per-stage timing breakdown (used by retrieval eval)."""
        if k < 1:
            raise ValueError("k must be positive")
        started = time.perf_counter()
        candidate_k = max(int(self.settings.retrieval.stage5_candidate_k), k)
        search_query = processed_query(query, doc_ids, self.settings, self.variant)
        timings = RetrievalTimings()
        pools: list[list[Hit]] = []
        rankings: list[list[str]] = []
        weights: list[float] = []

        if self.spec["bm25"]:
            sparse = self._bm25_hits(search_query, doc_ids, candidate_k, timings)
            pools.append(sparse)
            rankings.append([hit.chunk_id for hit in sparse])
            weights.append(float(self.settings.retrieval.bm25_weight))

        if self.spec["dense"]:
            dense = self._dense_hits(search_query, doc_ids, candidate_k, timings)
            pools.append(dense)
            rankings.append([hit.chunk_id for hit in dense])
            weights.append(float(self.settings.retrieval.dense_weight))

        if not rankings:
            self.last_timings = RetrievalTimings(total_s=time.perf_counter() - started)
            self.last_candidate_count = 0
            return [], self.last_timings

        by_id = {hit.chunk_id: hit for pool in pools for hit in pool}
        if len(rankings) == 1:
            candidates = pools[0][: candidate_k]
            candidates = adjust_scope_scores(candidates, search_query, self.settings, self.variant)
            candidates.sort(key=lambda hit: (-hit.score, hit.chunk_id))
        else:
            fused = rrf_fuse(rankings, weights=weights, k=self.settings.retrieval.rrf_k)
            candidates = [by_id[chunk_id] for chunk_id, _ in fused[:candidate_k]]
            candidates = adjust_scope_scores(candidates, search_query, self.settings, self.variant)
            candidates.sort(key=lambda hit: (-hit.score, hit.chunk_id))

        rerank_k = min(
            int(self.settings.retrieval.stage5_rerank_k), len(candidates)
        )
        candidates = candidates[:rerank_k]
        self.last_candidate_count = len(candidates)

        if self.model_name and candidates:
            start = time.perf_counter()
            keys = [
                hashlib.sha256(
                    json.dumps(
                        [self.model_name, search_query, hit.chunk_id, hit.text],
                        ensure_ascii=False,
                    ).encode("utf-8")
                ).hexdigest()
                for hit in candidates
            ]
            pending = [index for index, key in enumerate(keys) if key not in self.rerank_cache]
            if pending:
                pairs = [(search_query, candidates[index].text) for index in pending]
                for index, score in zip(
                    pending, self.reranker.predict(pairs, batch_size=16), strict=True
                ):
                    self.rerank_cache[keys[index]] = float(score)
                if self.rerank_cache_path is not None:
                    self.save_rerank_cache()
            self.rerank_cache_hits += len(candidates) - len(pending)
            scores = [self.rerank_cache[key] for key in keys]
            ordered = sorted(
                zip(candidates, scores, strict=True),
                key=lambda item: (-item[1], item[0].chunk_id),
            )
            timings.rerank_s += time.perf_counter() - start
            hits = [
                Hit(
                    chunk_id=hit.chunk_id,
                    doc_id=hit.doc_id,
                    page=hit.page,
                    text=hit.text,
                    score=score,
                    source="rerank",
                    chunk_type=hit.chunk_type,
                )
                for hit, score in ordered[:k]
            ]
        else:
            hits = candidates[:k]

        if self.keep_hits and doc_ids:
            self.hits_by_query[(str(tuple(sorted(set(doc_ids)))), query)] = hits
        timings.total_s = time.perf_counter() - started
        self.last_timings = timings
        return hits, timings

    def retrieve(
        self, query: str, doc_ids: Sequence[str] | None = None, k: int = 5
    ) -> list[Hit]:
        """Unified Stage 5 interface required by all variants."""
        hits, _ = self.retrieve_timed(query, doc_ids=doc_ids, k=k)
        return hits
