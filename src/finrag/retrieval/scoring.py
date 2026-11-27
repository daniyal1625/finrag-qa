"""Pure scoring helpers: tokenisation and reciprocal-rank fusion (RRF)."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence

WORD_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "vs",
        "versus",
    ]
)


def tokenize(text: str) -> list[str]:
    """Lowercase word/number tokens, dropping stopwords and 1-char tokens."""
    tokens = WORD_RE.findall(text.lower())
    return [tok for tok in tokens if tok not in STOPWORDS and len(tok) > 1]


def rrf_fuse(
    rankings: Sequence[Sequence[str]],
    *,
    weights: Sequence[float] | None = None,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Weighted reciprocal rank fusion over several id rankings.

    ``score(d) = sum_i w_i / (k + rank_i(d))`` with rank starting at 1.
    The result is sorted by score desc then id asc, so ties are deterministic.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights and rankings must have the same length")

    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        if weight < 0:
            raise ValueError("weights must be non-negative")
        if weight == 0:
            continue  # a zero-weighted ranking contributes nothing at all
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:  # a doc appearing twice in one ranking counts once
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def dedupe_preserving_order(ids: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in ids:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Reference cosine used in tests; Chroma does this internally at query time."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0
