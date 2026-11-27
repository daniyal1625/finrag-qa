"""Length and number-density statistics for cached chunks.

Pure helpers plus the one place that loads the real tokenizer; no chunk is rewritten
here. Stats are deterministic and use the model's own wordpiece vocabulary.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

from finrag.chunking.tokenizer import TokenCounter


@dataclass(frozen=True)
class LengthStats:
    doc_id: str
    n_chunks: int
    over_limit: int
    median: float
    p95: float
    number_heavy: int

    @property
    def over_limit_pct(self) -> float:
        return 100.0 * self.over_limit / self.n_chunks if self.n_chunks else 0.0

    @property
    def number_heavy_pct(self) -> float:
        return 100.0 * self.number_heavy / self.n_chunks if self.n_chunks else 0.0


def is_number_heavy(text: str, threshold: float = 0.40) -> bool:
    """True when strictly more than ``threshold`` of the characters are digits."""
    if not text:
        return False
    digits = sum(1 for char in text if char.isdigit())
    return digits / len(text) > threshold


def percentile(sorted_values: Sequence[int], fraction: float) -> float:
    """Linear-interpolated percentile of an already sorted list (0 <= fraction <= 1)."""
    if not sorted_values:
        return 0.0
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1")
    position = fraction * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (
        position - lower
    )


def median(sorted_values: Sequence[int]) -> float:
    return percentile(sorted_values, 0.5)


def length_stats(
    doc_id: str,
    texts: Iterable[str],
    counter: TokenCounter,
    *,
    limit: int,
    number_threshold: float = 0.40,
) -> LengthStats:
    """Compute wordpiece stats over ``texts``; counts include CLS/SEP only via counter."""
    lengths: list[int] = []
    heavy = 0
    for text in texts:
        lengths.append(counter.count(text))
        if is_number_heavy(text, number_threshold):
            heavy += 1
    ordered = sorted(lengths)
    return LengthStats(
        doc_id=doc_id,
        n_chunks=len(ordered),
        over_limit=sum(length > limit for length in ordered),
        median=median(ordered),
        p95=percentile(ordered, 0.95),
        number_heavy=heavy,
    )


def format_table(stats: Sequence[LengthStats], *, limit: int) -> str:
    """Plain-text table; include an ALL row by calling length_stats on all texts."""
    header = (
        f"{'doc_id':<18} {'chunks':>7} {'>' + str(limit):>7} "
        f"{'%':>7} {'median':>8} {'p95':>8} {'num-heavy':>10} {'%':>7}"
    )
    lines = [header, "-" * len(header)]
    for row in stats:
        lines.append(
            f"{row.doc_id:<18} {row.n_chunks:>7} {row.over_limit:>7} "
            f"{row.over_limit_pct:>6.1f}% {row.median:>8.1f} {row.p95:>8.1f} "
            f"{row.number_heavy:>10} {row.number_heavy_pct:>6.1f}%"
        )
    return "\n".join(lines)


class SequenceLengthCounter:
    """Adapter that counts model input length including CLS/SEP special tokens."""

    def __init__(self, tokenizer: object) -> None:
        self._tokenizer = tokenizer

    def count(self, text: str) -> int:
        return int(self._tokenizer.count_with_special_tokens(text))  # type: ignore[attr-defined]

    def split(self, text: str, max_tokens: int) -> list[str]:
        return list(self._tokenizer.split(text, max_tokens))  # type: ignore[attr-defined]


def as_rows(stats: Sequence[LengthStats]) -> list[dict]:
    return [asdict(row) for row in stats]
