"""Stage 7c retrieval-confidence guard: pure AUC and threshold helpers.

Higher reranker scores mean "more likely answerable". The guard fires when the top
score is strictly below the chosen threshold. All helpers are deterministic and
unit-tested without a model or an index.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from finrag.eval.retrieval_eval import percentile

MIN_AUC = 0.7
MAX_WRONG_ABSTENTIONS = 2
DEFAULT_PERCENTILES: tuple[int, ...] = (5, 10, 15)


def auc_score(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Mann-Whitney AUC: P(positive > negative) + 0.5 * P(tie).

    ``labels`` use 1 for answerable (positive) and 0 for unanswerable. Returns 0.5
    when either class is empty so the caller can refuse to enable the guard.
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    positives = [float(score) for score, label in zip(scores, labels, strict=True) if label == 1]
    negatives = [float(score) for score, label in zip(scores, labels, strict=True) if label == 0]
    if not positives or not negatives:
        return 0.5
    favourable = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                favourable += 1.0
            elif positive == negative:
                favourable += 0.5
    return favourable / (len(positives) * len(negatives))


def threshold_rows(
    answerable_scores: Sequence[float],
    unanswerable_scores: Sequence[float],
    percents: Sequence[int] = DEFAULT_PERCENTILES,
) -> list[dict[str, Any]]:
    """One row per percentile of the answerable score distribution."""
    if not answerable_scores:
        return []
    rows: list[dict[str, Any]] = []
    for percent in percents:
        threshold = percentile(list(answerable_scores), percent / 100.0)
        rows.append(
            {
                "percentile": int(percent),
                "threshold": float(threshold),
                "wrong_abstentions": sum(
                    1 for score in answerable_scores if score < threshold
                ),
                "caught": sum(1 for score in unanswerable_scores if score < threshold),
                "n_answerable": len(answerable_scores),
                "n_unanswerable": len(unanswerable_scores),
            }
        )
    return rows


def choose_threshold(
    rows: Sequence[Mapping[str, Any]], auc: float, *, max_wrong: int = MAX_WRONG_ABSTENTIONS
) -> dict[str, Any] | None:
    """Best valid threshold, or ``None`` when the guard must stay disabled.

    Validity requires ``auc >= MIN_AUC`` and at most ``max_wrong`` false abstentions.
    Among valid rows, prefer the most synthetic questions caught, then the fewest
    false abstentions, then the highest threshold (stable deterministic tie-break).
    """
    if auc < MIN_AUC:
        return None
    valid = [dict(row) for row in rows if int(row["wrong_abstentions"]) <= max_wrong]
    if not valid:
        return None
    best = max(
        valid,
        key=lambda row: (
            int(row["caught"]),
            -int(row["wrong_abstentions"]),
            float(row["threshold"]),
        ),
    )
    best["auc"] = float(auc)
    best["max_wrong"] = int(max_wrong)
    return best
