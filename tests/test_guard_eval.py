from __future__ import annotations

import pytest

from finrag.eval.guard_eval import auc_score, choose_threshold, threshold_rows


def test_auc_perfect_separation() -> None:
    assert auc_score([3.0, 2.0, 1.0], [1, 1, 0]) == 1.0


def test_auc_counts_ties_as_half() -> None:
    assert auc_score([2.0, 1.0, 1.0], [1, 1, 0]) == pytest.approx(0.75)


def test_auc_degenerate_classes() -> None:
    assert auc_score([1.0, 2.0], [1, 1]) == 0.5
    assert auc_score([1.0, 2.0], [0, 0]) == 0.5
    with pytest.raises(ValueError, match="same length"):
        auc_score([1.0], [1, 0])


def test_threshold_rows_at_dev_percentiles() -> None:
    answerable = [float(value) for value in range(1, 11)]
    rows = threshold_rows(answerable, [0.0, 1.0, 2.0], percents=(5, 10, 15))
    assert [row["percentile"] for row in rows] == [5, 10, 15]
    assert [row["wrong_abstentions"] for row in rows] == [1, 1, 2]
    assert [row["caught"] for row in rows] == [2, 2, 3]
    assert rows[1]["threshold"] == pytest.approx(1.9)


def test_choose_threshold_prefers_most_caught_within_error_budget() -> None:
    rows = threshold_rows([float(v) for v in range(1, 11)], [0.0, 1.0, 2.0])
    chosen = choose_threshold(rows, auc=0.8)
    assert chosen is not None
    assert chosen["percentile"] == 15
    assert chosen["caught"] == 3
    assert chosen["wrong_abstentions"] == 2


def test_choose_threshold_refuses_low_auc_or_no_valid_row() -> None:
    rows = threshold_rows([float(v) for v in range(1, 11)], [0.0, 1.0, 2.0])
    assert choose_threshold(rows, auc=0.69) is None
    assert choose_threshold(rows, auc=0.9, max_wrong=0) is None
