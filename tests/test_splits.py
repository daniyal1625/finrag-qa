from __future__ import annotations

from finrag.eval.splits import assign_splits


def rows():
    return [
        {"id": "b-3", "doc_id": "doc_b"},
        {"id": "a-2", "doc_id": "doc_a"},
        {"id": "b-1", "doc_id": "doc_b"},
        {"id": "a-1", "doc_id": "doc_a"},
        {"id": "c-1", "doc_id": "doc_c"},
    ]


def test_assign_splits_is_deterministic() -> None:
    kwargs = {"seed": 42, "dev_fraction": 0.45}
    assert assign_splits(rows(), **kwargs) == assign_splits(list(reversed(rows())), **kwargs)


def test_assign_splits_is_stratified_and_uses_the_fraction() -> None:
    assignment = assign_splits(rows(), seed=42, dev_fraction=0.45)
    assert assignment["c-1"] == "test"  # one-row group rounds to zero dev
    assert sum(value == "dev" for value in assignment.values()) == 2  # ~45% of 5


def test_assign_splits_stratifies_by_qtype_within_a_document() -> None:
    rows = [
        {"id": "b-1", "doc_id": "doc", "qtype": "text"},
        {"id": "b-2", "doc_id": "doc", "qtype": "text"},
        {"id": "n-1", "doc_id": "doc", "qtype": "number"},
        {"id": "n-2", "doc_id": "doc", "qtype": "number"},
    ]
    assignment = assign_splits(rows, seed=42, dev_fraction=0.5)
    assert sum(value == "dev" for value in assignment.values()) == 2
    assert sum(assignment[qid] == "dev" for qid in ("b-1", "b-2")) == 1
    assert sum(assignment[qid] == "dev" for qid in ("n-1", "n-2")) == 1


def test_assign_splits_changes_with_the_seed() -> None:
    many = [{"id": f"q-{i:02d}", "doc_id": "doc_a"} for i in range(20)]
    a = assign_splits(many, seed=42, dev_fraction=0.5)
    b = assign_splits(many, seed=7, dev_fraction=0.5)
    assert a != b
