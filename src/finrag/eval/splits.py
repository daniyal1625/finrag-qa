"""Deterministic, document-and-qtype-stratified dev/test assignment for the eval set.

Every ``(doc_id, qtype)`` group is shuffled independently with a seed derived from
``seed``, ``doc_id`` and ``qtype``, so the split is reproducible and unaffected by
adding or removing a different group. No model, network or clock is involved.

Groups receive their share of the dev set by the largest-remainder method: each group
first gets ``floor(dev_fraction * group_size)`` dev slots, then the remaining slots go
to the groups with the largest fractional remainders (ties broken by the sorted group
key). The total number of dev questions is therefore ``round(dev_fraction * n)``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any


def assign_splits(
    rows: Sequence[Mapping[str, object]],
    *,
    seed: int,
    dev_fraction: float,
) -> dict[str, str]:
    """Return ``{question_id: 'dev'|'test'}``, stratified by ``(doc_id, qtype)``.

    ``rows`` must expose ``id``, ``doc_id`` and ``qtype``. Missing values are grouped
    under the literal ``"<none>"`` so every row still gets a deterministic assignment.
    Within a group the question ids are sorted before shuffling, which makes the result
    independent of the input order.
    """
    groups: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        doc_id = row.get("doc_id")
        qtype = row.get("qtype")
        key = (
            str(doc_id) if doc_id not in (None, "") else "<none>",
            str(qtype) if qtype not in (None, "") else "<none>",
        )
        groups.setdefault(key, []).append(str(row["id"]))

    target_dev = int(dev_fraction * len(rows) + 0.5)
    base_dev: dict[tuple[str, str], int] = {}
    remainders: list[tuple[float, tuple[str, str]]] = []
    for key in sorted(groups):
        exact = dev_fraction * len(groups[key])
        base_dev[key] = math.floor(exact)
        remainders.append((exact - base_dev[key], key))

    extra = max(0, min(len(rows), target_dev - sum(base_dev.values())))
    # Highest remainder first; sorted keys break ties deterministically.
    for _, key in sorted(remainders, key=lambda item: (-item[0], item[1]))[:extra]:
        if base_dev[key] < len(groups[key]):
            base_dev[key] += 1

    assignment: dict[str, str] = {}
    for key in sorted(groups):
        members = sorted(groups[key])
        rng = random.Random(f"{seed}:{key[0]}:{key[1]}")
        rng.shuffle(members)
        n_dev = base_dev[key]
        for index, qid in enumerate(members):
            assignment[qid] = "dev" if index < n_dev else "test"
    return assignment


def apply_splits(
    rows: Sequence[Mapping[str, Any]],
    assignment: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Copy ``rows`` with their ``split`` field set from ``assignment``."""
    updated: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["split"] = assignment[str(row["id"])]
        updated.append(item)
    return updated
