"""Deterministic table-to-key-figure rows for the demo API.

The model's ``key_figures`` are preferred. This module is only the fallback: it reads
cells that are already printed in the top retrieved table chunk and never calculates,
scales or invents a value.
"""

from __future__ import annotations

import re
from typing import Any

from finrag.chunking.table_aware import MISSING_UNITS

MAX_FIGURE_ROWS = 5
_NUMBER_RE = re.compile(r"\d")
_VALUE_RE = re.compile(
    r"^\(?[+-]?(?:\d[\d,]*(?:\.\d+)?)(?:\s*[-\u2013]\s*[+-]?\d[\d,]*(?:\.\d+)?)?%?\)?$"
)


def _cells(line: str) -> list[str]:
    """Split a printed table row on pipes, keeping leading alignment cells."""
    parts = [cell.strip() for cell in line.split("|")]
    while parts and not parts[-1]:
        parts.pop()
    return parts


def _is_value(cell: str) -> bool:
    text = cell.strip()
    if not text:
        return False
    return bool(_VALUE_RE.match(text)) or text in {"✔", "-", "Partial"}


def _is_header(cells: list[str]) -> bool:
    filled = [cell for cell in cells if cell]
    return len(filled) >= 2 and not any(_is_value(cell) for cell in filled)


def _header_map(cells: list[str]) -> dict[int, str]:
    return {index: cell for index, cell in enumerate(cells) if cell}


def _table_body(text: str, units: str) -> list[str]:
    """Drop the provenance header and the repeated units line from a chunk."""
    lines = str(text or "").splitlines()
    if lines and lines[0].lstrip().startswith("["):
        lines = lines[1:]
    marker = (units or "").strip() or MISSING_UNITS
    for index, line in enumerate(lines):
        if line.strip() == marker:
            return lines[index + 1 :]
    return lines


def table_rows_from_chunk(
    *,
    text: str,
    page: int,
    units: str,
    scope: str,
    source: int | None = None,
) -> list[dict[str, Any]]:
    """Return up to five printed rows from one table chunk.

    Column labels come from the most recent printed header row. If a value sits in a
    column with no printed header, the deterministic positional label ``column_N`` is
    used; the value itself is always copied verbatim from the chunk.
    """
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    headers: dict[int, str] = {}

    for line in _table_body(text, units):
        cells = _cells(line)
        if not cells:
            continue
        if _is_header(cells):
            headers = _header_map(cells)
            continue
        label = cells[0]
        if not label or label.startswith("Source:"):
            continue
        if not any(_is_value(cell) for cell in cells[1:]):
            continue
        values: dict[str, str] = {}
        for index, cell in enumerate(cells[1:], start=1):
            if not cell:
                continue
            column = headers.get(index) or f"column_{index}"
            values[column] = cell
        if not values or not _NUMBER_RE.search(" ".join(values.values())):
            continue
        key = (label, "|".join(f"{k}={v}" for k, v in values.items()))
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "metric": label,
                "values": values,
                "units": (units or "").strip() or MISSING_UNITS,
                "scope": (scope or "").strip() or "n/a",
                "page": int(page),
                "source": source,
                "origin": "table",
            }
        )
        if len(rows) >= MAX_FIGURE_ROWS:
            break
    return rows
