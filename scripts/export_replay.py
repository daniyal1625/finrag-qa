"""Export a publication-safe replay file from the frozen run-2 answers.

The output keeps the exact answer text, citations, timing, guard fields, the full
stored scorer v2 record and display-only flags. It drops retrieved text, raw
answer internals and units-line arrays; those are not needed to replay the UI.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.config import load_settings
from finrag.eval.score import NO_CITATION_SYSTEMS
from finrag.ui.replay import PROMPT_EXAMPLE_TOKENS
from finrag.ui.safety import (
    POOR_TEXT_WARNING,
    page_has_poor_text,
    unsupported_figure_warning,
)
from finrag.ui.saved_examples import ANSWERS_FILE, REPLAY_ANSWERS_FILE, RUN_DIRECTORY

FORBIDDEN_FIELDS = frozenset({"retrieved_texts", "units_lines"})
FORBIDDEN_TOP_LEVEL = frozenset({"raw", "retrieved", "retrieved_texts", "units_lines"})


def _page_number(value: Any) -> str:
    return str(value) if value not in (None, "") else ""


def _retrieved_pages(answer: Mapping[str, Any]) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    for hit in answer.get("retrieved") or []:
        if not isinstance(hit, Mapping):
            continue
        doc_id = str(hit.get("doc_id") or "")
        page = hit.get("page")
        if not doc_id or page in (None, ""):
            continue
        pages.append({"doc_id": doc_id, "page": page})
    return pages


def _citation_displays(
    answer: Mapping[str, Any], score: Mapping[str, Any], system: str
) -> tuple[list[str], list[str]]:
    """Return the two citation display lists used by the replay panel."""
    if system in NO_CITATION_SYSTEMS or not answer.get("citations"):
        return [], []
    retrieved = list(answer.get("retrieved") or [])
    units_lines = list(answer.get("units_lines") or [])
    scope = str(answer.get("scope") or "n/a")
    page_lines: list[str] = []
    unit_lines: list[str] = []
    for citation in answer.get("citations") or []:
        if not isinstance(citation, Mapping):
            continue
        doc_id = str(citation.get("doc_id") or "")
        page = _page_number(citation.get("page"))
        caution = f" {POOR_TEXT_WARNING}" if page_has_poor_text(doc_id, page) else ""
        page_line = f"{doc_id} p.{page}{caution}"
        units = "n/a"
        for index, hit in enumerate(retrieved):
            if not isinstance(hit, Mapping):
                continue
            if (
                str(hit.get("doc_id") or "") == doc_id
                and _page_number(hit.get("page")) == page
                and index < len(units_lines)
            ):
                units = str(units_lines[index]) or "n/a"
                break
        page_lines.append(page_line)
        unit_lines.append(
            f"{doc_id} p.{page}: units={units}; scope={scope}{caution}"
        )
    return page_lines, unit_lines


def _value_found(
    answer: Mapping[str, Any], score: Mapping[str, Any], system: str
) -> bool | None:
    if system in NO_CITATION_SYSTEMS:
        return None
    if score.get("abstained") is True or not score.get("candidates"):
        return None
    grounded = score.get("grounded")
    return None if grounded is None else bool(grounded)


def _has_forbidden_field(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(
            str(key) in FORBIDDEN_FIELDS or _has_forbidden_field(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_has_forbidden_field(item) for item in value)
    return False


def export_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Build one replay row without retrieved/page/chunk text."""
    answer = row.get("answer") or {}
    if not isinstance(answer, Mapping):
        answer = {}
    score = row.get("score") or {}
    if not isinstance(score, Mapping):
        score = {}
    system = str(row.get("system") or "")
    answer_text = str(answer.get("answer_text") or "")
    citations = [
        {"doc_id": str(item.get("doc_id") or ""), "page": item.get("page")}
        for item in (answer.get("citations") or [])
        if isinstance(item, Mapping)
    ]
    page_lines, unit_lines = _citation_displays(answer, score, system)
    tokens = [token for token in PROMPT_EXAMPLE_TOKENS if token in answer_text]
    exported = {
        "id": str(row.get("id") or ""),
        "system": system,
        "answer_text": answer_text,
        "citations": citations,
        "latency_ms": answer.get("latency_ms") or {},
        "guard": answer.get("guard") or "",
        "date_guard": bool(answer.get("date_guard") is True),
        "score": dict(score),
        "unsupported_figure_warning": unsupported_figure_warning(
            answer_text,
            answer.get("retrieved_texts") or (),
            abstained=bool(score.get("abstained") or answer.get("abstained")),
            value_field=answer.get("value"),
        ),
        "citation_pages": page_lines,
        "citation_units_scope": unit_lines,
        "retrieved_pages": _retrieved_pages(answer),
        "value_found_in_retrieved": _value_found(answer, score, system),
        "prompt_example_copy": bool(tokens),
        "prompt_example_tokens": tokens,
    }
    if any(key in FORBIDDEN_TOP_LEVEL for key in exported) or _has_forbidden_field(exported):
        raise ValueError(f"forbidden field in replay row {exported['id']}/{system}")
    return exported


def main() -> int:
    settings = load_settings()
    run_dir = settings.results_dir / RUN_DIRECTORY
    source = run_dir / ANSWERS_FILE
    destination = run_dir / REPLAY_ANSWERS_FILE

    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{source}:{line_number}: expected a JSON object")
            rows.append(export_row(record))

    lines = [json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows]
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")

    size = destination.stat().st_size
    print(f"Wrote {len(rows)} rows to {destination}")
    print(f"File size: {size} bytes")
    print("Fields: " + ", ".join(sorted(rows[0]) if rows else []))
    print("Warnings: unsupported=" + str(sum(bool(row["unsupported_figure_warning"]) for row in rows)))
    print("Warnings: prompt-example=" + str(sum(bool(row["prompt_example_copy"]) for row in rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
