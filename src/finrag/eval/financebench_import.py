"""Import FinanceBench's own gold answers into ``eval/questions.yaml``.

Scope: **only** the FinanceBench questions, and **only** FinanceBench's gold data. No
Pakistani figures are written by this module - those stubs stay empty until the user
verifies them against the PDFs.

What is imported per question, verbatim from the dataset:
    question      -> question text
    answer        -> the single gold answer string
    evidence      -> evidence_page_num (0-based in the dataset) -> project 1-based page
    financebench_id, doc_name -> recorded in ``notes`` for traceability
    answer_type and scoring fields -> copied from the dataset answer only

Page mapping is not assumed: the script checks the dataset's 0-based *and* 1-based
readings against the parsed PDF text and only writes the offset that the PDFs confirm
(``--check-only`` prints the evidence and writes nothing).

The generated block in ``eval/questions.yaml`` is delimited by markers and replaced
wholesale, so re-running is idempotent and hand-written questions are never touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from finrag.eval.financebench import DATA_FILES, RAW_BASE
from finrag.ingest.http import fetch_cached
from finrag.ingest.parse import pages_path, read_pages
from finrag.ingest.sources import READY, load_manifest

BLOCK_START = "# BEGIN financebench:generated - written by scripts/import_financebench.py"
BLOCK_END = "# END financebench:generated"
TAG = "financebench_doc_name"

# Schema-only annotation for the imported rows. The question, answer, page and notes
# remain exactly as the dataset supplies them; these two labels are our classification.
# Unknown future ids default to text/text rather than failing the import.
QTYPE_BY_ID: dict[str, str] = {
    "fb-amd-00222": "derived",
    "fb-amd-00563": "text",
    "fb-amd-00757": "lookup",
    "fb-amd-00917": "text",
    "fb-amd-00995": "text",
    "fb-amd-01198": "text",
    "fb-amd-01279": "derived",
    "fb-aexp-00476": "lookup",
    "fb-aexp-00720": "text",
    "fb-aexp-00723": "text",
    "fb-aexp-01028": "lookup",
    "fb-aexp-01351": "derived",
    "fb-aexp-01964": "lookup",
    "fb-aexp-01981": "lookup",
}

# Scoring metadata for the generated rows. Every phrase is copied from the dataset's
# own answer. A nested list is an any-of group; every item/group must match.
SCORING_BY_ID: dict[str, dict[str, object]] = {
    "fb-amd-00222": {
        "answer_type": "number",
        "gold_value": 1.57,
        "unit": "ratio",
        "tolerance_abs": 0.01,
    },
    "fb-amd-00563": {"answer_type": "text", "must_include": [["Data Center"]]},
    "fb-amd-00757": {
        "answer_type": "text",
        "must_include": [["yes"], ["16%", "16 percent"]],
    },
    "fb-amd-00917": {
        "answer_type": "text",
        "must_include": [["amortization"], ["Xilinx"]],
    },
    "fb-amd-00995": {
        "answer_type": "text",
        "must_include": [["server"], ["GPU", "graphics"], ["FPGA", "Adaptive SoC", "SoC"]],
    },
    "fb-amd-01198": {
        "answer_type": "text",
        "must_include": [["EPYC"], ["semi-custom"], ["Xilinx"]],
    },
    "fb-amd-01279": {
        "answer_type": "text",
        "grading": "manual",
        "rubric": "must identify operating activities as the largest cash source",
    },
    "fb-aexp-00476": {
        "answer_type": "text",
        "must_include": [["none", "no debt securities", "not registered"]],
    },
    "fb-aexp-00720": {
        "answer_type": "text",
        "grading": "manual",
        "rubric": "says gross margin is not a measure used for American Express",
    },
    "fb-aexp-00723": {
        "answer_type": "text",
        "grading": "manual",
        "rubric": "says operating margin is not a measure used for American Express",
    },
    "fb-aexp-01028": {
        "answer_type": "text",
        "must_include": [
            ["United States", "U.S."],
            ["EMEA"],
            ["APAC", "Asia Pacific"],
            ["LACC", "Latin America"],
        ],
    },
    "fb-aexp-01351": {
        "answer_type": "text",
        "must_include": [["24.6"], ["21.6"]],
    },
    "fb-aexp-01964": {"answer_type": "text", "must_include": [["deposits"]]},
    "fb-aexp-01981": {
        "answer_type": "text",
        "must_include": [["yes"]],
        "must_not_include": ["not able", "unable"],
    },
}

# Candidate page conventions to test against the parsed PDFs.
PAGE_OFFSETS = (0, 1)
MIN_COVERAGE = 0.55
WORD = re.compile(r"[a-z0-9]+")


# --------------------------------------------------------------------------- #
# pure helpers (unit-tested)
# --------------------------------------------------------------------------- #
def select_rows(rows: Iterable[Mapping[str, Any]], doc_names: Iterable[str]) -> list[dict]:
    """Rows for the given documents, sorted by (doc_name, financebench_id)."""
    wanted = {name for name in doc_names}
    picked = [dict(row) for row in rows if str(row.get("doc_name")) in wanted]
    return sorted(picked, key=lambda row: (str(row["doc_name"]), str(row.get("financebench_id"))))


def evidence_pages(row: Mapping[str, Any], offset: int) -> list[int]:
    """Sorted page numbers (``offset`` applied) from the row's evidence blocks."""
    pages: set[int] = set()
    for item in row.get("evidence") or []:
        raw = item.get("evidence_page_num")
        if raw is None:
            continue
        pages.add(int(raw) + offset)
    return sorted(pages)


def token_coverage(evidence_text: str, page_text: str) -> float:
    """Fraction of the evidence's content words that occur on the candidate page."""
    words = [word for word in WORD.findall(str(evidence_text).lower()) if len(word) >= 4]
    if not words:
        return 0.0
    page_words = set(WORD.findall(str(page_text).lower()))
    return sum(1 for word in words if word in page_words) / len(words)


def mean_coverage(rows: Sequence[Mapping[str, Any]], pages_by_number: Mapping[int, str], offset: int) -> float:
    """Mean token coverage of every evidence block at ``offset``; missing pages count 0."""
    scores: list[float] = []
    for row in rows:
        for item in row.get("evidence") or []:
            raw = item.get("evidence_page_num")
            if raw is None:
                continue
            text = pages_by_number.get(int(raw) + offset, "")
            scores.append(token_coverage(item.get("evidence_text", ""), text))
    return sum(scores) / len(scores) if scores else 0.0


def choose_offset(
    rows: Sequence[Mapping[str, Any]],
    pages_by_number: Mapping[int, str],
    *,
    offsets: Sequence[int] = PAGE_OFFSETS,
    min_coverage: float = MIN_COVERAGE,
) -> tuple[int, dict[int, float]]:
    """Pick the page convention the PDFs actually confirm.

    Raises ``ValueError`` when no candidate reaches ``min_coverage`` or the two best
    candidates tie - the caller must report that instead of guessing.
    """
    scores = {offset: round(mean_coverage(rows, pages_by_number, offset), 4) for offset in offsets}
    best = max(scores, key=lambda offset: scores[offset])
    if scores[best] < min_coverage:
        raise ValueError(
            f"no page convention reached {min_coverage:.0%} mean evidence coverage: {scores}. "
            "The parsed PDF text does not support the dataset's page numbers; do not import."
        )
    ranked = sorted(scores.values(), reverse=True)
    if len(ranked) > 1 and ranked[0] == ranked[1]:
        raise ValueError(f"ambiguous page convention, coverage ties: {scores}")
    return best, scores


def question_for(
    row: Mapping[str, Any],
    *,
    doc_id: str,
    offset: int,
    prefix: str,
    split: str = "test",
) -> dict:
    """Build one eval question from a FinanceBench row (no data invented).

    ``split`` is passed in from the existing eval set so re-importing the generated
    block does not reset a recomputed dev/test assignment back to ``test``.
    """
    pages = evidence_pages(row, offset)
    fb_id = str(row.get("financebench_id") or "")
    serial = fb_id.rsplit("_", 1)[-1]
    dataset_pages = evidence_pages(row, 0)
    note = (
        f"FinanceBench {fb_id} ({row.get('doc_name')}); dataset evidence_page_num "
        f"{dataset_pages[0] if dataset_pages else 'n/a'} (0-based) -> page {pages[0] if pages else 'n/a'}"
    )
    if len(pages) > 1:
        note += f"; evidence spans pages {pages}"
    note += "; gold answer copied from the dataset, not computed here"
    qid = f"{prefix}-{serial}"
    scoring = SCORING_BY_ID.get(qid, {"answer_type": "text"})
    question = {
        "id": qid,
        "category": "financebench",
        "qtype": QTYPE_BY_ID.get(qid, "text"),
        "answer_type": scoring["answer_type"],
        "split": split,
        "question": " ".join(str(row.get("question", "")).split()),
        "answers": [" ".join(str(row.get("answer", "")).split())],
        "doc_id": doc_id,
        "page": pages[0] if pages else None,
        "notes": note,
    }
    for key in (
        "gold_value",
        "unit",
        "scale",
        "tolerance_abs",
        "must_include",
        "must_not_include",
        "grading",
        "rubric",
    ):
        if key in scoring:
            question[key] = scoring[key]
    return question


def render_block(questions: Sequence[Mapping[str, Any]]) -> str:
    """YAML text for the questions, indented under ``questions:`` and marker-free."""
    dumped = yaml.safe_dump(
        list(questions),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=100,
    )
    return "\n".join(f"  {line}" if line.strip() else line for line in dumped.splitlines())


def replace_block(text: str, block: str) -> str:
    """Replace the delimited generated section, keeping everything else byte-identical."""
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == BLOCK_START)
        end = next(i for i, line in enumerate(lines) if line.strip() == BLOCK_END)
    except StopIteration as exc:
        raise ValueError(
            f"eval/questions.yaml is missing the generated-block markers "
            f"({BLOCK_START!r} .. {BLOCK_END!r})"
        ) from exc
    if end < start:
        raise ValueError("generated-block end marker appears before the start marker")
    replacement = [BLOCK_START, *block.rstrip("\n").splitlines(), BLOCK_END]
    return "\n".join([*lines[:start], *replacement, *lines[end + 1 :]]) + "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# I/O driver
# --------------------------------------------------------------------------- #
def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import FinanceBench gold answers for the corpus 10-Ks."
    )
    parser.add_argument("--check-only", action="store_true", help="verify pages, write nothing")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    from finrag.config import load_settings
    from finrag.logging_utils import configure_logging

    settings = load_settings(args.config)
    configure_logging(settings.project.log_level)

    manifest = load_manifest(settings.sources_path)
    targets = {
        str(source.extra[TAG]): source
        for source in manifest.documents
        if source.status == READY and source.extra.get(TAG)
    }
    if not targets:
        print(f"error: no ready source carries a {TAG!r} field", file=sys.stderr)
        return 1

    cache = settings.raw_dir / "financebench"
    inputs = [fetch_cached(f"{RAW_BASE}/data/{name}", cache / name, settings.ingest.user_agent)
              for name in DATA_FILES]
    rows = select_rows(read_jsonl(inputs[0]), targets)
    if not rows:
        print("error: no FinanceBench rows for the configured documents", file=sys.stderr)
        return 1

    by_doc: dict[str, list[dict]] = {}
    for row in rows:
        by_doc.setdefault(str(row["doc_name"]), []).append(row)

    imported: list[dict] = []
    report: dict[str, Any] = {
        "inputs": {
            str(path.name): {"sha256": sha256_text(path.read_text(encoding="utf-8")),
                             "rows": len(read_jsonl(path))}
            for path in inputs
        },
        "documents": {},
    }

    for doc_name, doc_rows in sorted(by_doc.items()):
        source = targets[doc_name]
        parsed = pages_path(settings, source.id)
        if not parsed.exists():
            print(f"error: {parsed} not found - run `make parse` first", file=sys.stderr)
            return 1
        pages_by_number = {int(rec["page"]): rec["text"] for rec in read_pages(parsed)}
        offset, scores = choose_offset(doc_rows, pages_by_number)
        print(
            f"{doc_name} -> {source.id}: {len(doc_rows)} questions, "
            f"page offset +{offset} confirmed (coverage {scores})"
        )
        report["documents"][doc_name] = {
            "doc_id": source.id,
            "questions": len(doc_rows),
            "page_offset": offset,
            "coverage": scores,
        }
        prefix = "fb-" + ("amd" if "AMD" in doc_name else "aexp")
        for row in doc_rows:
            question = question_for(row, doc_id=source.id, offset=offset, prefix=prefix)
            if not question["answers"][0]:
                print(f"error: {question['id']} has an empty gold answer", file=sys.stderr)
                return 1
            imported.append(question)
            print(
                f"  {question['id']:14} p{question['page']!s:>4}  "
                f"{question['question'][:70].encode('ascii', 'replace').decode()}"
            )

    report["questions"] = imported
    out = settings.processed_dir / "financebench_imported.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nprovenance: {out}")

    if args.check_only:
        print("check-only: eval/questions.yaml untouched")
        return 0

    questions_file = settings.questions_path
    original = questions_file.read_text(encoding="utf-8")
    existing_splits: dict[str, str] = {}
    try:
        existing_payload = yaml.safe_load(original) or {}
        for item in existing_payload.get("questions", []):
            if item.get("id") and item.get("split"):
                existing_splits[str(item["id"])] = str(item["split"])
    except yaml.YAMLError as exc:
        print(f"error: cannot read {questions_file}: {exc}", file=sys.stderr)
        return 1
    for item in imported:
        item["split"] = existing_splits.get(item["id"], item["split"])
    updated = replace_block(original, render_block(imported))
    questions_file.write_text(updated, encoding="utf-8")
    print(f"wrote {len(imported)} FinanceBench questions into {questions_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
