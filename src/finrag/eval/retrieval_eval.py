"""Stage 5: chunk-coverage audit and retrieval-only evaluation (no generation).

Everything that can be tested without a model is a pure function here: evidence
matching, page recall/MRR, percentiles, aggregation and formatting. I/O helpers
load the cached chunks and write the aggregate CSVs plus the markdown report.
"""

from __future__ import annotations

import csv
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from finrag.chunking.table_aware import MISSING_UNITS, normalize_for_search
from finrag.eval.metrics import numeric_match, phrase_matches
from finrag.retrieval import Hit

K_VALUES = (1, 3, 5, 10)
LATENCY_KEYS = ("embedding_s", "dense_search_s", "bm25_s", "rerank_s", "total_s")
_PAREN_NUMBER_RE = re.compile(r"\((-?\d[\d,]*(?:\.\d+)?)\)")


# -- pure helpers -----------------------------------------------------------
def searchable_text(text: str) -> str:
    """Normalise printed numbers before evidence matching.

    Reuses the Stage 4 search normaliser and additionally turns parenthesised
    negatives such as ``(1,234)`` into ``-1,234``.
    """
    return _PAREN_NUMBER_RE.sub(r"-\1", normalize_for_search(str(text)))


def gold_pages(row: dict[str, Any]) -> list[int]:
    """All PDF pages marked as gold; fall back to ``page`` for FinanceBench rows."""
    raw = row.get("gold_pages_pdf") or []
    if isinstance(raw, (str, int)):
        raw = [raw]
    if not raw and row.get("page") is not None:
        raw = [row["page"]]
    return sorted({int(page) for page in raw if page is not None})


def is_derived(row: dict[str, Any]) -> bool:
    return str(row.get("qtype", "")).lower() == "derived"


def evidence_kind(row: dict[str, Any]) -> str:
    """``number``, ``text``, ``derived`` or ``na``.

    Derived questions with operands use operand-set evidence; derived questions
    with no operands are evidence N/A (e.g. fb-amd-00222).
    """
    if is_derived(row):
        operands = row.get("operands")
        return "derived" if operands else "na"
    if row.get("gold_value") is not None:
        return "number"
    if row.get("must_include"):
        return "text"
    return "na"


def _operand_value(raw: Any) -> float | None:
    text = str(raw).strip().replace(",", "").replace("%", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def operand_in_texts(texts: list[str], operand: Any) -> bool:
    """True when one operand appears in any printed form across texts."""
    value = _operand_value(operand)
    normalized = [searchable_text(text) for text in texts]
    if value is not None and any(
        numeric_match(text, value, tolerance_rel=0.005) == 1.0 for text in normalized
    ):
        return True
    needle = searchable_text(str(operand))
    return bool(needle) and any(needle in text for text in normalized)


def operands_in_texts(texts: list[str], row: dict[str, Any]) -> bool | None:
    """Derived evidence: ALL operands present across the given chunks."""
    operands = row.get("operands")
    if not operands:
        return None
    return all(operand_in_texts(texts, operand) for operand in operands)


def number_in_texts(texts: list[str], row: dict[str, Any]) -> bool:
    """Any printed form of the gold value on these chunks, including scaled forms."""
    gold = row.get("gold_value")
    if gold is None:
        return False
    return any(
        numeric_match(
            searchable_text(text),
            gold,
            tolerance_abs=row.get("tolerance_abs"),
            tolerance_rel=row.get("tolerance_rel", 0.005),
            scale=row.get("scale"),
        )
        == 1.0
        for text in texts
    )


def text_in_texts(texts: list[str], row: dict[str, Any]) -> bool:
    """Every must_include group has at least one alternative somewhere on the page."""
    groups = row.get("must_include") or []
    if not groups:
        return False
    normalized = [searchable_text(text) for text in texts]
    return all(
        any(phrase_matches(str(alternative), text) for text in normalized for alternative in group)
        for group in groups
    )


def evidence_in_texts(texts: list[str], row: dict[str, Any]) -> bool | None:
    """Evidence present over a set of chunks; ``None`` when not applicable."""
    kind = evidence_kind(row)
    if kind == "derived":
        return operands_in_texts(texts, row)
    if kind == "number":
        return number_in_texts(texts, row)
    if kind == "text":
        return text_in_texts(texts, row)
    return None


def page_recall(hits: list[Hit], pages: list[int], k: int) -> float:
    """1.0 when any chunk in the top-k sits on any gold page."""
    relevant = set(pages)
    return float(any(hit.page in relevant for hit in hits[:k])) if relevant else 0.0


def page_mrr(hits: list[Hit], pages: list[int]) -> float:
    """Reciprocal rank of the first chunk on any gold page."""
    relevant = set(pages)
    for rank, hit in enumerate(hits, start=1):
        if hit.page in relevant:
            return 1.0 / rank
    return 0.0


def evidence_recall(hits: list[Hit], row: dict[str, Any], k: int) -> float | None:
    """Evidence recall@k. ``None`` when evidence is not applicable.

    Number/text: any top-k chunk contains the evidence.
    Derived with operands: ALL operands appear somewhere across the top-k chunks
    (not the computed gold value). Derived with no operands is N/A.
    """
    if evidence_kind(row) == "na":
        return None
    topk = [hit.text for hit in hits[:k]]
    if is_derived(row):
        return float(evidence_in_texts(topk, row) is True)
    return float(any(evidence_in_texts([text], row) is True for text in topk))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: list[float], quantile: float) -> float:
    """Deterministic linear-interpolation percentile (0 <= quantile <= 1)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def snippet(text: str, limit: int = 220) -> str:
    compact = " ".join(str(text).split())
    return compact if len(compact) <= limit else compact[: limit - 3] + "..."


def format_table(headers: list[str], rows: list[list[Any]]) -> str:
    """A markdown pipe table that is also readable as plain console output."""
    cells = [[str(value) for value in row] for row in rows]
    widths = [len(str(header)) for header in headers]
    for row in cells:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))

    def line(values: list[str]) -> str:
        return "| " + " | ".join(value.ljust(widths[i]) for i, value in enumerate(values)) + " |"

    divider = "| " + " | ".join("-" * width for width in widths) + " |"
    return "\n".join([line(headers), divider, *(line(row) for row in cells)])


# -- coverage audit ---------------------------------------------------------
@dataclass(frozen=True)
class CoverageRow:
    qid: str
    doc_id: str
    pages: tuple[int, ...]
    kind: str
    basic_page: bool
    basic_evidence: bool | None
    improved_page: bool
    improved_evidence: bool | None
    failures: tuple[str, ...]
    diagnoses: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()


@dataclass(frozen=True)
class CoverageReport:
    rows: list[CoverageRow]
    basic_total: int
    improved_total: int
    table_total: int
    table_with_units: int
    scope_by_doc: dict[str, dict[str, int]]
    scope_all_by_doc: dict[str, dict[str, int]]
    not_applicable: list[str]
    diagnosis_counts: dict[str, int] | None = None


def _chunks_by_page(chunks: list[dict[str, Any]]) -> dict[tuple[str, int], list[str]]:
    result: dict[tuple[str, int], list[str]] = defaultdict(list)
    for chunk in chunks:
        key = (str(chunk["doc_id"]), int(chunk["page"]))
        result[key].append(str(chunk.get("search_text") or chunk.get("text") or ""))
    return dict(result)


def _scope_by_doc(chunks: list[dict[str, Any]], *, table_only: bool) -> dict[str, dict[str, int]]:
    result: dict[str, Counter[str]] = defaultdict(Counter)
    for chunk in chunks:
        if table_only and chunk.get("chunk_type") != "table":
            continue
        result[str(chunk["doc_id"])][str(chunk.get("scope", "unknown"))] += 1
    return {
        doc: {scope: counts.get(scope, 0) for scope in ("consolidated", "unconsolidated", "unknown")}
        for doc, counts in sorted(result.items())
    }


def missing_evidence_items(texts: list[str], question: dict[str, Any]) -> list[str]:
    """Concrete missing operands/values/groups, for audit failure reports."""
    kind = evidence_kind(question)
    if kind == "derived":
        return [str(op) for op in (question.get("operands") or []) if not operand_in_texts(texts, op)]
    if kind == "number":
        return (
            []
            if number_in_texts(texts, question)
            else [f"{question.get('gold_value')} ({question.get('scale')})"]
        )
    if kind == "text":
        normalized = [searchable_text(text) for text in texts]
        return [
            " OR ".join(str(alt) for alt in group)
            for group in (question.get("must_include") or [])
            if not any(phrase_matches(str(alt), text) for text in normalized for alt in group)
        ]
    return []


def _diagnose_one_failure(
    system: str,
    question: dict[str, Any],
    pages: list[int],
    page_texts: dict[tuple[str, int], str],
    table_texts: dict[tuple[str, int], list[str]],
    system_pages: dict[tuple[str, int], list[str]],
) -> tuple[str, tuple[str, ...]]:
    """Map a coverage miss to (a) table not extracted, (b) mangled number, (c) other chunk, (d) other."""
    doc = str(question["doc_id"])
    gold_text = [page_texts.get((doc, page), "") for page in pages]
    gold_table = [text for page in pages for text in table_texts.get((doc, page), [])]
    all_texts = [text for (chunk_doc, _), values in system_pages.items() if chunk_doc == doc for text in values]
    chunks_here = [text for page in pages for text in system_pages.get((doc, page), [])]
    missing = missing_evidence_items(chunks_here, question)
    gold_missing = missing_evidence_items(gold_text, question)

    if evidence_in_texts(gold_table, question) is True:
        return "(a) table not extracted", tuple(missing)
    if evidence_in_texts(all_texts, question) is True and not chunks_here:
        return "(a) table not extracted", tuple(missing)
    if evidence_in_texts(gold_text, question) is True:
        # Number fully present on the raw page, but chunking split/mangled it across parts.
        if evidence_kind(question) == "number" or is_derived(question):
            return "(b) number split/mangled in chunk text", tuple(missing)
        return "(c) value on page but in different chunk than expected", tuple(missing)
    if evidence_in_texts(all_texts, question) is True:
        return "(c) value on page but in different chunk than expected", tuple(gold_missing)
    if evidence_kind(question) == "number" and any(
        re.search(r"\b(?:six|seven|eight|nine|ten)\s*[-]\s*\d+\b", text, re.I)
        for text in gold_text
    ):
        return "(b) number split/mangled in chunk text", tuple(missing)
    return "(d) other", tuple(missing or gold_missing)


def audit_coverage(
    basic_chunks: list[dict[str, Any]],
    improved_chunks: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    *,
    page_texts: dict[tuple[str, int], str] | None = None,
    table_texts: dict[tuple[str, int], list[str]] | None = None,
) -> CoverageReport:
    """Retrieval-free coverage: gold pages and evidence must exist in cached chunks."""
    basic_pages = _chunks_by_page(basic_chunks)
    improved_pages = _chunks_by_page(improved_chunks)
    page_texts = page_texts or {}
    table_texts = table_texts or {}
    rows: list[CoverageRow] = []
    not_applicable: list[str] = []
    diagnosis_counts: Counter[str] = Counter()

    for question in questions:
        doc = str(question["doc_id"])
        pages = gold_pages(question)
        kind = evidence_kind(question)
        failures: list[str] = []
        diagnoses: list[str] = []
        all_missing: list[str] = []
        page_flags: dict[str, bool] = {}
        evidence_flags: dict[str, bool | None] = {}
        for system, mapping in (("basic", basic_pages), ("improved", improved_pages)):
            texts = [text for page in pages for text in mapping.get((doc, page), [])]
            has_page = bool(texts)
            has_evidence = evidence_in_texts(texts, question) if has_page else None
            if has_evidence is None and has_page:
                not_applicable.append(question["id"])
            page_flags[system] = has_page
            evidence_flags[system] = has_evidence
            if not has_page:
                failures.append(f"{system}: no chunk on gold page(s) {pages}")
                diagnosis, missing = _diagnose_one_failure(
                    system, question, pages, page_texts, table_texts, mapping
                )
                diagnoses.append(f"{system}: {diagnosis}")
                all_missing.extend(f"{system}: {item}" for item in missing)
            elif has_evidence is False:
                detail = (
                    f"operands={question.get('operands')}"
                    if kind == "derived"
                    else (
                        f"gold_value={question['gold_value']} ({question.get('scale')})"
                        if kind == "number"
                        else f"must_include={question.get('must_include')}"
                    )
                )
                failures.append(
                    f"{system}: {kind} evidence absent from gold page(s) {pages}; {detail}"
                )
                diagnosis, missing = _diagnose_one_failure(
                    system, question, pages, page_texts, table_texts, mapping
                )
                diagnoses.append(f"{system}: {diagnosis}")
                diagnosis_counts[diagnosis] += 1
                all_missing.extend(f"{system}: {item}" for item in missing)
        rows.append(
            CoverageRow(
                qid=str(question["id"]),
                doc_id=doc,
                pages=tuple(pages),
                kind=kind,
                basic_page=page_flags["basic"],
                basic_evidence=evidence_flags["basic"],
                improved_page=page_flags["improved"],
                improved_evidence=evidence_flags["improved"],
                failures=tuple(failures),
                diagnoses=tuple(diagnoses),
                missing=tuple(all_missing),
            )
        )

    table_chunks = [chunk for chunk in improved_chunks if chunk.get("chunk_type") == "table"]
    with_units = sum(
        1 for chunk in table_chunks if str(chunk.get("units", MISSING_UNITS)) != MISSING_UNITS
    )
    return CoverageReport(
        rows=rows,
        basic_total=len(basic_chunks),
        improved_total=len(improved_chunks),
        table_total=len(table_chunks),
        table_with_units=with_units,
        scope_by_doc=_scope_by_doc(improved_chunks, table_only=True),
        scope_all_by_doc=_scope_by_doc(improved_chunks, table_only=False),
        not_applicable=sorted(set(not_applicable)),
        diagnosis_counts=dict(sorted(diagnosis_counts.items())),
    )


def format_coverage(report: CoverageReport) -> str:
    """Print every failing id with a reason; no fixes are applied here."""
    lines = [
        "## Chunk coverage (no retrieval)",
        "",
        f"basic chunks: {report.basic_total}; improved chunks: {report.improved_total}",
        (
            f"improved table chunks with a units line: {report.table_with_units}/"
            f"{report.table_total} = "
            f"{100.0 * report.table_with_units / report.table_total:.1f}%"
            if report.table_total
            else "improved table chunks with a units line: n/a (no table chunks)"
        ),
        "",
        "Gold page/evidence presence by question (page = any chunk on any gold page; "
        "evidence = gold value in any printed form or every must_include group covered "
        "across that page's chunks):",
        "",
    ]
    headers = ["question", "doc", "pages", "kind", "basic page", "basic evidence", "improved page", "improved evidence"]
    body = [
        [
            row.qid,
            row.doc_id,
            ",".join(str(page) for page in row.pages),
            row.kind,
            "yes" if row.basic_page else "NO",
            "n/a" if row.basic_evidence is None else ("yes" if row.basic_evidence else "NO"),
            "yes" if row.improved_page else "NO",
            "n/a" if row.improved_evidence is None else ("yes" if row.improved_evidence else "NO"),
        ]
        for row in report.rows
    ]
    lines.append(format_table(headers, body))
    failures = [
        (row.qid, reason, diagnosis, row.pages, row.missing)
        for row in report.rows
        for reason, diagnosis in zip(row.failures, row.diagnoses, strict=True)
    ]
    lines.extend(
        [
            "",
            f"Failing question ids ({len(failures)} system-level failures):",
        ]
    )
    for qid, reason, diagnosis, pages, missing in failures:
        lines.append(f"- {qid}: gold pages {list(pages)}; missing: {', '.join(missing) or 'unknown'}")
        lines.append(f"    diagnosis: {diagnosis}; {reason}")
    if not failures:
        lines.append("- none")
    lines.extend(
        [
            "",
            "Diagnosis counts:",
            "",
        ]
    )
    if report.diagnosis_counts:
        lines.append(
            format_table(
                ["diagnosis", "count"],
                [[name, count] for name, count in sorted(report.diagnosis_counts.items())],
            )
        )
    else:
        lines.append("- none")
    lines.extend(
        [
            "",
            "Derived questions use ALL operands across the top-k (computed gold value is not "
            "the evidence target); derived questions without operands are evidence N/A. "
            f"Evidence N/A ids: {', '.join(report.not_applicable) or 'none'}",
            "",
            "Scope distribution of improved table chunks by document:",
            "",
        ]
    )
    scope_rows = [
        [doc, counts["consolidated"], counts["unconsolidated"], counts["unknown"]]
        for doc, counts in report.scope_by_doc.items()
    ]
    lines.append(format_table(["document", "consolidated", "unconsolidated", "unknown"], scope_rows))
    lines.extend(["", "Scope distribution of all improved chunks by document:", ""])
    all_rows = [
        [doc, counts["consolidated"], counts["unconsolidated"], counts["unknown"]]
        for doc, counts in report.scope_all_by_doc.items()
    ]
    lines.append(format_table(["document", "consolidated", "unconsolidated", "unknown"], all_rows))
    return "\n".join(lines) + "\n"


# -- retrieval metrics ------------------------------------------------------
def question_record(
    question: dict[str, Any],
    mode: str,
    variant: str,
    hits: list[Hit],
    timings: dict[str, float],
    improved_snippet: str,
) -> dict[str, Any]:
    """One scored question; kept in memory only (never written per-question)."""
    pages = gold_pages(question)
    record: dict[str, Any] = {
        "mode": mode,
        "variant": variant,
        "id": str(question["id"]),
        "question": str(question["question"]),
        "doc_id": str(question["doc_id"]),
        "document": str(question["doc_id"]),
        "qtype": str(question.get("qtype")),
        "split": str(question.get("split", "test")),
        "kind": evidence_kind(question),
        "gold_page": ",".join(str(page) for page in pages),
        "page_mrr": page_mrr(hits, pages),
        "gold_chunk_snippet": improved_snippet,
        "top_page": hits[0].page if hits else None,
        "top_type": hits[0].chunk_type if hits else "",
        "top_chunk_snippet": snippet(hits[0].text) if hits else "",
    }
    for k in K_VALUES:
        record[f"page_recall@{k}"] = page_recall(hits, pages, k)
        record[f"evidence_recall@{k}"] = evidence_recall(hits, question, k)
    for key in LATENCY_KEYS:
        record[key] = float(timings.get(key, 0.0))
    return record


def aggregate_records(records: list[dict[str, Any]], group_by: str) -> list[dict[str, Any]]:
    """Aggregate overall or by document/qtype/split, with deterministic ordering."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = "doc_id" if group_by == "document" else group_by
        value = "overall" if group_by == "overall" else str(record[key])
        groups[(record["mode"], record["variant"], value)].append(record)

    result: list[dict[str, Any]] = []
    for (mode, variant, value), rows in sorted(groups.items()):
        row: dict[str, Any] = {
            "mode": mode,
            "variant": variant,
            group_by: value,
            "n_questions": len(rows),
            "n_evidence": sum(1 for item in rows if item["kind"] != "na"),
        }
        for k in K_VALUES:
            row[f"page_recall@{k}"] = round(mean([item[f"page_recall@{k}"] for item in rows]), 4)
            applicable = [item[f"evidence_recall@{k}"] for item in rows if item[f"evidence_recall@{k}"] is not None]
            row[f"evidence_recall@{k}"] = round(mean(applicable), 4) if applicable else None
        row["page_mrr"] = round(mean([item["page_mrr"] for item in rows]), 4)
        for key in LATENCY_KEYS:
            values = [item[key] * 1000.0 for item in rows]
            row[f"{key}_median_ms"] = round(statistics.median(values), 2)
            row[f"{key}_p95_ms"] = round(percentile(values, 0.95), 2)
        result.append(row)
    return result


def format_metrics(grouped: list[dict[str, Any]], group_by: str) -> str:
    label = "variant" if group_by == "overall" else group_by
    headers = [label, "n", "P@1", "P@3", "P@5", "P@10", "E@1", "E@3", "E@5", "E@10", "MRR"]
    rows: list[list[Any]] = []
    for row in grouped:
        rows.append(
            [
                (
                    f"{row['mode']} / {row['variant']}"
                    if group_by == "overall"
                    else f"{row['mode']} / {row[group_by]}"
                ),
                row["n_questions"],
                *[f"{row[f'page_recall@{k}']:.3f}" for k in K_VALUES],
                *[
                    "n/a" if row[f"evidence_recall@{k}"] is None else f"{row[f'evidence_recall@{k}']:.3f}"
                    for k in K_VALUES
                ],
                f"{row['page_mrr']:.3f}",
            ]
        )
    return format_table(headers, rows)


def format_latency(grouped: list[dict[str, Any]], group_by: str) -> str:
    headers = [
        group_by,
        "embed med/p95",
        "chroma med/p95",
        "bm25 med/p95",
        "rerank med/p95",
        "total med/p95",
    ]
    rows: list[list[Any]] = []
    for row in grouped:
        pairs = [
            f"{row[f'{key}_median_ms']:.1f}/{row[f'{key}_p95_ms']:.1f}"
            for key in LATENCY_KEYS
        ]
        rows.append([f"{row['mode']} / {row[group_by]}", *pairs])
    return "\n".join([format_table(headers, rows), "", "All latency figures in milliseconds (median/p95)."])


def worst_dev_misses(records: list[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    """Ten worst dev misses for the primary reranked system, doc-given mode only."""
    candidates = [
        record
        for record in records
        if record["mode"] == "doc_given"
        and record["variant"] == "hybrid_rerank_improved"
        and record["split"] == "dev"
        and record["page_mrr"] < 1.0
    ]
    return sorted(
        candidates,
        key=lambda row: (
            row["page_mrr"],
            row["page_recall@10"],
            -row["top_page"] if row["top_page"] is not None else 0,
            row["id"],
        ),
    )[:limit]


def format_worst_misses(misses: list[dict[str, Any]]) -> str:
    if not misses:
        return "No dev misses for hybrid_rerank_improved (doc_given)."
    blocks: list[str] = []
    for rank, miss in enumerate(misses, start=1):
        blocks.append(
            "\n".join(
                [
                    f"{rank}. {miss['id']} [{miss['qtype']}, {miss['doc_id']}]",
                    f"   question: {miss['question']}",
                    f"   gold page: {miss['gold_page']}",
                    f"   gold-page chunk: {miss['gold_chunk_snippet']}",
                    f"   top retrieved: page {miss['top_page']} ({miss['top_type']}): "
                    f"{miss['top_chunk_snippet']}",
                ]
            )
        )
    return "\n\n".join(blocks)


# -- writers ----------------------------------------------------------------
def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Deterministic CSV writer: column order follows the first row's insertion order."""
    if not rows:
        raise ValueError(f"cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_bootstrap_ci(
    improved: list[float],
    basic: list[float],
    *,
    seed: int = 42,
    resamples: int = 10000,
) -> tuple[float, float, float]:
    """95% percentile CI for mean(improved)-mean(basic) over paired per-question scores."""
    if len(improved) != len(basic) or not improved:
        raise ValueError("paired bootstrap needs equal, non-empty score lists")
    diffs = [float(a) - float(b) for a, b in zip(improved, basic, strict=True)]
    observed = mean(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    boot: list[float] = []
    for _ in range(resamples):
        boot.append(mean([diffs[rng.randrange(n)] for _ in range(n)]))
    boot.sort()
    lower = percentile(boot, 0.025)
    upper = percentile(boot, 0.975)
    return observed, lower, upper


def write_retrieval_results(
    out_dir: Path,
    grouped: dict[str, list[dict[str, Any]]],
    coverage: CoverageReport | None,
    misses: list[dict[str, Any]],
    notes: list[str],
) -> dict[str, str]:
    """Write retrieval_*.csv files and the markdown summary; return written paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for group_by in ("overall", "document", "qtype", "split"):
        path = out_dir / f"retrieval_{group_by}.csv"
        write_csv(path, grouped[group_by])
        paths[group_by] = str(path)

    summary = out_dir / "retrieval_summary.md"
    sections: list[str] = [
        "# Stage 5 retrieval evaluation",
        "",
        "Retrieval only: no generation, no LLM calls, no gold-answer edits.",
        "",
        "Page Recall@k = any retrieved chunk on any gold page; Evidence Recall@k = "
        "gold value (any printed form, scaled) or all must_include groups in a top-k "
        "chunk. Derived questions require ALL operands across the top-k chunks, never "
        "the computed gold value; derived questions with no operands are N/A. "
        "MRR = reciprocal rank of the first gold-page chunk. Evidence metrics exclude "
        "rows with no applicable evidence.",
        "",
    ]
    if coverage is not None:
        sections.append(format_coverage(coverage))
    for group_by, label in (
        ("overall", "Overall"),
        ("document", "By document"),
        ("qtype", "By question type"),
        ("split", "By split"),
    ):
        sections.extend(["", f"## {label}", "", format_metrics(grouped[group_by], group_by)])
    sections.extend(
        [
            "",
            "## Latency (median/p95 ms)",
            "",
            format_latency(grouped["overall"], "overall"),
            "",
            "## Ten worst dev misses (hybrid_rerank_improved, doc-given only)",
            "",
            format_worst_misses(misses),
            "",
            "## Notes",
            "",
            *[f"- {note}" for note in notes],
        ]
    )
    summary.write_text("\n".join(sections) + "\n", encoding="utf-8")
    paths["summary"] = str(summary)
    return paths
