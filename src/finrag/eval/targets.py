"""Validation of the fixed evaluation set (pure, no I/O).

The eval set has an agreed shape: 14 FinanceBench, 14 Lucky Cement, 13 MCB Bank,
9 State Bank and 5 unanswerable questions = 55. The expected numbers live in
``config.yaml`` (``eval.targets``) so there is exactly one place to change them.

Every row must carry ``qtype`` and ``doc_id``. For unanswerable rows the doc_id names
the document the question is *asked against* (the answer must be absent there), not a
source of gold data. ``category`` still drives the category totals for compatibility
with the existing metrics; ``qtype`` drives the schema checks and the printed breakdown.

Hard errors:
  * unknown or missing category / qtype / answer_type / scope / source / grading,
    duplicate id, id/category prefix mismatch, missing or unknown doc_id;
  * malformed ``must_include`` (string or non-empty list-of-strings items),
    ``must_not_include`` (list of strings) or ``tolerance_abs`` (non-negative number);
  * unanswerable row without a ``reason``, or carrying gold answers / pages;
  * per-category, per-document or total count mismatch;
  * gold answer present but no 1-based page, or a non-positive page.

Warnings (relaxed runs only; ``--strict-answers`` promotes them to errors):
  * a row has no gold value/text and no gold page yet.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

CATEGORIES: tuple[str, ...] = ("financebench", "lucky", "bank", "sbp", "unanswerable")
QTYPES: tuple[str, ...] = ("lookup", "derived", "text", "table_row", "unanswerable")
ANSWER_TYPES: tuple[str, ...] = ("number", "text", "abstain")
GRADINGS: tuple[str, ...] = ("auto", "manual")
SCOPES: tuple[str, ...] = ("consolidated", "standalone", "na")
SOURCES: tuple[str, ...] = ("own", "financebench")

# id prefix -> category. Checked so a question cannot be filed under the wrong bucket.
ID_PREFIX: dict[str, str] = {
    "financebench": "fb",
    "lucky": "lucky",
    "bank": "bank",
    "sbp": "sbp",
    "unanswerable": "unans",
}


@dataclass(frozen=True)
class Issue:
    code: str
    message: str
    question_id: str | None = None

    def __str__(self) -> str:
        prefix = f"{self.question_id}: " if self.question_id else ""
        return f"[{self.code}] {prefix}{self.message}"


@dataclass
class ValidationReport:
    counts: dict[str, int] = field(default_factory=dict)
    targets: dict[str, int] = field(default_factory=dict)
    doc_counts: dict[str, int] = field(default_factory=dict)
    doc_targets: dict[str, int] = field(default_factory=dict)
    qtype_counts: dict[str, int] = field(default_factory=dict)
    split_counts: dict[str, int] = field(default_factory=dict)
    errors: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def ok(self) -> bool:
        return not self.errors

    @staticmethod
    def _counts_table(title: str, counts: Mapping[str, int], keys: Iterable[str] | None = None) -> list[str]:
        names = list(keys) if keys is not None else sorted(counts)
        width = max([len(title), *(len(str(name)) for name in names), 1])
        lines = ["", f"{title:{width}} {'found':>5}"]
        lines.append(f"{'-' * width} {'-' * 5}")
        for name in names:
            lines.append(f"{name!s:{width}} {counts.get(name, 0):>5}")
        return lines

    def format(self, *, width: int = 13) -> str:
        lines = ["", f"{'category':{width}} {'found':>5} {'target':>6}  status"]
        for category in CATEGORIES:
            found = self.counts.get(category, 0)
            target = self.targets.get(category, 0)
            status = "ok" if found == target else "MISMATCH"
            lines.append(f"{category:{width}} {found:>5} {target:>6}  {status}")
        lines.append(
            f"{'total':{width}} {self.total:>5} {self.targets.get('total', 0):>6}  "
            f"{'ok' if self.total == self.targets.get('total') else 'MISMATCH'}"
        )

        doc_keys = sorted(set(self.doc_targets) | set(self.doc_counts))
        lines.append("")
        lines.append(f"{'answerable doc_id':{width}} {'found':>5} {'target':>6}  status")
        for doc_id in doc_keys:
            found = self.doc_counts.get(doc_id, 0)
            if doc_id in self.doc_targets:
                target = self.doc_targets[doc_id]
                status = "ok" if found == target else "MISMATCH"
                lines.append(f"{doc_id:{width}} {found:>5} {target:>6}  {status}")
            else:
                lines.append(f"{doc_id:{width}} {found:>5} {'-':>6}  (no target)")

        lines.extend(self._counts_table("qtype", self.qtype_counts, QTYPES))
        lines.extend(self._counts_table("split", self.split_counts, ("dev", "test")))

        if self.warnings:
            lines.append("")
            lines.append(f"warnings ({len(self.warnings)}):")
            lines.extend(f"  {issue}" for issue in self.warnings)
        if self.errors:
            lines.append("")
            lines.append(f"errors ({len(self.errors)}):")
            lines.extend(f"  {issue}" for issue in self.errors)
        return "\n".join(lines)


def category_of(question: Mapping[str, Any]) -> str | None:
    """Explicit ``category`` field, if it names a known bucket."""
    raw = question.get("category")
    if raw is None:
        return None
    category = str(raw).strip().lower()
    return category if category in CATEGORIES else None


def id_matches_category(question_id: str, category: str) -> bool:
    prefix = ID_PREFIX[category]
    return question_id == prefix or question_id.startswith(f"{prefix}-")


def _nonempty(value: Any) -> bool:
    return value is not None and str(value).strip() != ""


def _answers(question: Mapping[str, Any]) -> list[str]:
    """All gold values, from the legacy ``answers`` list and the new scalar fields."""
    values: list[str] = []
    raw = question.get("answers")
    if raw is None:
        raw = [question["answer"]] if question.get("answer") else []
    if isinstance(raw, str):
        raw = [raw]
    for item in raw:
        if _nonempty(item):
            values.append(str(item).strip())
    for key in ("gold_value", "gold_text"):
        if _nonempty(question.get(key)):
            values.append(str(question[key]).strip())
    return values


def _pages(question: Mapping[str, Any]) -> list[int]:
    """1-based PDF pages from ``gold_pages_pdf`` (legacy ``page`` is a fallback)."""
    raw = question.get("gold_pages_pdf")
    if raw is None or (isinstance(raw, (str, list, tuple)) and len(raw) == 0):
        raw = question.get("page")
    if raw is None or raw == "":
        return []
    if isinstance(raw, (str, int)):
        raw = [raw]
    pages: list[int] = []
    for item in raw:
        if not _nonempty(item):
            continue
        try:
            pages.append(int(item))
        except (TypeError, ValueError):
            pages.append(-1)
    return pages


def _check_rubric_fields(question: Mapping[str, Any], report: ValidationReport, label: str) -> None:
    """Validate the optional rubric/tolerance fields added for FinanceBench scoring."""
    raw_grading = question.get("grading")
    if _nonempty(raw_grading) and str(raw_grading).strip().lower() not in GRADINGS:
        report.errors.append(
            Issue(
                "bad_grading",
                f"grading must be one of {list(GRADINGS)}, got {raw_grading!r}",
                label,
            )
        )

    tolerance = question.get("tolerance_abs")
    if (
        tolerance is not None
        and (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or tolerance < 0)
    ):
        report.errors.append(
            Issue(
                "bad_tolerance_abs",
                f"tolerance_abs must be null or a non-negative number, got {tolerance!r}",
                label,
            )
        )

    raw_must = question.get("must_include")
    if raw_must is not None:
        if not isinstance(raw_must, (list, tuple)):
            report.errors.append(
                Issue("bad_must_include", "must_include must be a list of strings or any-of groups", label)
            )
        else:
            for item in raw_must:
                if isinstance(item, str):
                    ok = bool(item.strip())
                elif isinstance(item, (list, tuple)):
                    ok = bool(item) and all(
                        isinstance(phrase, str) and bool(phrase.strip()) for phrase in item
                    )
                else:
                    ok = False
                if not ok:
                    report.errors.append(
                        Issue(
                            "bad_must_include",
                            f"must_include item {item!r} must be a non-empty string or "
                            "a non-empty list of non-empty strings",
                            label,
                        )
                    )

    banned = question.get("must_not_include")
    if banned is not None and (
        not isinstance(banned, (list, tuple))
        or any(not isinstance(phrase, str) or not phrase.strip() for phrase in banned)
    ):
        report.errors.append(
            Issue(
                "bad_must_not_include",
                f"must_not_include must be a list of non-empty strings, got {banned!r}",
                label,
            )
        )

    rubric = question.get("rubric")
    if rubric is not None and not isinstance(rubric, str):
        report.errors.append(
            Issue("bad_rubric", f"rubric must be a string, got {rubric!r}", label)
        )


def _enum(
    question: Mapping[str, Any],
    key: str,
    allowed: Sequence[str],
    label: str,
    report: ValidationReport,
    default: str | None = None,
    required: bool = False,
) -> str | None:
    raw = question.get(key)
    if not _nonempty(raw):
        if required:
            report.errors.append(Issue(f"missing_{key}", f"{label} is required", str(question.get("id") or "")))
        return default
    value = str(raw).strip().lower()
    if value not in allowed:
        report.errors.append(
            Issue(f"bad_{key}", f"{label} must be one of {list(allowed)}, got {raw!r}", str(question.get("id") or ""))
        )
        return None
    return value


def validate_questions(
    questions: Sequence[Mapping[str, Any]],
    targets: Mapping[str, int],
    *,
    ready_doc_ids: Iterable[str] | None = None,
    strict_answers: bool = False,
    doc_targets: Mapping[str, int] | None = None,
) -> ValidationReport:
    """Check the eval set against the configured targets and the verified corpus.

    ``ready_doc_ids`` restricts questions to documents that are downloaded and verified;
    pass ``None`` to skip that check (unit tests). ``doc_targets`` counts answerable rows
    per document; unanswerable rows are excluded from that breakdown.
    """
    expected = {category: int(targets.get(category, 0)) for category in CATEGORIES}
    expected_total = int(targets.get("total", sum(expected.values())))
    expected_docs = {str(k): int(v) for k, v in (doc_targets or {}).items()}
    known_docs = set(ready_doc_ids) if ready_doc_ids is not None else None

    report = ValidationReport(
        counts={category: 0 for category in CATEGORIES},
        targets={**expected, "total": expected_total},
        doc_targets=expected_docs,
    )
    seen: dict[str, int] = {}

    for index, question in enumerate(questions):
        qid = str(question.get("id") or "").strip()
        label = qid or f"questions[{index}]"
        if not qid:
            report.errors.append(Issue("missing_id", "question has no id", label))

        if qid:
            seen[qid] = seen.get(qid, 0) + 1
            if seen[qid] == 2:
                report.errors.append(Issue("duplicate_id", "id is not unique", qid))

        category = category_of(question)
        if category is None:
            report.errors.append(
                Issue(
                    "bad_category",
                    f"category must be one of {list(CATEGORIES)}, got {question.get('category')!r}",
                    label,
                )
            )
            continue
        report.counts[category] += 1

        if qid and not id_matches_category(qid, category):
            report.errors.append(
                Issue(
                    "id_prefix",
                    f"id should start with {ID_PREFIX[category]!r} for category {category!r}",
                    qid,
                )
            )

        qtype = _enum(question, "qtype", QTYPES, "qtype", report, required=True)
        _enum(question, "answer_type", ANSWER_TYPES, "answer_type", report, required=False)
        _enum(question, "grading", GRADINGS, "grading", report, default="auto")
        _check_rubric_fields(question, report, label)
        scope = _enum(question, "scope", SCOPES, "scope", report, default="na")
        _enum(question, "source", SOURCES, "source", report, default="own")
        if qtype:
            report.qtype_counts[qtype] = report.qtype_counts.get(qtype, 0) + 1
        split = str(question.get("split") or "test").strip()
        report.split_counts[split] = report.split_counts.get(split, 0) + 1

        doc_id = question.get("doc_id")
        doc_id = str(doc_id).strip() if _nonempty(doc_id) else None
        if not doc_id:
            report.errors.append(Issue("missing_doc", "doc_id is required on every question", label))
        elif known_docs is not None and doc_id not in known_docs:
            report.errors.append(
                Issue(
                    "unknown_doc",
                    f"doc_id {doc_id!r} is not a downloaded, verified corpus document",
                    label,
                )
            )

        if qtype == "unanswerable" or category == "unanswerable":
            if qtype != "unanswerable":
                report.errors.append(
                    Issue("qtype_category", f"unanswerable rows need qtype='unanswerable', got {qtype!r}", label)
                )
            if category != "unanswerable":
                report.errors.append(
                    Issue("qtype_category", f"qtype='unanswerable' needs category='unanswerable', got {category!r}", label)
                )
            answer_type = question.get("answer_type")
            if _nonempty(answer_type) and str(answer_type).strip().lower() != "abstain":
                report.errors.append(
                    Issue("answer_type", f"unanswerable rows need answer_type='abstain', got {answer_type!r}", label)
                )
            if scope and scope != "na":
                report.errors.append(
                    Issue("scope", f"unanswerable rows need scope='na', got {scope!r}", label)
                )
            if not _nonempty(question.get("reason")):
                report.errors.append(Issue("missing_reason", "unanswerable rows need a reason", label))
            if _answers(question):
                report.errors.append(Issue("unanswerable_has_answer", "must not carry gold answers", label))
            if _pages(question):
                report.errors.append(Issue("unanswerable_has_page", "must not carry gold pages", label))
            continue

        # FinanceBench rows keep the dataset's own gold answers, so their answer_type is
        # always text and they carry no formula. Only our own rows get these checks.
        if category != "financebench":
            if qtype in {"lookup", "derived", "table_row"}:
                answer_type = question.get("answer_type")
                if _nonempty(answer_type) and str(answer_type).strip().lower() != "number":
                    report.errors.append(
                        Issue("answer_type", f"{qtype} rows need answer_type='number', got {answer_type!r}", label)
                    )
            if qtype == "derived" and not _nonempty(question.get("formula")):
                report.errors.append(Issue("missing_formula", "derived rows need a formula without values", label))

        if doc_id:
            report.doc_counts[doc_id] = report.doc_counts.get(doc_id, 0) + 1

        values = _answers(question)
        pages = _pages(question)
        if pages and any(page < 1 for page in pages):
            report.errors.append(
                Issue("bad_page", f"pages must be positive 1-based PDF pages, got {pages}", label)
            )
        if values and not pages:
            report.errors.append(
                Issue("missing_page", "gold answer present but no gold_pages_pdf entry", label)
            )
        if not values and not pages:
            issue = Issue(
                "empty_answers",
                "gold_value/gold_text and gold_pages_pdf are empty; fill both from the PDF before quoting metrics",
                label,
            )
            (report.errors if strict_answers else report.warnings).append(issue)
        elif not values and pages:
            report.warnings.append(
                Issue("page_without_answer", f"page(s) {pages} set but the answer is still empty", label)
            )

    for category, target in expected.items():
        found = report.counts[category]
        if found != target:
            report.errors.append(
                Issue(
                    "count_mismatch",
                    f"category {category!r} has {found} question(s), expected {target}",
                )
            )

    for doc_id, target in expected_docs.items():
        found = report.doc_counts.get(doc_id, 0)
        if found != target:
            report.errors.append(
                Issue(
                    "doc_count_mismatch",
                    f"document {doc_id!r} has {found} answerable question(s), expected {target}",
                )
            )

    if report.total != expected_total:
        report.errors.append(
            Issue(
                "total_mismatch",
                f"eval set has {report.total} question(s), expected {expected_total}",
            )
        )

    return report
