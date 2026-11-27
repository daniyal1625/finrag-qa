"""Pure helpers for the manual gold-entry CSV workflow.

``make gold-template`` writes one unfilled CSV per document from the non-FinanceBench,
non-unanswerable rows of ``eval/questions.yaml``. ``make gold-apply`` reads a filled CSV
back, checks every row against the parsed page text, and writes only passing rows into
the question file. Nothing here invents a value: numbers and phrases must be found on a
cited page.

CSV conventions (documented here and enforced by :func:`check_row`):
  * ``must_include``: ``;`` between required items, ``|`` between alternatives in one item;
  * ``operands``: ``;``-separated numbers exactly as printed in the PDF;
  * ``gold_pages_pdf``: comma-separated 1-based PDF pages;
  * ``evidence``: a copied phrase of at most 12 words from one of the cited pages.
"""

from __future__ import annotations

import ast
import csv
import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml

from finrag.eval.metrics import phrase_matches

# The first four columns come from the question row; the rest are filled by a human.
GOLD_COLUMNS: tuple[str, ...] = (
    "id",
    "qtype",
    "question",
    "formula",
    "gold_value",
    "unit",
    "scale",
    "period",
    "gold_text",
    "must_include",
    "operands",
    "gold_pages_pdf",
    "evidence",
)
ENTRY_COLUMNS: tuple[str, ...] = GOLD_COLUMNS[4:]
NUMERIC_QTYPES: frozenset[str] = frozenset({"lookup", "derived", "table_row"})
MAX_EVIDENCE_WORDS = 12

# Only answer-bearing fields are protected by --force. unit/scale/period are question
# metadata that the CSV is expected to restate.
GOLD_FIELDS: tuple[str, ...] = (
    "gold_value",
    "gold_text",
    "gold_pages_pdf",
    "must_include",
    "answers",
    "operands",
    "evidence",
)

_NUMBER_CORE = re.compile(r"-?\d+(?:\.\d+)?")
_CALC_CHARS = re.compile(r"[a-dA-D0-9\s+\-*/().]+")
_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.USub,
    ast.UAdd,
)
_BLOCK_HEADER = re.compile(r"^  - id: (\S+)\s*$")


# --------------------------------------------------------------------------- #
# Template side
# --------------------------------------------------------------------------- #
def template_rows(questions: Sequence[Mapping[str, Any]], doc_id: str) -> list[dict[str, str]]:
    """One row per answerable, non-FinanceBench question belonging to ``doc_id``."""
    rows: list[dict[str, str]] = []
    for question in questions:
        if str(question.get("doc_id") or "") != doc_id:
            continue
        if question.get("category") == "financebench" or question.get("qtype") == "unanswerable":
            continue
        row = {column: "" for column in GOLD_COLUMNS}
        row["id"] = str(question.get("id") or "")
        row["qtype"] = str(question.get("qtype") or "")
        row["question"] = " ".join(str(question.get("question") or "").split())
        row["formula"] = str(question.get("formula") or "")
        rows.append(row)
    return sorted(rows, key=lambda row: row["id"])


def write_template_csv(path: Path, rows: Sequence[Mapping[str, str]]) -> Path:
    """Write the template, refusing to touch an existing file."""
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing gold template: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=GOLD_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_gold_csv(path: Path) -> list[dict[str, str]]:
    """Read a filled template back, with all columns normalised to stripped strings."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"gold CSV has no header: {path}")
        missing = [column for column in GOLD_COLUMNS if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"gold CSV {path} is missing columns: {missing}")
        return [
            {column: str(raw.get(column) or "").strip() for column in GOLD_COLUMNS} for raw in reader
        ]


def is_filled(row: Mapping[str, str]) -> bool:
    """A row needs checking only when at least one entry column was filled in."""
    return any(str(row.get(column) or "").strip() for column in ENTRY_COLUMNS)


# --------------------------------------------------------------------------- #
# Parsing the CSV cell conventions
# --------------------------------------------------------------------------- #
def parse_pages(raw: str) -> tuple[list[int], list[str]]:
    """Comma-separated 1-based pages; return ``(pages, malformed_tokens)``."""
    pages: list[int] = []
    bad: list[str] = []
    for token in str(raw or "").split(","):
        token = token.strip()
        if not token:
            continue
        if not token.isdigit() or int(token) < 1:
            bad.append(token)
        elif int(token) not in pages:
            pages.append(int(token))
    return pages, bad


def parse_must_include(raw: str) -> list[list[str]]:
    """``a|b; c`` -> ``[['a', 'b'], ['c']]`` (every group must match)."""
    groups: list[list[str]] = []
    for item in str(raw or "").split(";"):
        alternatives = [part.strip() for part in item.split("|") if part.strip()]
        if alternatives:
            groups.append(alternatives)
    return groups


def parse_operands(raw: str) -> list[str]:
    """Operands as printed in the PDF, in calculation order."""
    return [part.strip() for part in str(raw or "").split(";") if part.strip()]


def to_number(token: str) -> float | None:
    """Parse ``1,234.5`` / ``1234.5`` / ``(1,234)`` / ``24.6%`` into a float."""
    text = str(token).strip().replace(",", "")
    if not text:
        return None
    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1].strip()
    text = text.removesuffix("%").strip().removeprefix("+")
    try:
        value = float(text)
    except ValueError:
        return None
    return -value if negative else value


def _comma_form(text: str) -> str:
    """``1234.5`` -> ``1,234.5`` so thousands-separator spellings also match."""
    sign = "-" if text.startswith("-") else ""
    whole, _, fraction = text.lstrip("-").partition(".")
    try:
        grouped = f"{int(whole):,}"
    except ValueError:
        return text
    return f"{sign}{grouped}.{fraction}" if fraction else f"{sign}{grouped}"


def number_variants(token: str) -> set[str]:
    """All literal spellings of a printed number to try against page text."""
    raw = str(token).strip()
    if not raw:
        return set()
    variants = {raw, raw.replace(",", ""), _comma_form(raw.replace(",", ""))}
    if raw.startswith("(") and raw.endswith(")"):
        inner = raw[1:-1].strip()
        variants.update({inner, inner.replace(",", ""), f"-{inner}", f"-{inner.replace(',', '')}"})
    for candidate in list(variants):
        if candidate.endswith("%"):
            variants.add(candidate[:-1])
        if candidate.startswith("-"):
            variants.add(candidate[1:])
    for candidate in list(variants):
        if not _NUMBER_CORE.fullmatch(candidate):
            continue
        try:
            value = Decimal(candidate)
        except InvalidOperation:
            continue
        for factor in (Decimal("0.001"), Decimal("1000")):
            scaled = format((value * factor).normalize(), "f")
            variants.update({scaled, _comma_form(scaled)})
    return {variant for variant in variants if variant}


def number_on_pages(token: str, page_texts: Sequence[str]) -> bool:
    """True when any spelling of ``token`` appears in any cited page."""
    for variant in number_variants(token):
        pattern = re.compile(rf"(?<![\d.]){re.escape(variant)}(?![\d.])")
        if any(pattern.search(text) for text in page_texts):
            return True
    return False


# --------------------------------------------------------------------------- #
# Derived-row recomputation
# --------------------------------------------------------------------------- #
def computable_formula(formula: str) -> bool:
    """Only symbolic formulas such as ``a - b`` or ``(a-b)/b*100`` are computable.

    The prose formulas currently stored in questions.yaml are deliberately not: for
    those the checker verifies the operands instead of guessing an arithmetic meaning.
    """
    text = str(formula or "").strip()
    return bool(text) and bool(_CALC_CHARS.fullmatch(text))


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        value = _eval_ast(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left, right = _eval_ast(node.left), _eval_ast(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
    raise ValueError(f"unsupported formula node: {type(node).__name__}")


def recompute(formula: str, operands: Sequence[str]) -> float | None:
    """Substitute operands (``a``, ``b``, ...) into a symbolic formula and evaluate it."""
    text = str(formula or "").strip()
    if not computable_formula(text):
        return None
    values = [to_number(operand) for operand in operands]
    if any(value is None for value in values):
        return None
    expression = text
    for index, letter in enumerate("abcd"):
        if index >= len(values):
            break
        expression = re.sub(
            rf"(?<![a-z]){letter}(?![a-z])", repr(values[index]), expression, flags=re.IGNORECASE
        )
    if re.search(r"[a-z]", expression, re.IGNORECASE):
        return None
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return None
    if any(not isinstance(node, _AST_NODES) for node in ast.walk(tree)):
        return None
    try:
        return float(_eval_ast(tree.body))
    except (ZeroDivisionError, ValueError, OverflowError):
        return None


def within_tolerance(
    actual: float,
    expected: float,
    *,
    tolerance_abs: float | None = None,
    tolerance_rel: float = 0.005,
) -> bool:
    allowed = float(tolerance_abs) if tolerance_abs is not None else tolerance_rel * abs(float(expected))
    return abs(float(actual) - float(expected)) <= allowed + 1e-9


# --------------------------------------------------------------------------- #
# Applying filled rows
# --------------------------------------------------------------------------- #
def _filled(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict, set)):
        return bool(value)
    return True


@dataclass(frozen=True)
class RowOutcome:
    id: str
    failures: tuple[str, ...] = field(default_factory=tuple)
    proposed: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failures


def check_row(
    row: Mapping[str, str],
    questions: Mapping[str, Mapping[str, Any]],
    doc_id: str,
    page_texts: Sequence[str],
    *,
    confirm: bool = False,
    force: bool = False,
) -> RowOutcome:
    """Check one filled CSV row against the cited pages; collect every failure."""
    qid = str(row.get("id") or "").strip()
    failures: list[str] = []
    if not qid:
        return RowOutcome(qid, ("missing id",))

    source = questions.get(qid)
    if source is None:
        return RowOutcome(qid, ("id does not exist in eval/questions.yaml",))
    source_doc = str(source.get("doc_id") or "")
    if source_doc != doc_id:
        failures.append(f"id belongs to document {source_doc!r}, not {doc_id!r}")
    qtype = str(row.get("qtype") or source.get("qtype") or "")
    if qtype != str(source.get("qtype") or ""):
        failures.append(f"qtype {qtype!r} does not match the question's qtype")

    pages, bad_tokens = parse_pages(row.get("gold_pages_pdf") or "")
    if bad_tokens:
        failures.append(f"bad page token(s): {', '.join(bad_tokens)}")
    if not pages:
        failures.append("missing gold_pages_pdf")
    out_of_range = [page for page in pages if page < 1 or page > len(page_texts)]
    for page in out_of_range:
        failures.append(f"page {page} out of range (1..{len(page_texts)})")
    image_only = [
        page
        for page in pages
        if page not in out_of_range and not str(page_texts[page - 1] or "").strip()
    ]
    if image_only:
        failures.append(f"image-only page(s): {', '.join(str(page) for page in image_only)}")
    cited = [" ".join(str(page_texts[page - 1]).split()) for page in pages if page not in out_of_range]
    cited = [text for text in cited if text]

    if not str(row.get("period") or "").strip():
        failures.append("missing period")

    numeric = qtype in NUMERIC_QTYPES
    operands = parse_operands(row.get("operands") or "")
    must_groups = parse_must_include(row.get("must_include") or "")
    gold_raw = str(row.get("gold_value") or "").strip()
    gold_text = str(row.get("gold_text") or "").strip()
    evidence = str(row.get("evidence") or "").strip()
    value = to_number(gold_raw) if numeric else None

    proposed: dict[str, Any] = {
        "gold_pages_pdf": pages,
        "verified": bool(confirm),
    }
    if numeric:
        unit = str(row.get("unit") or "").strip()
        if not unit:
            failures.append("missing unit")
        else:
            proposed["unit"] = unit
        # An empty scale is valid (e.g. a percentage); write it back so the stored
        # row stops carrying a stale magnitude that would change numeric scoring.
        proposed["scale"] = str(row.get("scale") or "").strip()
        if not gold_raw:
            failures.append("missing gold_value")
        elif value is None:
            failures.append(f"bad gold_value: {gold_raw!r}")
        elif qtype != "derived" and not number_on_pages(gold_raw, cited):
            # A derived gold value is computed from printed operands, so it need not be
            # printed verbatim. The operands below must still be on the cited pages.
            failures.append(f"value not on cited page: {gold_raw}")
        if value is not None and float(value).is_integer():
            proposed["gold_value"] = int(value)
        elif value is not None:
            proposed["gold_value"] = value
        if gold_text:
            proposed["gold_text"] = gold_text
        if qtype == "derived":
            if not operands:
                failures.append("missing operands")
            formula = str(row.get("formula") or "").strip()
            if not computable_formula(formula):
                failures.append("derived formula is not computable from operands")
            else:
                computed = recompute(formula, operands)
                if computed is None:
                    failures.append("formula could not be recomputed from operands")
                elif value is not None and not within_tolerance(
                    computed, value, tolerance_abs=0.01
                ):
                    failures.append(f"formula gives {computed:g}, gold_value is {gold_raw}")
    else:
        if not gold_text:
            failures.append("missing gold_text")
        proposed["gold_text"] = gold_text
        if gold_raw:
            parsed = to_number(gold_raw)
            proposed["gold_value"] = parsed if parsed is not None else gold_raw
        for group in must_groups:
            if not any(phrase_matches(phrase, text) for phrase in group for text in cited):
                failures.append(f"must_include not on cited page: {'; '.join(group)}")

    if numeric:
        for operand in operands:
            if to_number(operand) is None:
                failures.append(f"bad operand: {operand!r}")
            elif not number_on_pages(operand, cited):
                failures.append(f"value not on cited page: {operand}")

    if evidence:
        if len(evidence.split()) > MAX_EVIDENCE_WORDS:
            failures.append(f"evidence exceeds {MAX_EVIDENCE_WORDS} words")
        if cited and not phrase_matches(evidence, " ".join(cited)):
            failures.append("evidence not on cited page")

    proposed["must_include"] = must_groups
    proposed["operands"] = operands
    proposed["evidence"] = evidence or None
    if str(row.get("period") or "").strip():
        proposed["period"] = str(row["period"]).strip()

    if not force:
        for field_name in GOLD_FIELDS:
            if field_name in proposed and _filled(source.get(field_name)):
                failures.append(f"gold field {field_name} already filled; use --force to overwrite")

    return RowOutcome(qid, tuple(failures), proposed)


def check_rows(
    questions: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, str]],
    doc_id: str,
    page_texts: Sequence[str],
    *,
    confirm: bool = False,
    force: bool = False,
) -> list[RowOutcome]:
    """Check every filled CSV row, preserving CSV order for predictable output."""
    index = {str(question.get("id") or ""): question for question in questions}
    return [
        check_row(row, index, doc_id, page_texts, confirm=confirm, force=force)
        for row in rows
        if is_filled(row)
    ]


# --------------------------------------------------------------------------- #
# Surgical YAML rewrite (keeps comments and folded question text intact)
# --------------------------------------------------------------------------- #
def _yaml_scalar(value: Any) -> str:
    dumped = yaml.safe_dump(
        value, allow_unicode=True, default_flow_style=True, width=10**9
    ).strip()
    return dumped[:-4].rstrip() if dumped.endswith("\n...") else dumped


def update_questions_yaml(text: str, updates: Mapping[str, Mapping[str, Any]]) -> str:
    """Replace only the named field lines inside the matching question blocks."""
    lines = text.splitlines()
    headers = [i for i, line in enumerate(lines) if _BLOCK_HEADER.match(line)]
    headers.append(len(lines))
    output = list(lines)
    for start, end in reversed(list(itertools.pairwise(headers))):
        match = _BLOCK_HEADER.match(lines[start])
        if match is None or match.group(1) not in updates:
            continue
        block = lines[start:end]
        for key, value in updates[match.group(1)].items():
            replacement = f"    {key}: {_yaml_scalar(value)}"
            for position, line in enumerate(block):
                if re.match(rf"^    {re.escape(key)}:", line):
                    block[position] = replacement
                    break
            else:
                block.insert(1, replacement)
        output[start:end] = block
    return "\n".join(output).rstrip("\n") + "\n"
