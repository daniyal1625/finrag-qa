"""Stage 7 answer scoring: pure functions, no I/O and no model calls.

The scorer reads the answer TEXT (plus the nullable ``value`` field as an extra
candidate). It never relies on the structured ``unit`` / ``scale`` fields. Gold
tolerances and scales come from the question row, which callers load from
``eval/questions.yaml``. All functions here are deterministic and unit-tested with
synthetic cases.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from typing import Any

from finrag.eval.metrics import (
    must_include_match,
    must_not_include_match,
    phrase_matches,
    tokens,
)
from finrag.eval.retrieval_eval import evidence_in_texts, gold_pages, is_derived

# Citation correctness is meaningless for no-context systems.
NO_CITATION_SYSTEMS: frozenset[str] = frozenset({"llm_alone", "llm_alone_forced"})
SCORER_VERSION = "v2"

ABSTENTION_PHRASES: tuple[str, ...] = (
    "do not contain enough information",
    "does not contain enough information",
    "not contain enough information",
    "not enough information",
    "cannot answer",
    "can't answer",
    "cannot be determined",
    "not available in the provided",
    "not provided in the",
    "not disclosed in the",
    "no information in the",
    "no relevant information",
    "i abstain",
    "abstained",
)
NULL_TEXTS: frozenset[str] = frozenset({"", "null", "none", "n/a", "na"})

SCALE_FACTORS: dict[str, float] = {
    "none": 1.0,
    "units": 1.0,
    "percent": 1.0,
    "thousands": 1_000.0,
    "millions": 1_000_000.0,
    "billions": 1_000_000_000.0,
}

_SCALE_ALIASES: dict[str, str] = {
    "thousand": "thousands",
    "thousands": "thousands",
    "'000": "thousands",
    "000": "thousands",
    "k": "thousands",
    "million": "millions",
    "millions": "millions",
    "mn": "millions",
    "m": "millions",
    "billion": "billions",
    "billions": "billions",
    "bn": "billions",
    "b": "billions",
    "percent": "percent",
    "percentage": "percent",
    "units": "units",
    "unit": "units",
    "none": "none",
}

# Comma separators, minus/en dash and brackets are all handled explicitly.
_NUMBER_RE = re.compile(
    r"(?P<open>[\(\[\uFF08]?)\s*"
    r"(?P<sign>[-\u2212\u2013\u2014]?)\s*"
    r"(?P<num>\d+(?:,\d{1,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<close>[\)\]\uFF09]?)"
)
_NUMBER_WORDS: dict[str, float] = {
    "zero": 0.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
    "thirteen": 13.0,
    "fourteen": 14.0,
    "fifteen": 15.0,
    "sixteen": 16.0,
    "seventeen": 17.0,
    "eighteen": 18.0,
    "nineteen": 19.0,
    "twenty": 20.0,
}
_CURRENCY_RE = re.compile(r"(?:Rs\.?|PKR|USD|US\$|\$)", re.IGNORECASE)
_SCALE_RE = re.compile(
    r"(?<!\w)(?P<word>thousands?|millions?|billions?|'000|000|percentage"
    r"(?:\s*points?)?|percent|mn|bn|units?|none|k|m|b)(?!\w)",
    re.IGNORECASE,
)
_PERCENT_HEAD_RE = re.compile(r"\s*(?:%|per\s*cent\b|percent\b|percentage\b)", re.IGNORECASE)
_ALT_IN_NOTES_RE = re.compile(
    r"(?:agent_alt|alt(?:ernative)?)\s*[:=]\s*([^;,\n]+)", re.IGNORECASE
)
_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_QUESTION_METRIC_RE = re.compile(
    r"\bwhat\s+(?:was|were|is|are)\s+(?:the\s+)?(.+?)"
    r"(?:\?|\b(?:for|in|on|during|as\s+at|at|by|from|of)\b)",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")
_SOURCE_FRAGMENT_RE = re.compile(
    r"\(\s*source\s*:[^)]*\)"
    r"|\b(?:p|pp)\.?\s*\d+(?:\s*(?:[-,\u2013]\s*\d+))*\.?\b"
    r"|\[\s*\d+(?:\s*,\s*\d+)*\s*\]"
    r"|\bblock\s+\d+\b"
    r"|\bsources?\s*:\s*\d+(?:\s*,\s*\d+)*\b",
    re.IGNORECASE,
)
_CONSOLIDATED_RE = re.compile(r"(?<!un)\bconsolidated\b", re.IGNORECASE)
_STANDALONE_RE = re.compile(r"\b(?:unconsolidated|standalone)\b", re.IGNORECASE)


def is_null_text(value: Any) -> bool:
    """``None``, empty text and the literal string ``'null'`` are all null."""
    if value is None:
        return True
    return " ".join(str(value).split()).lower() in NULL_TEXTS


def is_unanswerable(row: Mapping[str, Any]) -> bool:
    return (
        str(row.get("qtype") or "").lower() == "unanswerable"
        or str(row.get("category") or "").lower() == "unanswerable"
        or str(row.get("answer_type") or "").lower() == "abstain"
    )


def is_manual(row: Mapping[str, Any]) -> bool:
    """Manually graded rows are excluded from automatic accuracy totals."""
    return str(row.get("grading") or "auto").strip().lower() == "manual"


def is_abstained(answer_text: Any, abstained_flag: bool = False) -> bool:
    """True on the model flag, a refusal phrase, or a null answer string."""
    if abstained_flag:
        return True
    text = " ".join(str(answer_text or "").lower().split())
    if is_null_text(text):
        return True
    return any(phrase in text for phrase in ABSTENTION_PHRASES)


def normalize_scale(word: Any) -> str | None:
    """Map a printed scale word to a canonical scale name."""
    if word is None:
        return None
    token = str(word).strip().lower().replace("percentage points", "percent")
    token = token.replace("percentage point", "percent")
    return _SCALE_ALIASES.get(token)


def scale_from_units_line(text: Any) -> str | None:
    """Read the scale from a block's units line, e.g. ``Rupees in '000``."""
    match = _SCALE_RE.search(str(text or ""))
    return normalize_scale(match.group("word")) if match else None


@dataclass(frozen=True)
class NumberCandidate:
    """One number found in the answer text (or the nullable value field)."""

    raw: str
    number: float
    scale: str  # canonical scale, or "none" when unstated
    percent: bool
    source: str  # "answer" or "value"

    def as_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "number": self.number,
            "scale": self.scale,
            "percent": self.percent,
            "source": self.source,
        }


def _scale_after(text: str, end: int) -> tuple[str, bool]:
    """Find the scale attached to the number ending at ``end``.

    Only the window before the next digit is inspected, so ``3.0% and 5 million``
    attaches ``percent`` to 3.0 and ``millions`` to 5.
    """
    window = text[end : end + 40]
    # "'000" is a scale word even though it contains digits: check it before the
    # "stop at the next number" rule truncates the window.
    if re.match(r"\s*'?000\b", window):
        return "thousands", False
    next_digit = re.search(r"\d", window)
    if next_digit:
        window = window[: next_digit.start()]
    if _PERCENT_HEAD_RE.match(window):
        return "percent", True
    match = _SCALE_RE.search(window)
    if match:
        scale = normalize_scale(match.group("word"))
        if scale is not None:
            return scale, scale == "percent"
    return "none", False


def _restates_preceding_number(text: str, start: int, number: float) -> bool:
    """True for ``Five (5)`` or ``5 (5)``, where brackets restate, not negate."""
    prefix = text[:start].rstrip()
    match = re.search(r"([A-Za-z]+|\d+(?:\.\d+)?)$", prefix)
    if match is None:
        return False
    token = match.group(1).lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", token):
        return abs(float(token) - number) <= 1e-9
    return _NUMBER_WORDS.get(token) == number


def extract_number_candidates(answer_text: Any, value_field: Any = None) -> list[NumberCandidate]:
    """Extract all numbers from the answer text, then from a non-null value field.

    Commas, brackets/parentheses as negatives, minus and en dash, ``%`` and the
    scale words ``thousand``, ``'000``, ``million``, ``mn``, ``billion`` and ``bn``
    are recognised. The scale applies to the nearest preceding number.
    """
    # Source decorations are provenance, not answer figures. Strip them first so a
    # trailing "(source: 2 sec_10k_b p.98)" cannot become candidates 2, 10, 98.
    text = _SOURCE_FRAGMENT_RE.sub(" ", str(answer_text or ""))
    found: list[NumberCandidate] = []
    for match in _NUMBER_RE.finditer(text):
        # "'000" is a scale word, not a number to extract as a candidate.
        if text[max(0, match.start() - 1) : match.start()] == "'" and set(match.group("num")) <= {"0"}:
            continue
        number = float(match.group("num").replace(",", ""))
        negative = bool(match.group("sign"))
        if (
            match.group("open")
            and match.group("close")
            and not _restates_preceding_number(text, match.start(), number)
        ):
            negative = True
        if negative:
            number = -number
        scale, percent = _scale_after(text, match.end())
        found.append(
            NumberCandidate(
                raw=text[match.start() : match.end()].strip(),
                number=number,
                scale=scale,
                percent=percent,
                source="answer",
            )
        )

    if not is_null_text(value_field):
        for candidate in extract_number_candidates(str(value_field)):
            found.append(
                replace(candidate, source="value", raw=f"{candidate.raw} [value field]")
            )

    unique: dict[tuple[float, str, bool], NumberCandidate] = {}
    for candidate in found:
        # Prefer the answer-text occurrence when the value field repeats it.
        unique.setdefault((candidate.number, candidate.scale, candidate.percent), candidate)
    return list(unique.values())


def _gold_number(row: Mapping[str, Any]) -> float | None:
    value = row.get("gold_value")
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def tolerance_for(row: Mapping[str, Any], gold: float) -> float:
    """Row tolerance_abs takes precedence; otherwise tolerance_rel * |gold|."""
    absolute = row.get("tolerance_abs")
    if absolute is not None and not isinstance(absolute, bool):
        return abs(float(absolute))
    relative = row.get("tolerance_rel")
    if relative is None or isinstance(relative, bool):
        relative = 0.005
    return abs(float(relative)) * abs(gold)


def lenient_number_correct(
    candidates: Sequence[NumberCandidate], row: Mapping[str, Any]
) -> bool:
    """True when any candidate matches gold after any power-of-1000 shift."""
    gold = _gold_number(row)
    if gold is None:
        return False
    allowed = tolerance_for(row, gold)
    for candidate in candidates:
        base = candidate.number * SCALE_FACTORS.get(candidate.scale, 1.0)
        for power in range(-4, 5):
            if abs(base * (1000.0**power) - gold) <= allowed + 1e-9:
                return True
    return False


def _metric_phrases(row: Mapping[str, Any]) -> list[str]:
    """Metric names from the question (and its evidence hint), longest first."""
    phrases: list[str] = []
    match = _QUESTION_METRIC_RE.search(str(row.get("question") or ""))
    if match:
        phrase = " ".join(match.group(1).split()).strip(" ,.;:")
        if phrase:
            phrases.append(phrase)
    words = str(row.get("evidence") or "").split()
    for size in (8, 5, 3, 2):
        if len(words) >= size:
            phrases.append(" ".join(words[:size]))
    unique: list[str] = []
    for phrase in phrases:
        if phrase.lower() not in {item.lower() for item in unique}:
            unique.append(phrase)
    return unique


def _first_answer_candidate(candidates: Sequence[NumberCandidate]) -> NumberCandidate | None:
    """First figure in the answer sentence; 4-digit years are periods, not answers."""
    for candidate in candidates:
        if candidate.source == "answer" and not _YEAR_RE.match(candidate.raw):
            return candidate
    return None


def _metric_adjacent_candidate(
    candidates: Sequence[NumberCandidate], answer_text: Any, row: Mapping[str, Any]
) -> tuple[NumberCandidate | None, str]:
    """Figure immediately following a metric name from the question."""
    text = str(answer_text or "")
    lowered = text.lower()
    for phrase in _metric_phrases(row):
        index = lowered.find(phrase.lower())
        if index < 0:
            continue
        tail = text[index + len(phrase) : index + len(phrase) + 80]
        nearby = [
            item for item in extract_number_candidates(tail) if item.source == "answer"
        ]
        if nearby:
            for candidate in candidates:
                if (
                    candidate.source == "answer"
                    and candidate.number == nearby[0].number
                    and candidate.scale == nearby[0].scale
                ):
                    return candidate, phrase
    return None, ""


def strict_candidate_focus(
    candidates: Sequence[NumberCandidate], answer_text: Any, row: Mapping[str, Any]
) -> tuple[list[NumberCandidate], str]:
    """The only candidates strict scoring may use, plus a human-readable reason.

    Lenient scoring may use any candidate. Strict scoring uses the first figure stated
    as the answer, or the figure next to the metric name in the question, so a lucky
    match buried in a list cannot pass.
    """
    if not str(answer_text or "").strip():
        return list(candidates), "all candidates (no answer text supplied)"
    focused: list[NumberCandidate] = []
    reasons: list[str] = []
    first = _first_answer_candidate(candidates)
    if first is not None:
        focused.append(first)
        reasons.append(f"first answer figure {first.raw}")
    adjacent, phrase = _metric_adjacent_candidate(candidates, answer_text, row)
    if adjacent is not None and adjacent not in focused:
        focused.append(adjacent)
        reasons.append(f"figure after metric {phrase!r}: {adjacent.raw}")
    if not focused:
        return [], "no focused answer figure"
    return focused, "; ".join(reasons)


def strict_number_correct(
    candidates: Sequence[NumberCandidate],
    row: Mapping[str, Any],
    units_lines: Sequence[Any] = (),
    *,
    answer_text: Any = None,
) -> bool:
    """True when a focused candidate matches gold using its stated scale.

    With no stated scale, the scale comes from the first cited block's units line.
    Derived rows compare ``gold_value`` directly with ``tolerance_abs``. Passing
    ``answer_text`` restricts strict scoring to the first/figure-after-metric focus;
    without it, all candidates are checked for backwards compatibility.
    """
    gold = _gold_number(row)
    if gold is None:
        return False
    allowed = tolerance_for(row, gold)
    focused = (
        strict_candidate_focus(candidates, answer_text, row)[0]
        if answer_text is not None
        else list(candidates)
    )

    if is_derived(row):
        for candidate in focused:
            base = candidate.number * SCALE_FACTORS.get(candidate.scale, 1.0)
            if abs(base - gold) <= allowed + 1e-9:
                return True
        return False

    gold_scale = normalize_scale(row.get("scale")) or "units"
    gold_factor = SCALE_FACTORS.get(gold_scale, 1.0)
    fallback = next(
        (scale for line in units_lines if (scale := scale_from_units_line(line)) is not None),
        None,
    )
    explicit_currency = bool(_CURRENCY_RE.search(str(answer_text or "")))
    for candidate in focused:
        if candidate.scale != "none":
            scale = candidate.scale
        elif explicit_currency:
            scale = "units"
        else:
            scale = fallback or "units"
        factor = SCALE_FACTORS.get(scale, 1.0)
        if abs(candidate.number * factor / gold_factor - gold) <= allowed + 1e-9:
            return True
    return False


def _gold_phrases(row: Mapping[str, Any]) -> list[str]:
    phrases: list[str] = []
    if row.get("gold_text"):
        phrases.append(str(row["gold_text"]))
    answers = row.get("answers") or []
    if isinstance(answers, str):
        answers = [answers]
    phrases.extend(str(answer) for answer in answers)
    for group in row.get("must_include") or []:
        if isinstance(group, str):
            phrases.append(group)
        else:
            phrases.extend(str(item) for item in group)
    return phrases


def _strip_question_echo(answer_text: Any, row: Mapping[str, Any]) -> str:
    """Remove question words from the answer before checking must_include.

    Every token of the question is stripped unless it also occurs in a gold phrase
    or must_include group. That keeps the sought answer (e.g. ``deposits``) while
    discarding echoed scaffolding such as the company name or report year.
    """
    raw = str(answer_text or "")
    question = str(row.get("question") or "")
    if not question:
        return raw
    keep: set[str] = set()
    for phrase in _gold_phrases(row):
        keep.update(token.lower() for token in tokens(phrase))
    strip = {
        token.lower() for token in tokens(question) if token.lower() not in keep
    }
    if not strip:
        return raw
    return " ".join(
        token for token in tokens(raw) if token.lower() not in strip
    )


def text_correct(answer_text: Any, row: Mapping[str, Any]) -> bool:
    """Every must_include group, no must_not_include, and a gold phrase when needed."""
    raw = str(answer_text or "")
    text = _strip_question_echo(raw, row)
    groups = row.get("must_include") or []
    if groups:
        if must_include_match(text, groups) != 1.0:
            return False
    else:
        answers = row.get("answers") or []
        if answers:
            if not any(phrase_matches(str(answer), text) for answer in answers):
                return False
        else:
            gold_text = row.get("gold_text")
            if gold_text and not phrase_matches(str(gold_text), text):
                return False
    return must_not_include_match(raw, row.get("must_not_include")) == 1.0


def is_manual_row(row: Mapping[str, Any]) -> bool:
    """Alias kept explicit for callers grouping manual-grading exclusions."""
    return is_manual(row)


def citation_gold_page(
    citations: Sequence[Mapping[str, Any]], row: Mapping[str, Any]
) -> bool:
    """True when any cited (doc_id, page) is a gold page for this question."""
    doc_id = str(row.get("doc_id") or "")
    gold = {(doc_id, int(page)) for page in gold_pages(row)}
    for citation in citations:
        try:
            key = (str(citation.get("doc_id") or ""), int(citation.get("page")))
        except (TypeError, ValueError):
            continue
        if key in gold:
            return True
    return False


def _number_forms(value: float) -> list[str]:
    """Printed spellings of a number across power-of-1000 shifts."""
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return []
    if not number.is_finite():
        return []
    forms: set[str] = set()
    for factor in (
        Decimal("0.000001"),
        Decimal("0.001"),
        Decimal(1),
        Decimal(1000),
        Decimal(1000000),
        Decimal(1000000000),
    ):
        shifted = number * factor
        forms.add(format(shifted, "f"))
        if shifted == shifted.to_integral_value():
            forms.add(str(int(shifted)))
            forms.add(f"{int(shifted):,}")
    return sorted(forms)


def number_in_text(text: str, value: float) -> bool:
    """True when ``value`` occurs in any printed form (comma-stripped or scaled)."""
    for form in _number_forms(value):
        pattern = re.compile(r"(?<![\d.,])" + re.escape(form) + r"(?![\d.,])")
        if pattern.search(text):
            return True
    return False


def citation_supported(
    citations: Sequence[Mapping[str, Any]],
    page_texts: Mapping[tuple[str, int], str],
    answer_text: Any,
    matched_candidates: Sequence[NumberCandidate],
    row: Mapping[str, Any],
) -> bool:
    """True when a cited page contains the matched value or every must_include group."""
    groups = row.get("must_include") or []
    text = _strip_question_echo(answer_text, row)
    for citation in citations:
        try:
            key = (str(citation.get("doc_id") or ""), int(citation.get("page")))
        except (TypeError, ValueError):
            continue
        page_text = page_texts.get(key)
        if page_text is None:
            continue
        if groups and must_include_match(page_text, groups) == 1.0:
            return True
        for candidate in matched_candidates:
            if number_in_text(page_text, candidate.number):
                return True
        if not groups and not matched_candidates and phrase_matches(text, page_text):
            return True
    return False


def grounded_in_texts(
    candidates: Sequence[NumberCandidate], retrieved_texts: Sequence[Any]
) -> bool:
    """True when any candidate's value appears in any retrieved block text."""
    texts = [str(text or "") for text in retrieved_texts]
    return any(number_in_text(text, candidate.number) for text in texts for candidate in candidates)


def other_scope_values(row: Mapping[str, Any]) -> list[str]:
    """Alternate-scope values listed in ``agent_alt`` or ``agent_alt:`` in notes."""
    values: list[str] = []
    raw = row.get("agent_alt")
    if isinstance(raw, (list, tuple)):
        values.extend(str(item) for item in raw if item not in (None, ""))
    elif raw not in (None, ""):
        values.append(str(raw))
    notes = str(row.get("notes") or "")
    for match in _ALT_IN_NOTES_RE.finditer(notes):
        values.append(match.group(1).strip())
    return values


def matches_alternate(
    answer_text: Any,
    candidates: Sequence[NumberCandidate],
    row: Mapping[str, Any],
) -> bool:
    """True when the answer matches an explicitly listed other-scope value."""
    alternates = other_scope_values(row)
    if not alternates:
        return False
    text = str(answer_text or "")
    for alternate in alternates:
        if phrase_matches(alternate, text):
            return True
        number = _gold_number({"gold_value": alternate})
        if number is not None and any(
            abs(candidate.number - number) <= tolerance_for(row, number) + 1e-9
            for candidate in candidates
        ):
            return True
    return False


def scope_conflict(answer_text: Any, row: Mapping[str, Any]) -> bool:
    """True when the answer's stated consolidation basis contradicts the row.

    The flag is diagnostic only: it never changes number correctness. A row scope of
    ``na`` / ``not_applicable`` / missing cannot conflict, and neither can an answer
    that does not state a consolidation basis.
    """
    stated = str(answer_text or "")
    says_consolidated = bool(_CONSOLIDATED_RE.search(stated))
    says_standalone = bool(_STANDALONE_RE.search(stated))
    if says_consolidated == says_standalone:
        return False
    row_scope = normalize_scope(row.get("scope"))
    if row_scope == "consolidated":
        return says_standalone
    if row_scope in {"standalone", "unconsolidated"}:
        return says_consolidated
    return False


def normalize_scope(value: Any) -> str:
    """Canonical scope name for a row value; unknown values become ``na``."""
    text = str(value or "").strip().lower()
    if text in {"consolidated", "consol"}:
        return "consolidated"
    if text in {"standalone", "unconsolidated", "unconsol"}:
        return "standalone"
    return "na"


def failure_tag(
    row: Mapping[str, Any],
    *,
    correct: bool | None,
    abstained_answer: bool,
    parse_ok: bool,
    lenient_ok: bool,
    strict_ok: bool,
    evidence_in_retrieved: bool | None,
    candidates: Sequence[NumberCandidate],
    answer_text: Any,
    system: str = "",
) -> str:
    """One diagnostic tag for a wrong answer; empty for correct or N/A rows."""
    if correct is not False:
        return ""
    if not parse_ok:
        return "invalid_json"
    if is_unanswerable(row):
        return "" if abstained_answer else "wrong_value"
    if abstained_answer:
        return "over_abstention"
    if matches_alternate(answer_text, candidates, row):
        return "wrong_scope"
    if _gold_number(row) is None:
        return "wrong_text"
    if lenient_ok and not strict_ok:
        return "scale_error"
    # No-context systems cannot have a retrieval miss: they never saw a context.
    if system in NO_CITATION_SYSTEMS:
        return "closed_book_wrong"
    if evidence_in_retrieved is False:
        return "retrieval_miss"
    return "wrong_value"


def wilson_interval(successes: int, total: int, *, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial rate; (0, 1) for ``total=0``."""
    if total <= 0:
        return 0.0, 1.0
    successes = min(max(int(successes), 0), int(total))
    n = float(total)
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denominator
    margin = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def rate_with_ci(successes: int, total: int) -> dict[str, Any]:
    """A rate plus its Wilson interval, with n so reports can show sample size."""
    lower, upper = wilson_interval(successes, total)
    return {
        "n": int(total),
        "successes": int(successes),
        "rate": successes / total if total else 0.0,
        "ci_low": lower,
        "ci_high": upper,
    }


def score_answer(
    row: Mapping[str, Any],
    answer: Mapping[str, Any],
    *,
    system: str,
    page_texts: Mapping[tuple[str, int], str] | None = None,
    retrieved_texts: Sequence[Any] = (),
    units_lines: Sequence[Any] = (),
) -> dict[str, Any]:
    """Score one answer against one question row. Pure: all inputs are passed in."""
    answer_text = str(answer.get("answer_text") or "")
    abstained_answer = is_abstained(answer_text, bool(answer.get("abstained")))
    manual = is_manual(row)
    unanswerable = is_unanswerable(row)
    candidates = extract_number_candidates(answer_text, answer.get("value"))

    lenient_ok: bool | None = None
    strict_ok: bool | None = None
    strict_focus = "n/a (text row)"
    if row.get("gold_value") is not None and not is_null_text(row.get("gold_value")):
        lenient_ok = lenient_number_correct(candidates, row)
        strict_ok = strict_number_correct(
            candidates, row, units_lines, answer_text=answer_text
        )
        strict_focus = strict_candidate_focus(candidates, answer_text, row)[1]

    correct: bool | None
    if manual:
        correct = None
    elif unanswerable:
        correct = abstained_answer
    elif lenient_ok is not None:
        correct = lenient_ok
    else:
        correct = text_correct(answer_text, row)

    citations = list(answer.get("citations") or [])
    attempted = not abstained_answer
    citation_applicable = system not in NO_CITATION_SYSTEMS and attempted and not manual
    gold_page: bool | None = None
    supported: bool | None = None
    if citation_applicable:
        gold_page = citation_gold_page(citations, row)
        matched = [candidate for candidate in candidates if lenient_ok] if lenient_ok else []
        supported = citation_supported(
            citations, page_texts or {}, answer_text, matched, row
        )

    grounded = grounded_in_texts(candidates, retrieved_texts) if attempted else False
    evidence = evidence_in_texts([str(text or "") for text in retrieved_texts], row)
    conflict = scope_conflict(answer_text, row)
    tag = failure_tag(
        row,
        correct=correct,
        abstained_answer=abstained_answer,
        parse_ok=bool(answer.get("parse_ok")),
        lenient_ok=bool(lenient_ok),
        strict_ok=bool(strict_ok),
        evidence_in_retrieved=evidence,
        candidates=candidates,
        answer_text=answer_text,
        system=system,
    )

    return {
        "id": str(row.get("id") or ""),
        "system": system,
        "scorer_version": SCORER_VERSION,
        "abstained": abstained_answer,
        "manual": manual,
        "unanswerable": unanswerable,
        "correct": correct,
        "lenient_ok": lenient_ok,
        "strict_ok": strict_ok,
        "strict_focus": strict_focus,
        "text_ok": None if manual else text_correct(answer_text, row),
        "candidates": [candidate.as_dict() for candidate in candidates],
        "citations": citations,
        "gold_page_ok": gold_page,
        "supported_ok": supported,
        "citation_applicable": citation_applicable,
        "grounded": grounded,
        "evidence_in_retrieved": evidence,
        "scope_conflict": conflict,
        "failure_tag": tag,
    }


def aggregate_rate(values: Sequence[bool | None]) -> dict[str, Any]:
    """Wilson rate over defined booleans; ``n`` counts only defined values."""
    defined = [bool(value) for value in values if value is not None]
    return rate_with_ci(sum(defined), len(defined))


def hallucination_rate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Non-abstained wrong answers divided by ALL questions (manual rows included)."""
    hits = sum(
        1
        for record in records
        if not record.get("abstained") and record.get("correct") is False
    )
    return rate_with_ci(hits, len(records))


def unanswerable_answered_rate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Share of unanswerable questions that were answered rather than abstained."""
    unanswerable = [record for record in records if record.get("unanswerable")]
    hits = sum(1 for record in unanswerable if not record.get("abstained"))
    return rate_with_ci(hits, len(unanswerable))
