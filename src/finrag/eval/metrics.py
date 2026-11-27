"""Pure scoring functions (all unit-tested, no I/O)."""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Iterable, Sequence

ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
PUNCT_TABLE = str.maketrans("", "", string.punctuation)

# Tokens are whole words, hyphenated/dotted words, or number tokens. The order matters:
# dotted and hyphenated forms must be consumed before a bare word.
TOKEN_RE = re.compile(
    r"[a-z](?:\.[a-z])+\.?|"  # U.S.
    r"[a-z]+(?:-[a-z]+)+|"  # semi-custom
    r"\d+(?:\.\d+)?%?|"  # 16%, 24.6
    r"[a-z]+",  # plain word
    re.IGNORECASE,
)
PLAIN_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
PERCENT_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?%")

_NUMBER_PATTERN = r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?"
NUMBER_RE = re.compile(_NUMBER_PATTERN)
_SCALE_WORD_PATTERN = r"thousands?|millions?|billions?|trillions?"
NUMBER_WITH_SCALE_RE = re.compile(
    rf"(?P<number>{_NUMBER_PATTERN})(?:\s*(?P<scale>{_SCALE_WORD_PATTERN}))?\b",
    re.IGNORECASE,
)
_MAGNITUDE_SCALES: dict[str, float] = {
    "thousand": 0.001,
    "thousands": 0.001,
    "million": 1.0,
    "millions": 1.0,
    "billion": 1000.0,
    "billions": 1000.0,
    "trillion": 1_000_000.0,
    "trillions": 1_000_000.0,
}


def normalize_answer(text: str) -> str:
    """SQuAD-style normalisation: lowercase, strip punctuation, articles, extra spaces."""
    lowered = text.lower().translate(PUNCT_TABLE)
    lowered = ARTICLES.sub(" ", lowered)
    return " ".join(lowered.split())


def exact_match(prediction: str, golds: Sequence[str]) -> float:
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(gold) for gold in golds))


def token_f1(prediction: str, golds: Sequence[str]) -> float:
    """Best token-level F1 over the acceptable answers."""
    return max((_f1_single(prediction, gold) for gold in golds), default=0.0)


def _f1_single(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def tokens(text: str) -> list[str]:
    """Case-insensitive whole-word / number tokens used by the rubric checks.

    ``16%``, ``16 percent`` and ``16`` all normalise to the number token ``16``.
    Dotted acronyms normalise without a trailing period (``U.S.`` -> ``u.s``).
    """
    raw = [match.group(0).lower() for match in TOKEN_RE.finditer(str(text))]
    result: list[str] = []
    index = 0
    while index < len(raw):
        token = raw[index]
        if PLAIN_NUMBER_RE.fullmatch(token) and index + 1 < len(raw) and raw[index + 1] == "percent":
            token += "%"
            index += 1
        if PERCENT_NUMBER_RE.fullmatch(token):
            token = token[:-1]
        if token.endswith(".") and "." in token[:-1]:
            token = token.rstrip(".")
        result.append(token)
        index += 1
    return result


def phrase_matches(phrase: str, text: str) -> bool:
    """True when all of ``phrase``'s tokens occur consecutively in ``text``.

    Matching is case-insensitive and token-based, so ``16`` does not match ``160``
    and ``server`` does not match ``servers``.
    """
    needle = tokens(phrase)
    haystack = tokens(text)
    if not needle:
        return False
    width = len(needle)
    return any(haystack[i : i + width] == needle for i in range(len(haystack) - width + 1))


def must_include_match(
    text: str, groups: Sequence[str | Sequence[str]] | None
) -> float:
    """Score ``must_include``: every item must match; a list item is an any-of group.

    Returns 1.0 when every required item is satisfied (vacuously true when there are
    none), otherwise 0.0.
    """
    for item in groups or ():
        if isinstance(item, str):
            matched = phrase_matches(item, text)
        else:
            matched = any(phrase_matches(phrase, text) for phrase in item)
        if not matched:
            return 0.0
    return 1.0


def must_not_include_match(text: str, phrases: Sequence[str] | None) -> float:
    """Return 1.0 only when none of the banned phrases appears in ``text``."""
    return 0.0 if any(phrase_matches(phrase, text) for phrase in phrases or ()) else 1.0


def numbers(text: str) -> list[float]:
    """Every number token in ``text`` as a float (comma separators ignored)."""
    return [
        float(match.group(0).replace(",", "")) for match in NUMBER_RE.finditer(str(text))
    ]


def _scaled_numbers(prediction: str, scale: str | None) -> list[float]:
    """Predicted numbers converted into the unit scale of ``gold_value``.

    A bare number (no explicit scale word) is already in the gold scale. This lets a
    figure printed under a ``(Rupees in '000)`` header match when the model reproduces
    the table verbatim, as well as when it converts to millions or billions.
    """
    gold_factor = _MAGNITUDE_SCALES.get(str(scale or "").strip().lower())
    if gold_factor is None:
        return numbers(prediction)
    values: list[float] = []
    for match in NUMBER_WITH_SCALE_RE.finditer(str(prediction)):
        value = float(match.group("number").replace(",", ""))
        word = match.group("scale")
        factor = _MAGNITUDE_SCALES.get(word.lower(), 1.0) if word else gold_factor
        values.append(value * factor / gold_factor)
    return values


def numeric_match(
    prediction: str,
    gold_value: float | int,
    *,
    tolerance_abs: float | int | None = None,
    tolerance_rel: float = 0.005,
    scale: str | None = None,
) -> float:
    """Return 1.0 when any predicted number is within tolerance of ``gold_value``.

    ``scale`` is the unit scale of ``gold_value``. When it is a magnitude
    (``millions``, ``billions``, ...), explicit magnitude words in the prediction are
    converted to that scale: with ``scale="millions"`` both ``2,113 million`` and
    ``2.113 billion`` match a gold value of ``2113``. ``tolerance_abs`` takes
    precedence; otherwise ``tolerance_rel * |gold_value|`` is used.
    """
    if tolerance_abs is None:
        allowed = tolerance_rel * abs(float(gold_value))
    else:
        allowed = float(tolerance_abs)
    candidates = _scaled_numbers(prediction, scale)
    return float(
        any(abs(value - float(gold_value)) <= allowed + 1e-9 for value in candidates)
    )


def recall_at_k(ranked_ids: Iterable[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of relevant items found in the top-k of the ranking."""
    relevant_set = set(relevant)
    if not relevant_set or k <= 0:
        return 0.0
    top = list(ranked_ids)[:k]
    return len(relevant_set.intersection(top)) / len(relevant_set)


def hit_at_k(ranked_ids: Iterable[str], relevant: Iterable[str], k: int) -> float:
    """1.0 when at least one relevant item is in the top-k."""
    relevant_set = set(relevant)
    if not relevant_set or k <= 0:
        return 0.0
    return float(bool(relevant_set.intersection(list(ranked_ids)[:k])))


def mrr(ranked_ids: Iterable[str], relevant: Iterable[str]) -> float:
    """Reciprocal rank of the first relevant item (0.0 if absent)."""
    relevant_set = set(relevant)
    for rank, item in enumerate(ranked_ids, start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def citation_coverage(answer: str, doc_ids: Iterable[str]) -> float:
    """Fraction of expected document ids that the answer actually cites."""
    expected = set(doc_ids)
    if not expected:
        return 0.0
    return len({doc for doc in expected if doc in answer}) / len(expected)


# The generation prompt orders the model to use this sentence when the context is short.
ABSTENTION_PHRASE = "do not contain enough information to answer"


def abstained(answer: str, phrase: str = ABSTENTION_PHRASE) -> float:
    """1.0 when the answer says the corpus does not contain the answer.

    Used to score the unanswerable questions (gold behaviour = abstain) and to catch
    over-abstention on answerable ones. Matching is on whitespace-normalised lowercase.
    """
    haystack = " ".join(str(answer).lower().split())
    return float(phrase in haystack)


def mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0
