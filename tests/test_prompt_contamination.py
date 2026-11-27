from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from finrag.eval.run_eval import load_questions
from finrag.generation.stage6 import (
    ANSWER_SCHEMA,
    SCALES,
    SCOPES,
    UNITS,
    build_prompt,
    system_prompt,
)

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = ROOT / "eval" / "questions.yaml"
NUMBER_RE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?")
RULE_PREFIX_RE = re.compile(r"(?m)^\s*\d+\.\s*")
INVENTED_NUMBERS = ("417,283", "61,904", "7.13", "-8.61")
SCOPE_MARKERS = ("(unconsolidated)", "(consolidated)")
STRUCTURAL_LITERALS = frozenset(
    {
        *UNITS,
        *SCALES,
        *SCOPES,
        "answer",
        "value",
        "abstained",
        "unit",
        "scale",
        "scope",
        "period",
        "sources",
        "source",
        "key_figures",
        "metric",
        "context",
        "question",
        "null",
        "true",
        "false",
    }
)


def _schema_descriptions(node: Any) -> list[str]:
    if isinstance(node, dict):
        found: list[str] = []
        for key, value in node.items():
            if key == "description" and isinstance(value, str):
                found.append(value)
            found.extend(_schema_descriptions(value))
        return found
    if isinstance(node, list):
        return [item for value in node for item in _schema_descriptions(value)]
    return []


def _prompt_texts() -> list[str]:
    prompts = {system_prompt(system) for system in ("llm_alone", "basic", "improved")}
    return [
        *sorted(prompts),
        build_prompt("{question}", "{context}"),
        *_schema_descriptions(ANSWER_SCHEMA),
    ]


def _normal_number(value: str) -> str:
    return str(float(value.replace(",", "")))


def _normal_phrase(value: Any) -> str:
    return " ".join(str(value).split()).lower()


def _gold_values() -> tuple[set[str], set[str], list[tuple[str, str]]]:
    rows = load_questions(QUESTIONS_PATH, "all")
    numbers: set[str] = set()
    phrases: set[str] = set()
    origins: list[tuple[str, str]] = []
    for row in rows:
        qid = str(row["id"])
        values: list[Any] = []
        for field in ("gold_value", "gold_text", "operands", "must_include"):
            value = row.get(field)
            if value is None:
                continue
            if field == "must_include":
                for group in value or ():
                    values.extend(group if isinstance(group, (list, tuple)) else [group])
            elif field == "operands":
                values.extend(value or ())
            else:
                values.append(value)
        for item in values:
            text = str(item)
            phrases.add(_normal_phrase(item))
            origins.append((qid, f"{text!r}"))
            for match in NUMBER_RE.finditer(text):
                numbers.add(_normal_number(match.group(0)))
    return numbers, phrases, origins


def _all_answer_key_numbers() -> set[str]:
    text = QUESTIONS_PATH.read_text(encoding="utf-8")
    return {_normal_number(match.group(0)) for match in NUMBER_RE.finditer(text)}


def _prompt_numbers(texts: list[str]) -> set[str]:
    found: set[str] = set()
    for text in texts:
        prose = RULE_PREFIX_RE.sub("", text)
        for match in NUMBER_RE.finditer(prose):
            found.add(_normal_number(match.group(0)))
    return found


def _prompt_phrases(texts: list[str]) -> set[str]:
    found: set[str] = set()
    for text in texts:
        for quoted in re.findall(r'"([^"]+)"', text):
            candidate = _normal_phrase(quoted)
            if candidate in {_normal_phrase(item) for item in STRUCTURAL_LITERALS}:
                continue
            found.add(candidate)
    return found


def test_prompt_numeric_literals_cannot_match_answer_key_numbers() -> None:
    gold_numbers, _, origins = _gold_values()
    all_numbers = _all_answer_key_numbers()
    leaked = []
    for number in sorted(_prompt_numbers(_prompt_texts())):
        if number in gold_numbers or number in all_numbers:
            leaked.append(f"{number} (matches {origins})")
    assert not leaked, f"prompt number literals match the answer key: {leaked}"


def test_prompt_phrase_literals_cannot_match_gold_phrases() -> None:
    _, gold_phrases, origins = _gold_values()
    leaked = []
    for phrase in sorted(_prompt_phrases(_prompt_texts())):
        if phrase in gold_phrases:
            leaked.append(f"{phrase!r} (matches {origins})")
    assert not leaked, f"prompt phrase literals match the answer key: {leaked}"


def test_scope_words_only_appear_inside_invented_number_examples() -> None:
    for text in _prompt_texts():
        for line in text.splitlines():
            lowered = line.lower()
            if any(marker in lowered for marker in SCOPE_MARKERS):
                assert any(number in line for number in INVENTED_NUMBERS), (
                    "scope word outside an example with invented numbers: " + line
                )


def test_invented_example_numbers_are_present_and_not_in_the_answer_key() -> None:
    prompt = "\n".join(_prompt_texts())
    all_numbers = _all_answer_key_numbers()
    for number in INVENTED_NUMBERS:
        assert number in prompt, f"invented number {number!r} missing from prompt"
        assert _normal_number(number) not in all_numbers
    assert json.dumps(ANSWER_SCHEMA, sort_keys=True)
