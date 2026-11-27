"""Stored-run replay and results panel for the Gradio demo.

This module reads only the committed questions YAML and the frozen run-2 JSONL
artifacts. It never calls the API or an LLM, and it never writes evaluation
results. Badges come from the scorer v2 verdicts saved with those answers.
"""

from __future__ import annotations

import html
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from finrag.config import Settings, load_settings
from finrag.eval.score import (
    NO_CITATION_SYSTEMS,
    is_manual,
    is_unanswerable,
    wilson_interval,
)
from finrag.ui.safety import (
    POOR_TEXT_THRESHOLD,
    POOR_TEXT_WARNING,
    UNSUPPORTED_FIGURE_WARNING,
    page_has_poor_text,
    poor_page_counts,
    unsupported_figure_warning,
)
from finrag.ui.saved_examples import (
    RUN_DIRECTORY,
    SAVED_SYSTEMS,
    load_question_and_answer_rows,
)

REPLAY_INTRO = (
    "Badges are the frozen scorer v2 verdicts computed from the stored run 2 "
    "answers and saved with them."
)
DATE_GUARD_REASON = "The question asks about a period after the document's reporting period."
PROMPT_EXAMPLE_TOKENS = ("417,283", "61,904", "7.13", "8.61")
RESULTS_NOTES = (
    "n=55; intervals are 95 percent; only the SBP rows and bank-003 were checked "
    "by a human; the date guard accounts for 4 of the 5 unanswerable abstentions; "
    "run 1 was discarded because of a prompt leak (see eval/results/run1_prompt_leak)"
)
DOCUMENT_LABELS = {
    "lucky_ar_2025": "lucky",
    "bank_ar_2025": "bank",
    "sbp_aar_2025": "sbp",
    "sec_10k_a": "AMD",
    "sec_10k_b": "AmEx",
}
DISPLAY_SYSTEMS = (
    ("llm_alone", "llm_alone"),
    ("basic", "basic"),
    ("improved", "improved_guarded"),
)
CATEGORY_OPTIONS: tuple[tuple[str, str], ...] = (
    ("All", "all"),
    ("lucky", "doc:lucky"),
    ("bank", "doc:bank"),
    ("sbp", "doc:sbp"),
    ("AMD", "doc:AMD"),
    ("AmEx", "doc:AmEx"),
    ("lookup", "type:lookup"),
    ("derived", "type:derived"),
    ("text", "type:text"),
    ("table_row", "type:table_row"),
    ("unanswerable", "type:unanswerable"),
    ("improved right and basic wrong", "outcome:improved_right_basic_wrong"),
    ("basic right and improved wrong", "outcome:basic_right_improved_wrong"),
    ("all three wrong", "outcome:all_wrong"),
    ("all three right", "outcome:all_right"),
    ("unanswerable", "outcome:unanswerable"),
    ("needs manual grading", "outcome:manual"),
)
HEADLINE_COLUMNS = (
    "system",
    "n",
    "accuracy",
    "number strict",
    "supported",
    "over-abst.",
    "hallucination",
    "generation_error",
)
LATENCY_COLUMNS = (
    "system",
    "retrieve med/p95 ms",
    "rerank med/p95 ms",
    "generate med/p95 ms",
    "total med/p95 ms",
)
PAIRED_COLUMNS = ("metric", "n", "difference [low, high]")


@dataclass(frozen=True)
class ReplaySystem:
    """One rendered column of the replay comparison."""

    stored_system: str
    display_system: str
    badge: str
    answer_text: str
    details: str


@dataclass(frozen=True)
class ReplayScenario:
    """One saved question with all three stored answers and frozen badges."""

    id: str
    document: str
    qtype: str
    question: str
    reference: str
    gold_pages: str
    manual: bool
    unanswerable: bool
    scores: Mapping[str, Mapping[str, Any]]
    columns: tuple[ReplaySystem, ...]


@dataclass(frozen=True)
class ResultsTables:
    """Markdown tables parsed verbatim from the frozen summary."""

    headline: tuple[dict[str, str], ...]
    latency: tuple[dict[str, str], ...]
    paired: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class AnswerableAccuracy:
    """Answerable-only accuracy k/n with a Wilson 95% interval."""

    label: str
    k: int
    n: int
    rate: float
    low: float
    high: float

    def line(self) -> str:
        return f"{self.label}: {self.rate:.3f} [{self.low:.3f}, {self.high:.3f}] ({self.k}/{self.n})"


@dataclass(frozen=True)
class ResultsPanel:
    """All data and rendered Markdown for the Results tab."""

    tables: ResultsTables
    answerable: tuple[AnswerableAccuracy, ...]
    poor_pages: Mapping[str, int]
    markdown: str


def _yes_no_na(value: Any) -> str:
    if value is None:
        return "n.a."
    return "yes" if bool(value) else "no"


def _format_number(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _normalize_question(row: Mapping[str, Any]) -> dict[str, Any]:
    """Give the raw YAML row the same derived fields the evaluator uses."""
    item = dict(row)
    item["id"] = str(item.get("id") or "")
    item["question"] = str(item.get("question") or "").strip()
    answers = item.get("answers") or [
        item[key] for key in ("gold_text", "gold_value") if item.get(key) not in (None, "")
    ]
    item["answers"] = [str(answer) for answer in answers]
    item.setdefault("tolerance_rel", 0.005)
    item.setdefault("must_include", [])
    item.setdefault("verified", False)
    return item


def _reference_answer(question: Mapping[str, Any]) -> str:
    if is_unanswerable(question) or str(question.get("answer_type") or "") == "abstain":
        return "ABSTAIN"
    gold_text = question.get("gold_text")
    if gold_text not in (None, ""):
        return str(gold_text).strip()
    gold_value = question.get("gold_value")
    if gold_value not in (None, ""):
        parts = [_format_number(gold_value)]
        if question.get("unit"):
            parts.append(f"unit: {question['unit']}")
        if question.get("scale"):
            parts.append(f"scale: {question['scale']}")
        return "; ".join(parts)
    answers = question.get("answers") or []
    if answers:
        return "; ".join(str(answer) for answer in answers)
    return "n/a"


def _gold_pages(question: Mapping[str, Any]) -> str:
    pages = question.get("gold_pages_pdf")
    if not pages:
        pages = question.get("page") or []
    if isinstance(pages, (str, int)):
        pages = [pages]
    if not pages:
        return "n/a"
    return ", ".join(f"p.{page}" for page in pages)


def _document_label(question: Mapping[str, Any]) -> str:
    doc_id = str(question.get("doc_id") or "")
    return DOCUMENT_LABELS.get(doc_id, doc_id)


def badge_for_score(score: Mapping[str, Any]) -> str:
    """Map a stored scorer v2 verdict to the displayed badge."""
    if score.get("manual") is True or score.get("correct") is None:
        return "MANUAL"
    if score.get("correct") is True:
        return "PASS"
    if score.get("abstained") is True:
        return "ABSTAINED"
    return "FAIL"


def badge_for_stored_score(score: Mapping[str, Any]) -> str:
    """Map the frozen verdict stored with an answer to the badge vocabulary."""
    return badge_for_score(score)


def _answer_view(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the answer mapping for either the export or legacy JSONL schema."""
    answer = row.get("answer")
    return answer if isinstance(answer, Mapping) else row


def _is_export_row(row: Mapping[str, Any]) -> bool:
    return not isinstance(row.get("answer"), Mapping)


def _citation_lines(
    question: Mapping[str, Any], row: Mapping[str, Any], stored_system: str
) -> list[str]:
    if stored_system in NO_CITATION_SYSTEMS:
        return [
            "**Cited pages:** none",
            "**Source units / scope:** no document access, cannot cite pages",
        ]
    citations = list(row.get("citations") or [])
    if not citations:
        return ["**Cited pages:** none", "**Source units / scope:** none"]
    if _is_export_row(row):
        pages = [str(item) for item in row.get("citation_pages") or []]
        units_parts = [str(item) for item in row.get("citation_units_scope") or []]
        if pages and units_parts:
            return [
                "**Cited pages:** " + "; ".join(pages),
                "**Source units / scope:** " + "; ".join(units_parts),
            ]
    answer = _answer_view(row)
    retrieved = list(answer.get("retrieved") or [])
    units_lines = list(answer.get("units_lines") or [])
    scope = str(answer.get("scope") or question.get("scope") or "n/a")
    pages = []
    units_parts = []
    for citation in citations:
        doc_id = str(citation.get("doc_id") or "")
        page = str(citation.get("page") or "")
        caution = (
            f" ⚠️ {POOR_TEXT_WARNING}" if page_has_poor_text(doc_id, page) else ""
        )
        pages.append(f"{doc_id} p.{page}{caution}")
        units = "n/a"
        for index, hit in enumerate(retrieved):
            if str(hit.get("doc_id") or "") == doc_id and str(hit.get("page") or "") == page:
                if index < len(units_lines):
                    units = str(units_lines[index]) or "n/a"
                break
        units_parts.append(f"{doc_id} p.{page}: units={units}; scope={scope}{caution}")
    return [
        "**Cited pages:** " + "; ".join(pages),
        "**Source units / scope:** " + "; ".join(units_parts),
    ]


def _value_found(
    row: Mapping[str, Any], score: Mapping[str, Any], stored_system: str
) -> bool | None:
    if stored_system in NO_CITATION_SYSTEMS:
        return None
    if _is_export_row(row):
        value = row.get("value_found_in_retrieved")
        return None if value is None else bool(value)
    if score.get("abstained") is True or not score.get("candidates"):
        return None
    grounded = score.get("grounded")
    return None if grounded is None else bool(grounded)


def _latency_line(value: Any) -> str:
    if not isinstance(value, Mapping):
        return f"`{value}`" if value else ""
    parts = [
        f"total {float(value.get('total') or 0.0):.1f} ms",
        f"retrieve {float(value.get('retrieve') or 0.0):.1f}",
        f"rerank {float(value.get('rerank') or 0.0):.1f}",
        f"generate {float(value.get('generate') or 0.0):.1f}",
    ]
    return "; ".join(parts)


def _scoring_lines(
    question: Mapping[str, Any], answer: Mapping[str, Any], score: Mapping[str, Any]
) -> list[str]:
    candidates = list(score.get("candidates") or [])
    numbers = ["- none"]
    if candidates:
        numbers = [
            f"- `{item.get('raw')}` → {_format_number(item.get('number'))} "
            f"(scale `{item.get('scale')}`, percent={item.get('percent')}, "
            f"source={item.get('source')})"
            for item in candidates
        ]
    lines = [
        "**Extracted numbers:**",
        *numbers,
        "",
        "**Scale applied:** question scale = "
        f"`{question.get('scale') or 'n/a'}`; answer scale = "
        f"`{answer.get('scale') or 'n/a'}`; strict focus = "
        f"`{score.get('strict_focus')}`",
        f"**Lenient result:** {_yes_no_na(score.get('lenient_ok'))}",
        f"**Strict result:** {_yes_no_na(score.get('strict_ok'))}",
        f"**Correct:** {_yes_no_na(score.get('correct'))}",
        f"**Abstained:** {'yes' if score.get('abstained') else 'no'}",
        f"**Unanswerable:** {'yes' if score.get('unanswerable') else 'no'}",
        f"**Manual grading:** {'yes' if score.get('manual') else 'no'}",
        f"**Gold page in citations:** {_yes_no_na(score.get('gold_page_ok'))}",
        f"**Evidence in retrieved text:** {_yes_no_na(score.get('evidence_in_retrieved'))}",
        f"**Grounded:** {_yes_no_na(score.get('grounded'))}",
        f"**Scope conflict:** {_yes_no_na(score.get('scope_conflict'))}",
    ]
    return lines


def _build_column(
    question: Mapping[str, Any],
    row: Mapping[str, Any],
    score: Mapping[str, Any],
    stored_system: str,
    display_system: str,
) -> ReplaySystem:
    answer = _answer_view(row)
    answer_text = str(row.get("answer_text") or answer.get("answer_text") or "")
    badge = badge_for_stored_score(score)
    lines = [f"### {display_system}", f"**Badge:** `{badge}`"]
    if display_system != stored_system:
        lines.append(
            f"**Variant:** `{display_system}` (stored run-2 system `{stored_system}`; "
            "date guard applied)"
        )
    if str(answer.get("guard") or "") == "date" or answer.get("date_guard") is True:
        lines.append(f"**Guard reason:** {DATE_GUARD_REASON}")
    lines.extend(
        ["**Answer (exact stored text):**", "<pre>" + html.escape(answer_text) + "</pre>"]
    )
    if _is_export_row(row):
        tokens = [str(item) for item in row.get("prompt_example_tokens") or []]
        warning = bool(row.get("unsupported_figure_warning"))
    else:
        tokens = [token for token in PROMPT_EXAMPLE_TOKENS if token in answer_text]
        warning = unsupported_figure_warning(
            answer_text,
            answer.get("retrieved_texts") or (),
            abstained=bool(score.get("abstained") or answer.get("abstained")),
            value_field=answer.get("value"),
        )
    if tokens:
        lines.append(
            "⚠️ Warning: answer contains prompt-example number(s): "
            + ", ".join(tokens)
            + "."
        )
    if warning:
        lines.append(f"⚠️ {UNSUPPORTED_FIGURE_WARNING}")
    lines.extend(_citation_lines(question, row, stored_system))
    lines.append(f"**gold page retrieved:** {_yes_no_na(score.get('gold_page_ok'))}")
    lines.append(
        "**value found in retrieved text:** "
        + _yes_no_na(_value_found(row, score, stored_system))
    )
    failure = str(score.get("failure_tag") or "")
    if score.get("correct") is False and failure:
        lines.append(f"**failure tag:** `{failure}`")
    latency = _latency_line(answer.get("latency_ms"))
    if latency:
        lines.append(f"**latency:** {latency}")
    lines.append("<details><summary>How it was scored</summary>")
    lines.extend(_scoring_lines(question, answer, score))
    lines.append("</details>")
    return ReplaySystem(
        stored_system=stored_system,
        display_system=display_system,
        badge=badge,
        answer_text=answer_text,
        details="\n\n".join(lines),
    )


def build_replay_scenarios(
    questions: Sequence[Mapping[str, Any]], answers: Sequence[Mapping[str, Any]]
) -> tuple[ReplayScenario, ...]:
    """Build all replay scenarios from loaded YAML/JSONL rows."""
    by_id: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in answers:
        qid = str(row.get("id") or "")
        system = str(row.get("system") or "")
        if system in SAVED_SYSTEMS:
            by_id.setdefault(qid, {})[system] = row

    scenarios: list[ReplayScenario] = []
    for raw_question in sorted(questions, key=lambda row: str(row.get("id") or "")):
        qid = str(raw_question.get("id") or "")
        stored = by_id.get(qid, {})
        if not all(system in stored for system in SAVED_SYSTEMS):
            continue
        question = _normalize_question(raw_question)
        scores: dict[str, Mapping[str, Any]] = {}
        for system in SAVED_SYSTEMS:
            score = stored[system].get("score")
            scores[system] = score if isinstance(score, Mapping) else {}
        columns = tuple(
            _build_column(question, stored[system], scores[system], system, display)
            for system, display in DISPLAY_SYSTEMS
        )
        scenarios.append(
            ReplayScenario(
                id=qid,
                document=_document_label(question),
                qtype=str(question.get("qtype") or ""),
                question=question["question"],
                reference=_reference_answer(question),
                gold_pages=_gold_pages(question),
                manual=is_manual(question) or any(score.get("manual") for score in scores.values()),
                unanswerable=is_unanswerable(question)
                or any(score.get("unanswerable") for score in scores.values()),
                scores=scores,
                columns=columns,
            )
        )
    return tuple(scenarios)


def load_replay_scenarios(settings: Settings | None = None) -> tuple[ReplayScenario, ...]:
    """Read the frozen artifacts and build the replay list."""
    questions, answers, _, _ = load_question_and_answer_rows(settings)
    return build_replay_scenarios(questions, answers)


def filter_scenarios(
    scenarios: Sequence[ReplayScenario], category: str | None
) -> tuple[ReplayScenario, ...]:
    """Filter scenarios by the replay category dropdown value."""
    selected = category or "all"
    if selected == "all":
        return tuple(sorted(scenarios, key=lambda item: item.id))
    if selected.startswith("doc:"):
        label = selected.split(":", 1)[1]
        return tuple(item for item in scenarios if item.document == label)
    if selected.startswith("type:"):
        qtype = selected.split(":", 1)[1]
        return tuple(item for item in scenarios if item.qtype == qtype)
    if selected.startswith("outcome:"):
        outcome = selected.split(":", 1)[1]
        return tuple(item for item in scenarios if _matches_outcome(item, outcome))
    raise ValueError(f"unknown replay category {category!r}")


def _matches_outcome(scenario: ReplayScenario, outcome: str) -> bool:
    scores = scenario.scores
    basic = scores.get("basic", {}).get("correct")
    improved = scores.get("improved", {}).get("correct")
    alone = scores.get("llm_alone", {}).get("correct")
    if outcome == "improved_right_basic_wrong":
        return improved is True and basic is False
    if outcome == "basic_right_improved_wrong":
        return basic is True and improved is False
    if outcome == "all_wrong":
        return all(value is False for value in (alone, basic, improved))
    if outcome == "all_right":
        return all(value is True for value in (alone, basic, improved))
    if outcome == "unanswerable":
        return scenario.unanswerable
    if outcome == "manual":
        return scenario.manual
    raise ValueError(f"unknown replay outcome {outcome!r}")


def category_counts(scenarios: Sequence[ReplayScenario]) -> dict[str, int]:
    """Count scenarios for every dropdown option, in dropdown order."""
    return {
        value: len(filter_scenarios(scenarios, value)) for _, value in CATEGORY_OPTIONS
    }


def scenario_choices(
    scenarios: Sequence[ReplayScenario],
) -> list[tuple[str, str]]:
    """Render the dropdown label: id · document · type · first 80 question chars."""
    choices: list[tuple[str, str]] = []
    for item in sorted(scenarios, key=lambda row: row.id):
        question = " ".join(item.question.split())[:80]
        choices.append(
            (f"{item.id} · {item.document} · {item.qtype} · {question}", item.id)
        )
    return choices


def render_scenario_header(scenario: ReplayScenario) -> str:
    """Render the question, reference answer and gold pages."""
    return "\n\n".join(
        [
            f"## {scenario.id} — {scenario.document} — {scenario.qtype}",
            "**Question:**",
            "<pre>" + html.escape(scenario.question) + "</pre>",
            "**Reference answer:** <pre>" + html.escape(scenario.reference) + "</pre>",
            f"**Gold pages:** {html.escape(scenario.gold_pages)}",
        ]
    )


def _split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _is_separator(cells: Sequence[str]) -> bool:
    return all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells)


def parse_markdown_table(summary: str, heading: str) -> tuple[dict[str, str], ...]:
    """Parse one Markdown table from a named section of summary.md."""
    lines = summary.splitlines()
    start = next(
        (index for index, line in enumerate(lines) if line.strip() == f"## {heading}"), None
    )
    if start is None:
        raise ValueError(f"summary.md is missing section '## {heading}'")
    table_lines: list[str] = []
    for line in lines[start + 1 :]:
        if line.strip().startswith("|"):
            table_lines.append(line)
        elif table_lines:
            break
    if len(table_lines) < 2:
        raise ValueError(f"summary.md section '## {heading}' has no table")
    headers = _split_row(table_lines[0])
    rows: list[dict[str, str]] = []
    for line in table_lines[1:]:
        cells = _split_row(line)
        if _is_separator(cells):
            continue
        if len(cells) != len(headers):
            raise ValueError(
                f"summary.md section '## {heading}': expected {len(headers)} cells, "
                f"got {len(cells)}: {line!r}"
            )
        rows.append(dict(zip(headers, cells, strict=True)))
    return tuple(rows)


def parse_summary(summary: str) -> ResultsTables:
    """Parse the three frozen tables used by the Results tab."""
    return ResultsTables(
        headline=parse_markdown_table(summary, "Headline systems"),
        latency=parse_markdown_table(summary, "Latency by stage"),
        paired=parse_markdown_table(
            summary, "Improved minus basic (paired bootstrap, 95% CI)"
        ),
    )


def compute_answerable_accuracy(
    questions: Sequence[Mapping[str, Any]], answers: Sequence[Mapping[str, Any]]
) -> tuple[AnswerableAccuracy, ...]:
    """Compute answerable-only k/n and Wilson intervals from stored answers."""
    by_id: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in answers:
        qid = str(row.get("id") or "")
        system = str(row.get("system") or "")
        if system in SAVED_SYSTEMS:
            by_id.setdefault(qid, {})[system] = row

    values: list[AnswerableAccuracy] = []
    for stored_system, display in DISPLAY_SYSTEMS:
        successes = 0
        total = 0
        for raw_question in sorted(questions, key=lambda row: str(row.get("id") or "")):
            question = _normalize_question(raw_question)
            if is_manual(question) or is_unanswerable(question):
                continue
            row = by_id.get(question["id"], {}).get(stored_system)
            if row is None:
                continue
            score = row.get("score") or {}
            total += 1
            successes += int(score.get("correct") is True)
        low, high = wilson_interval(successes, total)
        values.append(
            AnswerableAccuracy(
                label=display,
                k=successes,
                n=total,
                rate=successes / total if total else 0.0,
                low=low,
                high=high,
            )
        )
    return tuple(values)


def _table_markdown(headers: Sequence[str], rows: Sequence[Mapping[str, str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |")
    return "\n".join(lines)


def render_results(
    tables: ResultsTables,
    answerable: Sequence[AnswerableAccuracy],
    poor_pages: Mapping[str, int] | None = None,
) -> str:
    """Render the Results tab from parsed tables and computed k/n values."""
    headline_rows = tuple(
        {header: str(row.get(header, "")) for header in HEADLINE_COLUMNS}
        for row in tables.headline
    )
    latency_rows = tuple(
        {header: str(row.get(header, "")) for header in LATENCY_COLUMNS}
        for row in tables.latency
    )
    paired_rows = tuple(
        {header: str(row.get(header, "")) for header in PAIRED_COLUMNS}
        for row in tables.paired
    )
    poor_counts = poor_pages or {}
    poor_text_note = (
        f"Poor-text pages (parsed pages only, quality < {POOR_TEXT_THRESHOLD:.2f}): "
        + "; ".join(
            f"{DOCUMENT_LABELS.get(doc_id, doc_id)}: {count}"
            for doc_id, count in poor_counts.items()
        )
    )
    lines = [
        "# Stored results (run 2)",
        f"Source: `eval/results/{RUN_DIRECTORY}/summary.md` and `replay_answers.jsonl`.",
        "",
        "## Headline systems",
        _table_markdown(HEADLINE_COLUMNS, headline_rows),
        "",
        "## Answerable-only accuracy (manual and unanswerable rows excluded)",
        *(f"- {item.line()}" for item in answerable),
        "",
        "## Improved minus basic (paired bootstrap, 95% CI)",
        _table_markdown(PAIRED_COLUMNS, paired_rows),
        "",
        "## Latency by stage",
        _table_markdown(LATENCY_COLUMNS, latency_rows),
        "",
        "## Notes",
        RESULTS_NOTES,
        poor_text_note,
    ]
    return "\n".join(lines)


def load_results_panel(settings: Settings | None = None) -> ResultsPanel:
    """Read summary.md and the replay answers, then build the Results Markdown."""
    resolved = settings or load_settings()
    summary_path = resolved.results_dir / RUN_DIRECTORY / "summary.md"
    summary = summary_path.read_text(encoding="utf-8")
    tables = parse_summary(summary)
    questions, answers, _, _ = load_question_and_answer_rows(resolved)
    answerable = compute_answerable_accuracy(questions, answers)
    poor_pages = poor_page_counts(resolved)
    return ResultsPanel(
        tables=tables,
        answerable=answerable,
        poor_pages=poor_pages,
        markdown=render_results(tables, answerable, poor_pages),
    )
