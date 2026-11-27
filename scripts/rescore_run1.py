"""Rescore archived run 1 with scorer v2; report as contaminated, not headline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finrag.config import load_settings
from finrag.eval.retrieval_eval import format_table
from finrag.eval.run import (
    fmt_rate,
    load_page_texts,
    metrics_with_score,
)
from finrag.eval.run_eval import load_questions
from finrag.eval.score import SCORER_VERSION, score_answer

ARCHIVE = ROOT / "eval" / "results" / "run1_prompt_leak"
HEADLINE_SYSTEMS = ("llm_alone", "basic", "improved")


def main() -> int:
    settings = load_settings()
    questions = {str(row["id"]): row for row in load_questions(settings.questions_path, "all")}
    doc_ids = {
        str(row["doc_id"])
        for row in questions.values()
        if row.get("doc_id") not in (None, "")
    }
    page_texts, errors = load_page_texts(settings, doc_ids)
    for error in errors:
        print(f"page_text_error: {error}")

    records: list[dict[str, object]] = []
    source = ARCHIVE / "answers.jsonl"
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        qid = str(payload["id"])
        system = str(payload["system"])
        row = questions[qid]
        answer = dict(payload["answer"])
        score_kwargs = {
            "system": system,
            "page_texts": page_texts,
            "retrieved_texts": answer.get("retrieved_texts", ()),
            "units_lines": answer.get("units_lines", ()),
        }
        score = score_answer(row, answer, **score_kwargs)
        unguarded = dict(answer)
        unguarded["abstained"] = answer.get("abstained_unguarded", answer.get("abstained", False))
        score_unguarded = score_answer(row, unguarded, **score_kwargs)
        if answer.get("generation_failed"):
            score["failure_tag"] = "generation_error"
            score_unguarded["failure_tag"] = "generation_error"
        records.append(
            {
                "id": qid,
                "system": system,
                "split": str(row.get("split")),
                "row": row,
                "answer": answer,
                "score": score,
                "score_unguarded": score_unguarded,
            }
        )

    report_rows: list[tuple[str, list[dict[str, object]], str]] = []
    for system in HEADLINE_SYSTEMS:
        subset = [record for record in records if record["system"] == system]
        if system == "improved":
            report_rows.append(("improved_guarded", subset, "score"))
            report_rows.append(("improved_unguarded", subset, "score_unguarded"))
        else:
            report_rows.append((system, subset, "score"))

    headers = [
        "system",
        "n",
        "accuracy",
        "number lenient",
        "number strict",
        "gold-page",
        "supported",
        "abstention (unans)",
        "over-abst.",
        "hallucination",
        "grounded",
        "scope_conflict",
        "generation_error",
    ]
    body: list[list[object]] = []
    for label, subset, score_key in report_rows:
        metrics = metrics_with_score(subset, score_key)
        no_citation = label.startswith("llm_alone")
        cite_gold = "n/a" if no_citation else fmt_rate(metrics["gold_page"])
        cite_support = "n/a" if no_citation else fmt_rate(metrics["supported"])
        conflict = metrics["scope_conflict"]
        body.append(
            [
                label,
                metrics["n"],
                fmt_rate(metrics["accuracy"]),
                fmt_rate(metrics["lenient"]),
                fmt_rate(metrics["strict"]),
                cite_gold,
                cite_support,
                fmt_rate(metrics["abstention"]),
                fmt_rate(metrics["over_abstention"]),
                fmt_rate(metrics["hallucination"]),
                fmt_rate(metrics["grounded"]),
                f"{conflict['successes']}/{conflict['n']}",
                sum(1 for record in subset if record["answer"].get("generation_failed")),
            ]
        )

    print(f"CONTAMINATED — RUN 1 RESCORE (scorer {SCORER_VERSION}) — NOT HEADLINE")
    print(f"source: {source.relative_to(ROOT)}")
    print()
    print(format_table(headers, body))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
