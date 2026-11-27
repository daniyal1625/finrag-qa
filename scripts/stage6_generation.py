"""Stage 6 smoke test: three systems, exactly three named questions.

Displays answer outputs only. It deliberately does not read, score or print gold
answers, and it does not call ``make eval`` or any eval metrics.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from finrag.ask import format_answer, warmup
from finrag.config import Settings, load_settings
from finrag.eval.run_eval import load_questions
from finrag.generation.stage6 import SYSTEMS, answer

QUESTION_IDS = ("sbp-002", "lucky-003", "bank-001")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default=None, help="Optional file to mirror stdout.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings: Settings = load_settings(args.config)
    by_id = {str(row["id"]): row for row in load_questions(settings.questions_path)}
    missing = [qid for qid in QUESTION_IDS if qid not in by_id]
    if missing:
        raise ValueError(f"missing question ids in {settings.questions_path}: {missing}")
    questions = [by_id[qid] for qid in QUESTION_IDS]

    lines: list[str] = []
    warm = warmup(settings)
    lines.append("warmup: " + str(warm))
    lines.append(f"model: {settings.models.llm} (temperature={settings.models.temperature}, seed={settings.models.seed})")
    lines.append("")

    for system in SYSTEMS:
        lines.append(f"===== system: {system} =====")
        for row in questions:
            qid = str(row["id"])
            started = time.perf_counter()
            result = answer(str(row["question"]), row.get("doc_id"), system, settings=settings)
            wall_s = time.perf_counter() - started
            lines.append(f"--- {qid} | {str(row['question']).strip()} ---")
            lines.append(format_answer(result))
            lines.append(f"wall_s: {wall_s:.3f}")
            lines.append("")

    report = "\n".join(lines)
    print(report)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
