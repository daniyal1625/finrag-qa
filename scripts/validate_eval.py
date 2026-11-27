"""Validate eval/questions.yaml against eval.targets (no models, no index needed)."""

from __future__ import annotations

import argparse
import sys

from finrag.config import load_settings
from finrag.eval.run_eval import load_questions, validate_eval_set
from finrag.logging_utils import configure_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the evaluation question set.")
    parser.add_argument("--strict-answers", action="store_true", help="fail on empty gold answers")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    settings = load_settings(args.config)
    configure_logging(settings.project.log_level)
    questions = load_questions(settings.questions_path, settings.eval.split)
    report = validate_eval_set(settings, questions, strict_answers=args.strict_answers)
    print(report.format())
    if not report.ok:
        return 2
    print("\neval set ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
