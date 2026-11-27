"""CLI entry point for Stage 6: ``python -m finrag.ask``."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from finrag.config import Settings, load_settings
from finrag.generation.ollama_client import OllamaLLM
from finrag.generation.stage6 import SYSTEMS, Answer, answer


def format_answer(result: Answer) -> str:
    """Human-readable report of one answer, including all Stage 6 required fields."""
    lines = [
        f"system: {result.system}",
        f"answer: {result.answer_text}",
        f"value: {result.value!r}",
        f"unit: {result.unit} | scale: {result.scale} | scope: {result.scope}",
        f"period: {result.period!r}",
        f"sources: {json.dumps(result.sources)} -> citations: {json.dumps(result.citations, ensure_ascii=False, sort_keys=True)}",
        f"key_figures: {json.dumps(result.key_figures, ensure_ascii=False, sort_keys=True)}",
        f"abstained: {result.abstained}",
        f"parse_ok: {result.parse_ok} (parse_failures={result.parse_failures})",
        f"invalid_sources: {json.dumps(result.invalid_sources)}",
        f"prompt_tokens: {result.prompt_tokens} (ollama prompt_eval_count={result.ollama_prompt_tokens}, num_ctx={result.num_ctx})",
        "latency_ms: " + json.dumps(result.latency_ms, sort_keys=True),
        f"value_in_blocks: {json.dumps(result.value_in_blocks, ensure_ascii=False, sort_keys=True)}"
        if result.value is not None
        else "value_in_blocks: n/a (value is null)",
    ]
    return "\n".join(lines)


def warmup(settings: Settings, *, enabled: bool = True) -> dict[str, Any]:
    """Warm the local model once; timing is reported separately from answers."""
    if not enabled:
        return {"enabled": False}
    model = OllamaLLM(settings)
    started = time.perf_counter()
    result = model.warmup()
    return {
        "enabled": True,
        "model": settings.models.llm,
        "ok": bool(result.text),
        "seconds": round(time.perf_counter() - started, 3),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m finrag.ask",
        description="Ask one question with a Stage 6 generation system.",
    )
    parser.add_argument("--system", choices=SYSTEMS, default="improved")
    parser.add_argument("--doc", default=None, help="Optional doc_id filter for retrieval.")
    parser.add_argument("--config", default=None, help="Path to an alternative config.yaml.")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--json", action="store_true", help="Print the Answer as JSON.")
    parser.add_argument("question", nargs="+", help="Question text (quote it as one argument).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    print("warmup: " + json.dumps(warmup(settings, enabled=not args.no_warmup), sort_keys=True))
    result = answer(" ".join(args.question).strip(), args.doc, args.system, settings=settings)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(format_answer(result))
    return 0
