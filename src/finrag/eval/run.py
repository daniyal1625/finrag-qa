"""Stage 7 evaluation runner: ``python -m finrag.eval.run``.

Resumable, deterministic, local-only. Answers are cached by
(system, model, question id, prompt hash, config hash); the cache is only trusted
when all five components match. No ``make eval`` and no full run happens implicitly:
callers choose the split, limit and question ids explicitly.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import statistics
import sys
import time
import urllib.request
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from finrag.config import Settings, load_settings
from finrag.eval.retrieval_eval import format_table, paired_bootstrap_ci, percentile
from finrag.eval.run_eval import load_questions
from finrag.eval.score import (
    SCALE_FACTORS,
    aggregate_rate,
    hallucination_rate,
    is_manual,
    normalize_scale,
    score_answer,
    unanswerable_answered_rate,
)
from finrag.generation.ollama_client import ChatResult, LLMUnavailable, OllamaLLM
from finrag.generation.stage6 import (
    ALL_SYSTEMS,
    ANSWER_SCHEMA,
    SYSTEMS,
    TOP_K,
    system_prompt,
)
from finrag.generation.stage6 import answer as generate_answer
from finrag.ingest.parse import pages_path, read_pages

HEADLINE_SYSTEMS = SYSTEMS
FAILURE_COLUMNS = (
    "id",
    "system",
    "question",
    "gold_text",
    "lenient_ok",
    "strict_ok",
    "citations",
    "grounded",
    "evidence_in_retrieved",
    "failure_tag",
    "manual_tag",
    "answer",
)
MANUAL_COLUMNS = ("id", "system", "question", "gold_text", "rubric", "answer")


class _TokenRepeatLimitLLM:
    """Runner-only capture of Ollama HTTP 500 token-repeat aborts.

    The exception is converted into a parseable empty-answer JSON result so stage6
    keeps the retrieved context and latency. The runner then rewrites the answer to
    the explicit ``generation_failed`` shape; no model option, prompt or retry is
    changed, and unrelated failures still propagate verbatim.
    """

    def __init__(self, llm: OllamaLLM) -> None:
        self._llm = llm
        self.last_error: str | None = None

    def chat_structured(
        self,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        *,
        num_ctx: int,
        num_predict: int,
    ) -> ChatResult:
        try:
            return self._llm.chat_structured(
                system,
                prompt,
                schema,
                num_ctx=num_ctx,
                num_predict=num_predict,
            )
        except LLMUnavailable as exc:
            text = str(exc)
            if "token repeat limit reached" not in text or "status code: 500" not in text:
                raise
            self.last_error = text
            return ChatResult(
                text=json.dumps(
                    {
                        "answer": "",
                        "abstained": False,
                        "value": None,
                        "unit": "none",
                        "scale": "none",
                        "scope": "not_applicable",
                        "period": None,
                        "sources": [],
                        "key_figures": [],
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                model=self._llm.settings.models.llm,
            )


def model_dir_name(model: str) -> str:
    """Windows-safe directory name for an Ollama tag such as ``qwen2.5:3b``."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", model)


def config_hash(settings: Settings) -> str:
    digest = hashlib.sha256()
    digest.update(settings.fingerprint().encode("utf-8"))
    final = settings.results_dir / "stage5b" / "final_config.json"
    if final.exists():
        digest.update(final.read_bytes())
    return digest.hexdigest()[:16]


def prompt_hash(system: str, model: str, question: str) -> str:
    """Hash of every static prompt input; retrieval need not be re-run on a hit."""
    payload = json.dumps(
        {
            "system": system,
            "model": model,
            "question": str(question),
            "system_prompt": system_prompt(system),
            "schema": ANSWER_SCHEMA,
            "top_k": TOP_K,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def cache_key(system: str, model: str, qid: str, phash: str, chash: str) -> str:
    return hashlib.sha256(
        "|".join((system, model, qid, phash, chash)).encode("utf-8")
    ).hexdigest()[:24]


def cpu_model() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return " ".join(str(value).split())
        except OSError as exc:
            return f"unknown ({type(exc).__name__}: {exc})"
    return " ".join((platform.processor() or platform.machine() or "unknown").split())


def ram_total() -> str:
    if sys.platform == "win32":
        try:

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return f"{status.ullTotalPhys / 2**30:.1f} GiB"
            return "unknown (GlobalMemoryStatusEx returned false)"
        except (AttributeError, OSError) as exc:
            return f"unknown ({type(exc).__name__}: {exc})"
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return f"{pages * page_size / 2**30:.1f} GiB"
    except (AttributeError, OSError, ValueError) as exc:
        return f"unknown ({type(exc).__name__}: {exc})"


def ollama_version(host: str) -> str:
    url = host.rstrip("/") + "/api/version"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return str(payload.get("version") or payload)
    except Exception as exc:  # report the exact failure, never a made-up version
        return f"unavailable ({type(exc).__name__}: {exc})"


def load_page_texts(
    settings: Settings, doc_ids: set[str]
) -> tuple[dict[tuple[str, int], str], list[str]]:
    texts: dict[tuple[str, int], str] = {}
    errors: list[str] = []
    for doc_id in sorted(doc_ids):
        path = pages_path(settings, doc_id)
        try:
            for page in read_pages(path):
                key = (doc_id, int(page["page"]))
                texts[key] = str(page.get("text") or "")
        except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"{doc_id}: {type(exc).__name__}: {exc}")
    return texts, errors


def fmt_rate(value: dict[str, Any] | None) -> str:
    """Format a Wilson rate as ``rate [low, high]`` with its sample size."""
    if value is None or value["n"] == 0:
        return "n/a (n=0)"
    return (
        f"{value['rate']:.3f} [{value['ci_low']:.3f}, {value['ci_high']:.3f}] "
        f"(n={value['n']})"
    )


def fmt_bool(value: bool | None) -> str:
    return "n/a" if value is None else ("yes" if value else "no")


def read_cache(path: Path, key: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        print(f"warning: ignoring unreadable cache {path}: {type(exc).__name__}: {exc}")
        return None
    return payload if payload.get("key") == key else None


def write_cache(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        if rows:
            writer.writerows(rows)


def system_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    flat = [record["score"] for record in records]
    auto = [record for record in records if not record["score"]["manual"]]
    answerable = [record for record in auto if not record["score"]["unanswerable"]]
    unanswerable = [record for record in auto if record["score"]["unanswerable"]]
    numbers = [record for record in answerable if record["score"]["lenient_ok"] is not None]
    cited = [record for record in auto if record["score"]["citation_applicable"]]
    grounded = [
        record
        for record in auto
        if not record["score"]["abstained"] and record["score"]["candidates"]
    ]
    return {
        "n": len(auto),
        "accuracy": aggregate_rate([record["score"]["correct"] for record in auto]),
        "lenient": aggregate_rate([record["score"]["lenient_ok"] for record in numbers]),
        "strict": aggregate_rate([record["score"]["strict_ok"] for record in numbers]),
        "gold_page": aggregate_rate([record["score"]["gold_page_ok"] for record in cited]),
        "supported": aggregate_rate([record["score"]["supported_ok"] for record in cited]),
        "abstention": aggregate_rate([record["score"]["correct"] for record in unanswerable]),
        "over_abstention": aggregate_rate(
            [record["score"]["abstained"] for record in answerable]
        ),
        "hallucination": hallucination_rate(flat),
        "unans_answered": unanswerable_answered_rate(flat),
        "grounded": aggregate_rate([record["score"]["grounded"] for record in grounded]),
        "scope_conflict": aggregate_rate(
            [record["score"].get("scope_conflict", False) for record in auto]
        ),
    }


def metrics_with_score(records: list[dict[str, Any]], key: str = "score") -> dict[str, Any]:
    """System metrics from either the guarded or the unguarded score dict."""
    if key == "score":
        return system_metrics(records)
    return system_metrics([{**record, "score": record[key]} for record in records])


def latency_metrics(records: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    result: dict[str, tuple[float, float]] = {}
    for stage in ("retrieve", "rerank", "generate", "total"):
        values = [float(record["answer"]["latency_ms"].get(stage, 0.0)) for record in records]
        result[stage] = (
            statistics.median(values) if values else 0.0,
            percentile(values, 0.95) if values else 0.0,
        )
    return result


def per_group_metrics(
    records: list[dict[str, Any]], key: str
) -> list[list[Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["score"]["manual"]:
            continue
        groups[(record["system"], str(record["row"].get(key) or "n/a"))].append(record)
    rows: list[list[Any]] = []
    for (system, value), group in sorted(groups.items()):
        metrics = system_metrics(group)
        rows.append(
            [
                system,
                value,
                metrics["n"],
                fmt_rate(metrics["accuracy"]),
                fmt_rate(metrics["lenient"]),
                fmt_rate(metrics["strict"]),
                fmt_rate(metrics["gold_page"]),
                fmt_rate(metrics["supported"]),
            ]
        )
    return rows


def paired_rows(records: list[dict[str, Any]]) -> list[list[Any]]:
    """Improved-minus-basic paired bootstrap over the questions both systems saw."""
    by_system: dict[str, dict[str, dict[str, Any]]] = {}
    for record in records:
        by_system.setdefault(record["system"], {})[record["id"]] = record
    if "improved" not in by_system or "basic" not in by_system:
        return [["improved vs basic", "n/a", "not both systems run"]]
    shared = sorted(set(by_system["improved"]) & set(by_system["basic"]))

    def scores(system: str, field: str) -> list[float]:
        values: list[float] = []
        for qid in shared:
            value = by_system[system][qid]["score"].get(field)
            values.append(0.0 if value is None else float(bool(value)))
        return values

    rows: list[list[Any]] = []
    for label, field in (
        ("accuracy", "correct"),
        ("number lenient", "lenient_ok"),
        ("number strict", "strict_ok"),
        ("gold-page citation", "gold_page_ok"),
        ("supported citation", "supported_ok"),
    ):
        improved = scores("improved", field)
        basic = scores("basic", field)
        observed, lower, upper = paired_bootstrap_ci(improved, basic)
        rows.append(
            [
                label,
                len(shared),
                f"{observed:+.3f} [{lower:+.3f}, {upper:+.3f}]",
            ]
        )
    return rows


def build_summary(
    settings: Settings,
    model: str,
    split: str,
    questions: list[dict[str, Any]],
    records: list[dict[str, Any]],
    systems: list[str],
    *,
    warm: dict[str, Any],
    cache_hits: int,
    cache_misses: int,
    errors: list[str],
    manual_excluded: int,
    chash: str,
) -> str:
    lines = [
        "# Stage 7 evaluation summary",
        "",
        f"- CPU: {cpu_model()}",
        f"- RAM: {ram_total()}",
        f"- Ollama version: {ollama_version(settings.models.ollama_host)}",
        f"- Model tag: {model}",
        f"- Split: {split}",
        f"- Questions: {len(questions)} (manual-graded excluded from accuracy: {manual_excluded})",
        f"- Seed: {settings.project.seed}; temperature: {settings.models.temperature}",
        f"- Config hash: {chash}",
        f"- Warm-up: {json.dumps(warm, sort_keys=True)}",
        f"- Cache: {cache_hits} hit(s), {cache_misses} miss(es)",
        "",
        "Rates are shown as `rate [Wilson 95% low, high] (n)`. Citation metrics apply "
        "only to attempted, non-abstained answers and are n/a for llm_alone and "
        "llm_alone_forced. Manual-graded rows are excluded from automatic accuracy.",
        "",
    ]

    headline = [system for system in systems if system in HEADLINE_SYSTEMS]
    if headline:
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
        # One generation run produces both views. ``improved_guarded`` is the headline
        # (date + score guards applied); ``improved_unguarded`` is the ablation from the
        # very same LLM answers. Basic has the date guard only, llm_alone has no guards.
        report_rows: list[tuple[str, list[dict[str, Any]], str]] = []
        for system in headline:
            subset = [record for record in records if record["system"] == system]
            if system == "improved":
                report_rows.append(("improved_guarded", subset, "score"))
                report_rows.append(("improved_unguarded", subset, "score_unguarded"))
            else:
                report_rows.append((system, subset, "score"))
        body: list[list[Any]] = []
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
                    sum(1 for r in subset if r["answer"].get("generation_failed")),
                ]
            )
        lines.extend(["## Headline systems", "", format_table(headers, body), ""])
        lines.append("Unanswerable questions answered (share):")
        for label, subset, score_key in report_rows:
            value = metrics_with_score(subset, score_key)["unans_answered"]
            lines.append(f"- {label}: {fmt_rate(value)}")
        lines.append("")

        latency_headers = [
            "system",
            "retrieve med/p95 ms",
            "rerank med/p95 ms",
            "generate med/p95 ms",
            "total med/p95 ms",
        ]
        latency_rows: list[list[Any]] = []
        for system in headline:
            values = latency_metrics([r for r in records if r["system"] == system])
            latency_rows.append(
                [
                    system,
                    f"{values['retrieve'][0]:.1f}/{values['retrieve'][1]:.1f}",
                    f"{values['rerank'][0]:.1f}/{values['rerank'][1]:.1f}",
                    f"{values['generate'][0]:.1f}/{values['generate'][1]:.1f}",
                    f"{values['total'][0]:.1f}/{values['total'][1]:.1f}",
                ]
            )
        lines.extend(["## Latency by stage", "", format_table(latency_headers, latency_rows), ""])

        lines.extend(
            [
                "## By document",
                "",
                format_table(
                    [
                        "system",
                        "doc_id",
                        "n",
                        "accuracy",
                        "lenient",
                        "strict",
                        "gold-page",
                        "supported",
                    ],
                    per_group_metrics(records, "doc_id"),
                ),
                "",
                "## By question type",
                "",
                format_table(
                    [
                        "system",
                        "qtype",
                        "n",
                        "accuracy",
                        "lenient",
                        "strict",
                        "gold-page",
                        "supported",
                    ],
                    per_group_metrics(records, "qtype"),
                ),
                "",
                "## Improved minus basic (paired bootstrap, 95% CI)",
                "",
                format_table(["metric", "n", "difference [low, high]"], paired_rows(records)),
                "",
            ]
        )

    forced = [system for system in systems if system not in HEADLINE_SYSTEMS]
    if forced:
        lines.extend(
            [
                "## Forced no-abstention baseline (reported separately, not a headline system)",
                "",
            ]
        )
        for system in forced:
            metrics = system_metrics([r for r in records if r["system"] == system])
            lines.append(
                f"- {system}: accuracy {fmt_rate(metrics['accuracy'])}; "
                f"hallucination {fmt_rate(metrics['hallucination'])}; "
                f"unanswerable answered {fmt_rate(metrics['unans_answered'])}"
            )
        lines.append("")

    if errors:
        lines.extend(["## Errors", "", *[f"- {error}" for error in errors], ""])
    return "\n".join(lines) + "\n"


def _cell(value: Any) -> str:
    """Keep a markdown cell on one line without swallowing the actual answer."""
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _candidate_cell(score: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for item in score["candidates"]:
        applied = float(item["number"]) * SCALE_FACTORS.get(item["scale"], 1.0)
        parts.append(f"{item['raw']} [{item['scale']}]->{applied:g}")
    return ", ".join(parts) or "-"


def _gold_cell(row: Mapping[str, Any]) -> str:
    gold = row.get("gold_value")
    if gold is None:
        return "-"
    scale = normalize_scale(row.get("scale")) or "units"
    applied = float(gold) * SCALE_FACTORS.get(scale, 1.0)
    return f"{gold} [{scale}]->{applied:g}"


def per_answer_table(records: list[dict[str, Any]]) -> str:
    rows: list[list[Any]] = []
    for record in records:
        score = record["score"]
        answer = record["answer"]
        citations = ", ".join(
            f"{item.get('doc_id')}:{item.get('page')}" for item in score["citations"]
        )
        rows.append(
            [
                record["system"],
                record["id"],
                _cell(record["row"].get("question") or ""),
                _cell(answer.get("answer_text") or ""),
                _cell(_candidate_cell(score)),
                _cell(_gold_cell(record["row"])),
                fmt_bool(score["lenient_ok"]),
                fmt_bool(score["strict_ok"]),
                fmt_bool(score["text_ok"]),
                fmt_bool(score["abstained"]),
                _cell(answer.get("guard") or "-"),
                "-" if answer.get("top_score") is None else f"{float(answer['top_score']):.3f}",
                _cell(citations) or "-",
                fmt_bool(score["gold_page_ok"]),
                fmt_bool(score["supported_ok"]),
                _cell(score["failure_tag"] or "-"),
            ]
        )
    return format_table(
        [
            "system",
            "id",
            "question",
            "answer (full)",
            "candidates raw[scale]->applied",
            "gold value[scale]->applied",
            "lenient",
            "strict",
            "text rubric",
            "abstained",
            "guard",
            "top_score",
            "cited doc/page",
            "gold-page",
            "supported",
            "failure",
        ],
        rows,
    )


def per_failure_table(failures: list[dict[str, Any]]) -> str:
    """Markdown view of the wrong rows, including scorer failure tags."""
    return format_table(
        list(FAILURE_COLUMNS),
        [[_cell(failure.get(column, "")) for column in FAILURE_COLUMNS] for failure in failures],
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m finrag.eval.run",
        description="Evaluate generation systems on a chosen split of eval/questions.yaml.",
    )
    parser.add_argument(
        "--systems",
        default=",".join(HEADLINE_SYSTEMS),
        help="Comma-separated systems; llm_alone_forced is reported separately.",
    )
    parser.add_argument("--model", default=None, help="Ollama model tag (default: config).")
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--limit", type=int, default=None, help="Cap the number of questions.")
    parser.add_argument("--ids", default=None, help="Comma-separated question ids to select.")
    parser.add_argument(
        "--final",
        action="store_true",
        help=(
            "Required for --split test. By itself prints aggregates only; per-question "
            "stdout requires --reveal for --split all or --split test --final."
        ),
    )
    parser.add_argument(
        "--reveal",
        action="store_true",
        help=(
            "With --split all or --split test --final, also print per-question "
            "answers, failures and scoring tags. All output files are written either way."
        ),
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-warmup", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.split == "test" and not args.final:
        print("refusing --split test without --final (TEST questions stay sealed)")
        return 2
    if args.reveal and not (args.split == "all" or (args.split == "test" and args.final)):
        print("refusing --reveal unless --split all or --split test --final")
        return 2

    settings = load_settings(args.config)
    model = str(args.model or settings.models.llm)
    settings = settings.model_copy(
        update={"models": settings.models.model_copy(update={"llm": model})}
    )

    systems: list[str] = []
    for name in args.systems.split(","):
        name = name.strip()
        if not name:
            continue
        if name not in ALL_SYSTEMS:
            raise ValueError(f"unknown system {name!r}; expected one of {ALL_SYSTEMS}")
        if name not in systems:
            systems.append(name)
    if not systems:
        raise ValueError("--systems must name at least one system")

    questions = load_questions(settings.questions_path, split=args.split)
    if args.ids:
        wanted = [item.strip() for item in args.ids.split(",") if item.strip()]
        by_id = {str(row["id"]): row for row in questions}
        missing = [qid for qid in wanted if qid not in by_id]
        if missing:
            raise ValueError(
                f"question id(s) not in split={args.split!r}: {missing}; "
                f"available: {sorted(by_id)}"
            )
        questions = [by_id[qid] for qid in wanted]
    else:
        questions = sorted(questions, key=lambda row: str(row["id"]))
    if args.limit is not None:
        questions = questions[: args.limit]
    if not questions:
        raise ValueError("no questions selected")

    out_dir = settings.results_dir / model_dir_name(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    chash = config_hash(settings)
    page_texts, page_errors = load_page_texts(settings, {str(row["doc_id"]) for row in questions})
    errors = list(page_errors)

    if args.no_warmup:
        warm: dict[str, Any] = {"enabled": False}
    else:
        started = time.perf_counter()
        warmed = OllamaLLM(settings).warmup()
        warm = {
            "enabled": True,
            "model": model,
            "ok": bool(warmed.text),
            "seconds": round(time.perf_counter() - started, 3),
        }

    records: list[dict[str, Any]] = []
    manual_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    generation_errors: list[dict[str, Any]] = []
    cache_hits = 0
    cache_misses = 0

    for system in systems:
        for row in questions:
            qid = str(row["id"])
            phash = prompt_hash(system, model, str(row["question"]))
            key = cache_key(system, model, qid, phash, chash)
            path = out_dir / "cache" / system / f"{key}.json"
            cached = read_cache(path, key)
            if cached is not None:
                answer_dict = cached["answer"]
                cache_hits += 1
            else:
                capture = _TokenRepeatLimitLLM(OllamaLLM(settings))
                generated = generate_answer(
                    str(row["question"]),
                    row.get("doc_id"),
                    system,
                    settings=settings,
                    llm=capture,
                )
                answer_dict = generated.to_dict()
                if capture.last_error is not None:
                    answer_dict["answer_text"] = ""
                    answer_dict["abstained"] = False
                    answer_dict["abstained_unguarded"] = False
                    answer_dict["parse_ok"] = False
                    answer_dict["raw"] = capture.last_error
                    answer_dict["generation_failed"] = True
                    generation_errors.append(
                        {"id": qid, "system": system, "error": capture.last_error}
                    )
                write_cache(
                    path,
                    {
                        "key": key,
                        "system": system,
                        "model": model,
                        "id": qid,
                        "prompt_hash": phash,
                        "config_hash": chash,
                        "answer": answer_dict,
                    },
                )
                cache_misses += 1

            score_kwargs = {
                "system": system,
                "page_texts": page_texts,
                "retrieved_texts": answer_dict.get("retrieved_texts", ()),
                "units_lines": answer_dict.get("units_lines", ()),
            }
            score = score_answer(row, answer_dict, **score_kwargs)
            # Same generation, guards ignored: the unguarded ablation row.
            unguarded_answer = dict(answer_dict)
            unguarded_answer["abstained"] = answer_dict.get(
                "abstained_unguarded", answer_dict.get("abstained", False)
            )
            score_unguarded = score_answer(row, unguarded_answer, **score_kwargs)
            if answer_dict.get("generation_failed"):
                score["failure_tag"] = "generation_error"
                score_unguarded["failure_tag"] = "generation_error"
            record = {
                "id": qid,
                "system": system,
                "split": str(row.get("split")),
                "row": row,
                "answer": answer_dict,
                "score": score,
                "score_unguarded": score_unguarded,
            }
            records.append(record)

            if is_manual(row):
                gold = row.get("gold_text")
                if gold in (None, ""):
                    gold = " | ".join(str(item) for item in (row.get("answers") or []))
                manual_rows.append(
                    {
                        "id": qid,
                        "system": system,
                        "question": str(row["question"]),
                        "gold_text": "" if gold is None else str(gold),
                        "rubric": str(row.get("rubric") or ""),
                        "answer": str(answer_dict.get("answer_text") or ""),
                    }
                )

            if score["correct"] is False:
                failures.append(
                    {
                        "id": qid,
                        "system": system,
                        "question": str(row["question"]),
                        "gold_text": str(row.get("gold_text") or row.get("gold_value") or ""),
                        "lenient_ok": str(score["lenient_ok"]),
                        "strict_ok": str(score["strict_ok"]),
                        "citations": json.dumps(score["citations"], ensure_ascii=False),
                        "grounded": str(score["grounded"]),
                        "evidence_in_retrieved": str(score["evidence_in_retrieved"]),
                        "failure_tag": score["failure_tag"],
                        "manual_tag": "",
                        "answer": str(answer_dict.get("answer_text") or ""),
                    }
                )

    answers_path = out_dir / "answers.jsonl"
    with answers_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(
                    {
                        "id": record["id"],
                        "system": record["system"],
                        "split": record["split"],
                        "doc_id": record["row"].get("doc_id"),
                        "question": str(record["row"]["question"]),
                        "answer": record["answer"],
                        "score": record["score"],
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )

    write_csv(out_dir / "failures.csv", FAILURE_COLUMNS, failures)
    write_csv(settings.results_dir / "manual_grading.csv", MANUAL_COLUMNS, manual_rows)

    manual_excluded = sum(1 for record in records if record["score"]["manual"])
    summary = build_summary(
        settings,
        model,
        str(args.split),
        questions,
        records,
        systems,
        warm=warm,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        errors=errors,
        manual_excluded=manual_excluded,
        chash=chash,
    )
    summary_path = out_dir / "summary.md"
    summary_path.write_text(summary, encoding="utf-8")

    # Written unconditionally: --reveal only controls whether the same detail is
    # printed to stdout. This keeps the sealed stdout behaviour while making every
    # run's per-question answers, failures and tags auditable afterwards.
    per_question = "\n".join(
        [
            "# Per-question results",
            "",
            "## Answers and scoring tags",
            "",
            per_answer_table(records),
        ]
    )
    if failures:
        per_question += "\n\n## Failures\n\n" + per_failure_table(failures)
    if generation_errors:
        per_question += "\n\n## Generation errors\n\n" + json.dumps(
            generation_errors, ensure_ascii=False, sort_keys=True, indent=2
        )
    per_question_path = out_dir / "per_question.md"
    per_question_path.write_text(per_question + "\n", encoding="utf-8")

    print(summary)
    if not args.final or args.reveal:
        print("## Per-answer detail")
        print(per_answer_table(records))
    print(f"answers: {answers_path}")
    print(f"summary: {summary_path}")
    print(f"per-question: {per_question_path}")
    print(f"failures: {out_dir / 'failures.csv'}")
    if manual_rows:
        print(f"manual grading: {settings.results_dir / 'manual_grading.csv'}")
    if generation_errors:
        print("## Generation errors")
        print(json.dumps(generation_errors, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
