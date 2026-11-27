"""`make eval`: deterministic run over eval/questions.yaml, results written to eval/results/.

Every run records the effective config fingerprint, corpus sha256s, per-question
retrieval/answer metrics and stage timings. Fixed seed + temperature 0 means two runs on
the same inputs differ only in wall-clock timings.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

from finrag.config import Settings, load_settings
from finrag.eval import metrics
from finrag.eval.targets import ValidationReport, validate_questions
from finrag.generation.answer import answer_question
from finrag.logging_utils import configure_logging
from finrag.retrieval.hybrid import build_retriever
from finrag.retrieval.scoring import dedupe_preserving_order

logger = logging.getLogger("finrag.eval")


def verified_doc_ids(settings: Settings) -> set[str]:
    """Documents that are ``ready`` in the manifest *and* verified in the download lock."""
    from finrag.ingest.download import read_lock
    from finrag.ingest.sources import READY, load_manifest

    manifest = load_manifest(settings.sources_path)
    lock = read_lock(settings.manifest_path)
    entries = lock.get("documents", {})
    return {
        source.id
        for source in manifest.documents
        if source.status == READY and (entries.get(source.id) or {}).get("verified") is True
    }


def validate_eval_set(
    settings: Settings, questions: list[dict], *, strict_answers: bool = False
) -> ValidationReport:
    """Check the eval set against ``eval.targets`` and the verified corpus."""
    targets = settings.eval.targets
    return validate_questions(
        questions,
        targets.model_dump(exclude={"doc_targets"}),
        ready_doc_ids=verified_doc_ids(settings),
        strict_answers=strict_answers,
        doc_targets=targets.doc_targets,
    )


# Fields copied from questions.yaml into each loaded question and eval result row.
SCHEMA_FIELDS = (
    "qtype",
    "answer_type",
    "scope",
    "period",
    "unit",
    "scale",
    "gold_value",
    "gold_text",
    "gold_pages_pdf",
    "tolerance_rel",
    "tolerance_abs",
    "grading",
    "rubric",
    "must_not_include",
    "location",
    "difficulty",
    "source",
    "verified",
    "reason",
    "formula",
    "must_include",
    "operands",
    "evidence",
)


def load_questions(path: Path, split: str | None = None) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"questions file not found: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = payload.get("questions", [])
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path} must contain a non-empty 'questions' list")

    questions: list[dict] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"questions[{index}] must be a mapping")
        qid = str(item.get("id") or f"q{index + 1:03d}")
        if qid in seen:
            raise ValueError(f"duplicate question id {qid!r}")
        seen.add(qid)
        if not item.get("question"):
            raise ValueError(f"questions[{index}] ({qid}) has no question text")
        if split and split != "all" and item.get("split", "test") != split:
            continue
        answers = item.get("answers") or ([item["answer"]] if item.get("answer") else [])
        if not answers:
            # Explicit gold fields are authoritative once the user fills them in.
            answers = [item[key] for key in ("gold_text", "gold_value") if item.get(key) not in (None, "")]
        pages = item.get("gold_pages_pdf") or []
        if isinstance(pages, (str, int)):
            pages = [pages]
        row = {
            "id": qid,
            "question": str(item["question"]).strip(),
            "answers": [str(a) for a in answers],
            "doc_id": item.get("doc_id"),
            "page": item.get("page") if item.get("page") is not None else (pages[0] if pages else None),
            "split": item.get("split", "test"),
            "category": item.get("category"),
            "notes": item.get("notes", ""),
        }
        for key in SCHEMA_FIELDS:
            if key in item:
                row[key] = item[key]
        row.setdefault("tolerance_rel", 0.005)
        row.setdefault("source", "own")
        row.setdefault("verified", False)
        row.setdefault("must_include", [])
        questions.append(row)
    if not questions:
        raise ValueError(f"no questions left after filtering for split={split!r}")
    return sorted(questions, key=lambda row: row["id"])


def corpus_hashes(settings: Settings) -> dict[str, str]:
    if not settings.manifest_path.exists():
        return {}
    payload = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
    return {
        doc_id: str(entry.get("sha256", ""))
        for doc_id, entry in payload.get("documents", {}).items()
        if entry.get("sha256")
    }


def run_eval(
    settings: Settings,
    questions: list[dict],
    *,
    top_k: int | None = None,
    need_dense: bool = True,
    out_dir: Path | None = None,
) -> dict:
    k = top_k or settings.retrieval.top_k
    max_k = max(max(settings.eval.k_values), k)
    retriever = build_retriever(settings, need_dense=need_dense)

    rows: list[dict] = []
    for item in tqdm(questions, desc="eval", unit="q"):
        hits = retriever.search(item["question"], top_k=max_k)
        ranked_doc_ids = dedupe_preserving_order(hit.doc_id for hit in hits)

        answer = answer_question(item["question"], retriever, settings, top_k=k, hits=hits)
        row = {
            "id": item["id"],
            "question": item["question"],
            "answers": item["answers"],
            "category": item["category"],
            "expected_doc_id": item["doc_id"],
            "expected_page": item["page"],
            "qtype": item.get("qtype"),
            "split": item.get("split"),
            "gold_value": item.get("gold_value"),
            "gold_pages_pdf": item.get("gold_pages_pdf", []),
            "tolerance_rel": item.get("tolerance_rel", 0.005),
            "prediction": answer.answer,
            "mode": answer.mode,
            "abstained": metrics.abstained(answer.answer),
            "em": metrics.exact_match(answer.answer, item["answers"]) if item["answers"] else None,
            "f1": metrics.token_f1(answer.answer, item["answers"]) if item["answers"] else None,
            "grading": item.get("grading", "auto"),
            "must_include": item.get("must_include", []),
            "must_not_include": item.get("must_not_include", []),
            "must_include_ok": metrics.must_include_match(answer.answer, item.get("must_include"))
            if item.get("must_include")
            else None,
            "must_not_include_ok": metrics.must_not_include_match(
                answer.answer, item.get("must_not_include")
            )
            if item.get("must_not_include")
            else None,
            "numeric_ok": metrics.numeric_match(
                answer.answer,
                item["gold_value"],
                tolerance_abs=item.get("tolerance_abs"),
                tolerance_rel=item.get("tolerance_rel", 0.005),
                scale=item.get("scale"),
            )
            if item.get("gold_value") is not None
            else None,
            "retrieved_doc_ids": ranked_doc_ids[:k],
            "hit_at_1": metrics.hit_at_k(ranked_doc_ids, [item["doc_id"]], 1)
            if item["doc_id"]
            else None,
            "hit_at_k": metrics.hit_at_k(ranked_doc_ids, [item["doc_id"]], k)
            if item["doc_id"]
            else None,
            "mrr": metrics.mrr(ranked_doc_ids, [item["doc_id"]]) if item["doc_id"] else None,
            "citation_coverage": metrics.citation_coverage(answer.answer, [item["doc_id"]])
            if item["doc_id"]
            else None,
            "timings": answer.timings,
            "warnings": answer.warnings,
        }
        for value in settings.eval.k_values:
            row[f"recall@{value}"] = (
                metrics.recall_at_k(ranked_doc_ids, [item["doc_id"]], value)
                if item["doc_id"]
                else None
            )
        rows.append(row)

    def avg(key: str) -> float | None:
        values = [row[key] for row in rows if row.get(key) is not None]
        return round(metrics.mean(values), 4) if values else None

    unanswerable = [row for row in rows if row.get("category") == "unanswerable"]
    answerable = [row for row in rows if row.get("category") != "unanswerable"]

    def rate(rows_subset: list[dict], key: str) -> float | None:
        values = [row[key] for row in rows_subset if row.get(key) is not None]
        return round(metrics.mean(values), 4) if values else None

    summary = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": settings.eval.split,
        "seed": settings.project.seed,
        "n_questions": len(rows),
        "n_by_category": {
            category: sum(1 for row in rows if row.get("category") == category)
            for category in sorted({str(row.get("category")) for row in rows})
        },
        "top_k": k,
        "hybrid": settings.retrieval.hybrid,
        "answer_modes": sorted({row["mode"] for row in rows}),
        "metrics": {
            "em": avg("em"),
            "f1": avg("f1"),
            "must_include_accuracy": rate(answerable, "must_include_ok"),
            "must_not_include_accuracy": rate(answerable, "must_not_include_ok"),
            "numeric_accuracy": rate(answerable, "numeric_ok"),
            "hit_at_1": avg("hit_at_1"),
            "hit_at_k": avg("hit_at_k"),
            "mrr": avg("mrr"),
            "citation_coverage": avg("citation_coverage"),
            # unanswerable questions are scored on abstaining, not on EM/F1
            "abstention_accuracy": rate(unanswerable, "abstained"),
            "over_abstention_rate": rate(answerable, "abstained"),
            **{f"recall@{value}": avg(f"recall@{value}") for value in settings.eval.k_values},
        },
        "latency_s": {
            "retrieve_total": round(sum(row["timings"].get("retrieve_s", 0.0) for row in rows), 3),
            "generate_total": round(sum(row["timings"].get("generate_s", 0.0) for row in rows), 3),
        },
        "config_fingerprint": settings.fingerprint(),
        "corpus_sha256": corpus_hashes(settings),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "embedding_model": settings.models.embedding,
            "llm": settings.models.llm,
            "device": settings.models.device,
            "temperature": settings.models.temperature,
        },
    }

    destination = out_dir or settings.results_dir
    destination.mkdir(parents=True, exist_ok=True)
    stem = f"{settings.eval.results_filename_prefix}_{settings.eval.split}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    json_path = destination / f"{stem}.json"
    json_path.write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    frame = pd.DataFrame(rows).drop(columns=["timings"], errors="ignore")
    csv_path = destination / f"{stem}.csv"
    frame.to_csv(csv_path, index=False, encoding="utf-8")

    logger.info("wrote %s and %s", json_path, csv_path)
    return {"summary": summary, "json": str(json_path), "csv": str(csv_path)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the deterministic evaluation set.")
    parser.add_argument("--split", default=None, help="only questions with this split tag")
    parser.add_argument("--limit", type=int, default=None, help="cap the number of questions")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--no-dense", action="store_true", help="BM25 only (no embedding model)")
    parser.add_argument("--out", default=None, help="results directory")
    parser.add_argument(
        "--strict-answers",
        action="store_true",
        help="treat empty gold answers as validation errors (use for the final run)",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="run despite an invalid eval set (never use for reported numbers)",
    )
    parser.add_argument("--config", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    configure_logging(settings.project.log_level)

    questions = load_questions(settings.questions_path, args.split or settings.eval.split)
    if not args.skip_validation:
        report = validate_eval_set(settings, questions, strict_answers=args.strict_answers)
        print(report.format())
        if not report.ok:
            logger.error(
                "eval set rejected: %d error(s). Fix eval/questions.yaml "
                "(targets live in config.yaml under eval.targets).",
                len(report.errors),
            )
            return 2
    if args.limit:
        questions = questions[: args.limit]
    result = run_eval(
        settings,
        questions,
        top_k=args.top_k,
        need_dense=not args.no_dense,
        out_dir=Path(args.out) if args.out else None,
    )
    print(json.dumps(result["summary"]["metrics"], indent=2, sort_keys=True))
    print(f"results: {result['json']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
