"""Stage 5 step 2: retrieval-only evaluation over all answerable questions.

Runs every variant in doc-given (primary) and all-documents modes, writes aggregate
CSVs plus a markdown summary, and prints ten worst dev misses for the primary
reranked system only. No generation, no LLM calls, no gold edits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Any

from finrag.chunking.chunker import chunks_path, read_chunks
from finrag.chunking.table_aware import chunks_path_improved
from finrag.config import Settings, load_settings
from finrag.eval.retrieval_eval import (
    K_VALUES,
    aggregate_records,
    audit_coverage,
    format_latency,
    format_metrics,
    format_worst_misses,
    gold_pages,
    question_record,
    snippet,
    worst_dev_misses,
    write_retrieval_results,
)
from finrag.eval.run_eval import load_questions
from finrag.logging_utils import configure_logging
from finrag.retrieval.stage5 import Stage5Retriever, variant_names

logger = logging.getLogger("finrag.eval.retrieval")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--mode",
        choices=("both", "doc_given", "all"),
        default="both",
        help="doc_given is the primary mode",
    )
    parser.add_argument(
        "--reranker",
        choices=("both", "default", "alt"),
        default="both",
        help="which configured cross-encoder variant(s) to evaluate",
    )
    parser.add_argument("--variants", default=None, help="comma-separated subset of variants")
    parser.add_argument("--out", default=None, help="output directory")
    return parser


def select_variants(args: argparse.Namespace) -> list[str]:
    variants = variant_names()
    if args.variants:
        wanted = [name.strip() for name in args.variants.split(",") if name.strip()]
        unknown = sorted(set(wanted) - set(variants))
        if unknown:
            raise ValueError(f"unknown variants: {unknown}")
        variants = [name for name in variants if name in wanted]
    if args.reranker != "both":
        variants = [
            name
            for name in variants
            if (
                (not name.startswith("hybrid_rerank") and not name.startswith("dense_rerank"))
                or name.endswith("_alt") == (args.reranker == "alt")
            )
        ]
    if not variants:
        raise ValueError("no variants selected")
    return variants


def gold_snippets(improved_chunks: list[dict[str, Any]]) -> dict[tuple[str, int], str]:
    first: dict[tuple[str, int], str] = {}
    for chunk in improved_chunks:
        key = (str(chunk["doc_id"]), int(chunk["page"]))
        if key not in first:
            first[key] = snippet(chunk.get("search_text") or chunk.get("text") or "")
    return first


def run(
    settings: Settings,
    questions: list[dict[str, Any]],
    variants: list[str],
    modes: list[str],
    improved_chunks: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    snippets = gold_snippets(improved_chunks)
    wall_times: dict[str, float] = {}
    candidate_counts: dict[str, int] = {}
    retrievers: dict[str, Stage5Retriever] = {}
    partial_path = out_dir / "retrieval_records.partial.jsonl"

    if partial_path.exists():
        with partial_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
        logger.info("resumed %d records from %s", len(records), partial_path)

    done_counts: dict[tuple[str, str], int] = {}
    done_qids: dict[tuple[str, str], set[str]] = {}
    for r in records:
        key = (str(r["variant"]), str(r["mode"]))
        done_counts[key] = done_counts.get(key, 0) + 1
        done_qids.setdefault(key, set()).add(str(r["id"]))

    def _flush_partial() -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with partial_path.open("w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    try:
        for variant in variants:
            needed_modes = [m for m in modes if done_counts.get((variant, m), 0) < len(questions)]
            if not needed_modes:
                logger.info("variant=%s already complete, skipping", variant)
                continue
            retriever = Stage5Retriever(settings, variant)
            retrievers[variant] = retriever
            for mode in needed_modes:
                key = (variant, mode)
                already = done_qids.get(key, set())
                if already:
                    logger.info(
                        "variant=%s mode=%s resuming (%d/%d already done)",
                        variant,
                        mode,
                        len(already),
                        len(questions),
                    )
                started = time.perf_counter()
                for question in questions:
                    qid = str(question["id"])
                    if qid in already:
                        continue
                    doc_ids = [str(question["doc_id"])] if mode == "doc_given" else None
                    last_exc: Exception | None = None
                    for attempt in range(3):
                        try:
                            hits, timings = retriever.retrieve_timed(
                                str(question["question"]), doc_ids=doc_ids, k=max(K_VALUES)
                            )
                            break
                        except Exception as exc:
                            last_exc = exc
                            name = exc.__class__.__name__
                            msg = str(exc)
                            if attempt < 2 and ("InternalError" in name or "Error finding id" in msg):
                                logger.warning(
                                    "retrying %s/%s/%s after %s: %s",
                                    variant,
                                    mode,
                                    qid,
                                    name,
                                    msg,
                                )
                                time.sleep(1.0 * (attempt + 1))
                                # drop cached collection to force reconnect on retry
                                retriever._collection = None
                                continue
                            raise
                    else:
                        assert last_exc is not None
                        raise last_exc
                    pages = gold_pages(question)
                    gold_text = snippets.get((str(question["doc_id"]), pages[0]), "") if pages else ""
                    records.append(
                        question_record(
                            question,
                            mode,
                            variant,
                            hits,
                            timings.as_dict(),
                            gold_text,
                        )
                    )
                    already.add(qid)
                    done_counts[key] = done_counts.get(key, 0) + 1
                    if done_counts[key] % 10 == 0:
                        _flush_partial()
                seconds = time.perf_counter() - started
                wall_times[f"{variant}/{mode}"] = round(seconds, 3)
                candidate_counts[f"{variant}/{mode}"] = retriever.last_candidate_count
                _flush_partial()
                logger.info(
                    "variant=%s mode=%s questions=%d wall=%.2fs last_candidates=%d",
                    variant,
                    mode,
                    len(questions),
                    seconds,
                    retriever.last_candidate_count,
                )
    finally:
        _flush_partial()
        for retriever in retrievers.values():
            for attribute in ("_embedder", "_reranker", "_collection", "_bm25"):
                setattr(retriever, attribute, None)

    grouped = {
        "overall": aggregate_records(records, "overall"),
        "document": aggregate_records(records, "document"),
        "qtype": aggregate_records(records, "qtype"),
        "split": aggregate_records(records, "split"),
    }
    misses = worst_dev_misses(records)

    basic_path = chunks_path(settings)
    improved_path = chunks_path_improved(settings)
    coverage = audit_coverage(read_chunks(basic_path), read_chunks(improved_path), questions)
    notes = [
        "mode doc_given filters Chroma with a where clause and masks BM25 scores to "
        "the question's doc_id; mode all searches the full index.",
        f"candidate_k={settings.retrieval.stage5_candidate_k} per side, "
        f"rrf_k={settings.retrieval.rrf_k}, rerank pool={settings.retrieval.stage5_rerank_k}.",
        f"seed={settings.project.seed}; config fingerprint={settings.fingerprint()}.",
        f"environment: python {platform.python_version()}, {platform.platform()}, "
        f"embedding={settings.models.embedding}, device={settings.models.device}.",
        "Evidence metrics exclude rows with neither gold_value nor must_include "
        "(fb-amd-01279, fb-aexp-00720, fb-aexp-00723).",
        "Evidence Recall@k requires one top-k chunk to contain the gold value or all "
        "must_include groups; the coverage check allows groups across all chunks of a "
        "gold page. Evidence is not restricted to gold pages in either metric.",
        "hybrid_rerank_improved_alt uses models.reranker_alt (BAAI/bge-reranker-base); "
        "all other reranked variants use models.reranker.",
        f"corpus sha256: questions={sha256_file(settings.questions_path)[:12]}, "
        f"basic={sha256_file(basic_path)[:12]}, improved={sha256_file(improved_path)[:12]}.",
    ]
    paths = write_retrieval_results(out_dir, grouped, coverage, misses, notes)

    provenance = {
        "config_fingerprint": settings.fingerprint(),
        "seed": settings.project.seed,
        "n_questions": len(questions),
        "variants": variants,
        "modes": modes,
        "k_values": list(K_VALUES),
        "wall_seconds_by_variant_mode": wall_times,
        "last_candidate_count": candidate_counts,
        "rerankers": {
            "default": settings.models.reranker,
            "alt": settings.models.reranker_alt,
        },
        "sha256": {
            "questions": sha256_file(settings.questions_path),
            "chunks_basic": sha256_file(basic_path),
            "chunks_improved": sha256_file(improved_path),
        },
        "outputs": paths,
    }
    provenance_path = out_dir / "retrieval_run.json"
    provenance_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {"grouped": grouped, "misses": misses, "paths": paths, "provenance": provenance}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    configure_logging(settings.project.log_level)
    variants = select_variants(args)
    modes = ["doc_given", "all"] if args.mode == "both" else [args.mode]
    questions = [
        row
        for row in load_questions(settings.questions_path)
        if row.get("qtype") != "unanswerable" and row.get("category") != "unanswerable"
    ]
    improved_path = chunks_path_improved(settings)
    improved = read_chunks(improved_path)
    out_dir = Path(args.out) if args.out else settings.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    result = run(settings, questions, variants, modes, improved, out_dir)
    grouped = result["grouped"]

    print(f"Stage 5 retrieval eval: {len(questions)} answerable questions")
    print("Variants: " + ", ".join(variants))
    print("Modes: " + ", ".join(modes))
    print()
    print("## Overall")
    print(format_metrics(grouped["overall"], "overall"))
    print()
    print("## By document")
    print(format_metrics(grouped["document"], "document"))
    print()
    print("## By question type")
    print(format_metrics(grouped["qtype"], "qtype"))
    print()
    print("## By split")
    print(format_metrics(grouped["split"], "split"))
    print()
    print("## Latency (median/p95 ms)")
    print(format_latency(grouped["overall"], "overall"))
    print()
    print("## Ten worst dev misses (hybrid_rerank_improved, doc-given only)")
    print(format_worst_misses(result["misses"]))
    print()
    print("Coverage detail: " + result["paths"]["summary"])
    for name, path in result["paths"].items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
