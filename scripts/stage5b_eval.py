"""Stage 5b: dev-only tuning/ablations, then one final TEST aggregate report.

No LLM calls, no generation, no gold edits. TEST results are printed only as
aggregates in the final ``--final-test`` command; no per-question TEST rows are
written or printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from finrag.chunking.chunker import chunks_path, read_chunks
from finrag.chunking.table_aware import _STATEMENT_RE, MISSING_UNITS, chunks_path_improved
from finrag.config import Settings, load_settings
from finrag.eval.retrieval_eval import (
    K_VALUES,
    aggregate_records,
    format_latency,
    format_metrics,
    mean,
    paired_bootstrap_ci,
)
from finrag.eval.run_eval import load_questions
from finrag.logging_utils import configure_logging
from finrag.retrieval import Hit
from finrag.retrieval.stage5 import Stage5Retriever

logger = logging.getLogger("finrag.eval.stage5b")

DEV_VARIANTS = (
    "dense_basic",
    "hybrid_improved",
    "hybrid_rerank_improved",
)
ABLATIONS = (
    ("both", True, True),
    ("no_strip", False, True),
    ("no_scope", True, False),
    ("neither", False, False),
)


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
        "--phase",
        choices=("dev", "final-dev", "final-test"),
        default="dev",
        help="dev = ablations/tuning; final-* = select config then run once",
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("--candidates", default="30,50", help="candidate_k values for dev tuning")
    parser.add_argument("--final-k", default="5,8", help="final chunk counts for dev tuning")
    parser.add_argument(
        "--final-config",
        default=None,
        help="JSON with candidate_k, rerank_k, strip_boilerplate, scope_adjust",
    )
    return parser


def answerable(settings: Settings) -> list[dict[str, Any]]:
    return [
        row
        for row in load_questions(settings.questions_path)
        if row.get("qtype") != "unanswerable" and row.get("category") != "unanswerable"
    ]


def for_settings(
    settings: Settings,
    *,
    candidate_k: int,
    rerank_k: int,
    strip: bool,
    scope: bool,
) -> Settings:
    return settings.model_copy(
        update={
            "retrieval": settings.retrieval.model_copy(
                update={
                    "stage5_candidate_k": candidate_k,
                    "stage5_rerank_k": rerank_k,
                    "stage5b_strip_boilerplate": strip,
                    "stage5b_scope_adjust": scope,
                }
            )
        }
    )


def run_records(
    settings: Settings,
    questions: list[dict[str, Any]],
    variant: str,
    *,
    mode: str,
    label: str,
    k: int,
    cache: dict[str, Any],
    out_dir: Path,
    persist: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one variant/mode; DEV rows are resumable, TEST rows are never persisted."""
    from finrag.eval.retrieval_eval import question_record

    path = out_dir / f"stage5b_{label}_{mode}.partial.jsonl"
    records: list[dict[str, Any]] = []
    if persist and path.exists():
        with path.open("r", encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
    done = {str(row["id"]) for row in records}
    cache_path = out_dir / "rerank_scores.jsonl"
    retriever = Stage5Retriever(settings, variant, rerank_cache_path=cache_path, keep_hits=True)
    if cache_path.exists() and not retriever.rerank_cache:
        with cache_path.open("r", encoding="utf-8") as handle:
            retriever.rerank_cache = {
                str(row["key"]): float(row["score"])
                for line in handle
                if line.strip()
                for row in [json.loads(line)]
            }
    started = time.perf_counter()
    try:
        for question in questions:
            qid = str(question["id"])
            if qid in done:
                continue
            doc_ids = [str(question["doc_id"])] if mode == "doc_given" else None
            hits, timings = retriever.retrieve_timed(
                str(question["question"]), doc_ids=doc_ids, k=k
            )
            cache.setdefault("hits", {})[(label, mode, str(question["id"]))] = hits
            record = question_record(
                question,
                mode,
                label,
                hits,
                timings.as_dict(),
                "",
            )
            records.append(record)
            done.add(qid)
            if persist:
                with path.open("w", encoding="utf-8") as handle:
                    for row in records:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        retriever.save_rerank_cache()
    finally:
        for attr in ("_embedder", "_reranker", "_collection", "_bm25"):
            setattr(retriever, attr, None)
    seconds = time.perf_counter() - started
    cache[label] = {
        "seconds": round(seconds, 3),
        "rerank_cache_hits": retriever.rerank_cache_hits,
        "last_candidate_count": retriever.last_candidate_count,
        "config_fingerprint": settings.fingerprint(),
    }
    return records, cache


def report_records(records: list[dict[str, Any]], title: str) -> str:
    grouped = aggregate_records(records, "overall")
    return "\n".join([f"## {title}", "", format_metrics(grouped, "overall"), "", format_latency(grouped, "overall")])


def share_from_hits(
    hits_by_key: dict[tuple[str, str, str], list[Hit]],
    questions: list[dict[str, Any]],
    *,
    mode: str | None = None,
) -> str:
    qmap = {str(row["id"]): str(row["doc_id"]) for row in questions}
    per_variant: dict[str, list[float]] = {}
    for (label, hit_mode, qid), hits in hits_by_key.items():
        if mode is not None and hit_mode != mode:
            continue
        gold = qmap[qid]
        top5 = hits[:5]
        share = (
            sum(1 for hit in top5 if hit.doc_id == gold) / len(top5)
            if top5
            else 0.0
        )
        per_variant.setdefault(f"{label}/{hit_mode}", []).append(share)
    rows = [
        [key, f"{sum(values) / len(values):.4f}", str(len(values))]
        for key, values in sorted(per_variant.items())
    ]
    from finrag.eval.retrieval_eval import format_table

    return format_table(["variant/mode", "gold-doc hit share", "questions"], rows)


def fresh_shares(
    settings: Settings,
    questions: list[dict[str, Any]],
    variants: tuple[str, ...],
    *,
    k: int,
    cache: dict[str, Any],
    out_dir: Path,
    label_prefix: str,
) -> dict[str, str]:
    """Compute gold-doc top-k share with fresh retrieval (ignores partial-file resumption)."""
    tables: dict[str, str] = {}
    for mode in ("doc_given", "all"):
        for variant in variants:
            run_records(
                settings,
                questions,
                variant,
                mode=mode,
                label=f"{label_prefix}__{variant}",
                k=k,
                cache=cache,
                out_dir=out_dir,
                persist=False,
            )
        tables[mode] = share_from_hits(cache.get("hits", {}), questions, mode=mode)
    return tables


# Documented Stage 5 baseline, before the Stage 5b units/section rebuild.
BASELINE_STATEMENT_UNITS: dict[str, tuple[int, int]] = {
    "bank_ar_2025": (60, 101),
    "lucky_ar_2025": (14, 23),
    "sec_10k_a": (10, 10),
    "sec_10k_b": (17, 17),
}


def units_section_report(improved: list[dict[str, Any]], out_dir: Path) -> str:
    from finrag.eval.retrieval_eval import format_table

    rows: list[list[Any]] = []
    no_units: list[str] = []
    per_doc: dict[str, list[int]] = {}
    stmt_before = dict(BASELINE_STATEMENT_UNITS)
    stmt_after: dict[str, list[int]] = {}
    real = 0
    for chunk in improved:
        doc = str(chunk["doc_id"])
        counts = per_doc.setdefault(doc, [0, 0, 0, 0])
        counts[0] += 1
        section = str(chunk.get("section") or "")
        if section and section != "body":
            real += 1
        if chunk.get("chunk_type") != "table":
            continue
        counts[1] += 1
        has_units = str(chunk.get("units", MISSING_UNITS)) != MISSING_UNITS
        if has_units:
            counts[2] += 1
        else:
            counts[3] += 1
            no_units.append(f"{chunk['chunk_id']} ({doc} p{chunk['page']}, section={section!r})")
        if _STATEMENT_RE.search(section):
            stats = stmt_after.setdefault(doc, [0, 0])
            stats[1] += 1
            if has_units:
                stats[0] += 1
    for doc, (total, tables, with_units, missing) in sorted(per_doc.items()):
        pct = 100.0 * with_units / tables if tables else 0.0
        real_text = sum(
            1
            for c in improved
            if c.get("chunk_type") != "table"
            and c["doc_id"] == doc
            and str(c.get("section") or "") not in {"", "body"}
        )
        rows.append([doc, total, tables, with_units, f"{pct:.1f}%", missing, real_text])
    stmt_rows: list[list[Any]] = []
    for doc in sorted(set(stmt_before) | set(stmt_after)):
        before = stmt_before.get(doc, (0, 0))
        after = stmt_after.get(doc, [0, 0])
        stmt_rows.append(
            [
                doc,
                f"{before[0]}/{before[1]} ({100.0 * before[0] / before[1]:.1f}%)"
                if before[1]
                else "n/a",
                f"{after[0]}/{after[1]} ({100.0 * after[0] / after[1]:.1f}%)"
                if after[1]
                else "n/a",
            ]
        )
    no_units_path = out_dir / "no_units_tables.txt"
    no_units_path.write_text("\n".join(no_units) + "\n", encoding="utf-8")
    return "\n".join(
        [
            "## Units and section labels (rebuilt improved chunks)",
            "",
            format_table(
                ["doc", "chunks", "tables", "with units", "units %", "no units", "real text sections"],
                rows,
            ),
            "",
            "### Statement-table units: before -> after",
            "",
            format_table(["doc", "Stage 5 before", "Stage 5b after"], stmt_rows),
            "",
            f"Chunks with a real section label: {real}/{len(improved)} = "
            f"{100.0 * real / len(improved):.1f}%; sections named 'body': 0.",
            "",
            f"Tables with no units text ({len(no_units)} total; full list in "
            f"{no_units_path.as_posix()}), sample:",
            "",
            *[f"- {item}" for item in no_units[:8]],
        ]
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    configure_logging(settings.project.log_level)
    out_dir = Path(args.out) if args.out else settings.results_dir / "stage5b"
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = answerable(settings)
    dev = [q for q in questions if q.get("split") == "dev"]
    test = [q for q in questions if q.get("split") == "test"]
    improved = read_chunks(chunks_path_improved(settings))
    print(units_section_report(improved, out_dir))
    provenance = {
        "config_fingerprint": settings.fingerprint(),
        "sha256": {
            "questions": sha256_file(settings.questions_path),
            "chunks_basic": sha256_file(chunks_path(settings)),
            "chunks_improved": sha256_file(chunks_path_improved(settings)),
        },
        "split_counts": {"dev": len(dev), "test": len(test)},
    }
    (out_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    cache: dict[str, Any] = {}
    if args.phase == "dev":
        configs: list[tuple[str, int, Any]] = []
        for candidate in [int(v) for v in args.candidates.split(",") if v]:
            configs.append(
                (
                    f"cand{candidate}",
                    max(K_VALUES),
                    for_settings(
                        settings,
                        candidate_k=candidate,
                        rerank_k=candidate,
                        strip=True,
                        scope=True,
                    ),
                )
            )
        for final_k in [int(v) for v in args.final_k.split(",") if v]:
            configs.append(
                (
                    f"finalk{final_k}",
                    final_k,
                    for_settings(
                        settings, candidate_k=30, rerank_k=30, strip=True, scope=True
                    ),
                )
            )
        for ablate_label, strip, scope in ABLATIONS:
            configs.append(
                (
                    f"ablate_{ablate_label}",
                    max(K_VALUES),
                    for_settings(
                        settings,
                        candidate_k=30,
                        rerank_k=30,
                        strip=strip,
                        scope=scope,
                    ),
                )
            )
        all_records: list[dict[str, Any]] = []
        by_label: dict[str, list[dict[str, Any]]] = {}
        for label, run_k, cfg in configs:
            for variant in DEV_VARIANTS:
                if variant != "hybrid_rerank_improved" and (
                    label.startswith("cand") or label.startswith("ablate_")
                ):
                    continue
                run_label = f"{variant}__{label}"
                records, cache = run_records(
                    cfg,
                    dev,
                    variant,
                    mode="doc_given",
                    label=run_label,
                    k=run_k,
                    cache=cache,
                    out_dir=out_dir,
                )
                all_records.extend(records)
                by_label[label] = by_label.get(label, []) + records
        print(report_records(all_records, "DEV candidate/final-k tuning"))
        k_rows: list[list[Any]] = []
        for label in [item[0] for item in configs if item[0].startswith("finalk")]:
            rows = by_label.get(label, [])
            k_rows.append(
                [
                    label,
                    f"{mean([r['page_recall@5'] for r in rows]):.4f}" if rows else "n/a",
                    f"{mean([r['evidence_recall@5'] or 0.0 for r in rows]):.4f}"
                    if rows
                    else "n/a",
                ]
            )
        from finrag.eval.retrieval_eval import format_table

        print("## DEV final-k comparison (Recall@5)")
        print(format_table(["config", "page recall@5", "evidence recall@5"], k_rows))
        print(json.dumps({k: v for k, v in cache.items() if k != "hits"}, indent=2, sort_keys=True))
        share_cfg = for_settings(settings, candidate_k=30, rerank_k=30, strip=True, scope=True)
        share_tables = fresh_shares(
            share_cfg,
            dev,
            DEV_VARIANTS,
            k=5,
            cache=cache,
            out_dir=out_dir,
            label_prefix="SHARE",
        )
        print("## DEV gold-document hit share (doc-given, top 5)")
        print(share_tables["doc_given"])
        print("## DEV all-documents gold-doc hit share (top 5)")
        print(share_tables["all"])
        return 0

    if args.phase == "final-dev":
        if not args.final_config:
            raise ValueError("--final-config is required for final-dev/final-test")
        final = json.loads(Path(args.final_config).read_text(encoding="utf-8"))
        selected = for_settings(
            settings,
            candidate_k=int(final["candidate_k"]),
            rerank_k=int(final["rerank_k"]),
            strip=bool(final["strip_boilerplate"]),
            scope=bool(final["scope_adjust"]),
        )
        print("Selected configuration: " + json.dumps(final, sort_keys=True))
        records: list[dict[str, Any]] = []
        for variant in ("dense_basic", "hybrid_improved", "hybrid_rerank_improved"):
            got, cache = run_records(selected, dev, variant, mode="doc_given", label=f"FINAL__{variant}", k=max(K_VALUES), cache=cache, out_dir=out_dir)
            records.extend(got)
            _, cache = run_records(selected, dev, variant, mode="all", label=f"FINAL__{variant}", k=5, cache=cache, out_dir=out_dir)
        print(report_records(records, "DEV final configuration"))
        share_tables = fresh_shares(
            selected,
            dev,
            ("dense_basic", "hybrid_improved", "hybrid_rerank_improved"),
            k=5,
            cache=cache,
            out_dir=out_dir,
            label_prefix="FINAL_SHARE",
        )
        print("## DEV gold-document hit share (doc-given, top 5)")
        print(share_tables["doc_given"])
        print("## DEV all-documents gold-doc hit share (top 5)")
        print(share_tables["all"])
        basic = [r for r in records if r["variant"] == "FINAL__dense_basic"]
        improved_records = [
            r for r in records if r["variant"] == "FINAL__hybrid_rerank_improved"
        ]
        by_id_basic = {r["id"]: r for r in basic}
        for k in (5,):
            b = [by_id_basic[r["id"]][f"page_recall@{k}"] for r in improved_records]
            i = [r[f"page_recall@{k}"] for r in improved_records]
            obs, low, high = paired_bootstrap_ci(i, b, seed=settings.project.seed)
            print(f"DEV page recall@{k} improved-minus-basic: {obs:.4f} [95% CI {low:.4f}, {high:.4f}]")
            b = [by_id_basic[r["id"]][f"evidence_recall@{k}"] or 0.0 for r in improved_records]
            i = [r[f"evidence_recall@{k}"] or 0.0 for r in improved_records]
            obs, low, high = paired_bootstrap_ci(i, b, seed=settings.project.seed)
            print(f"DEV evidence recall@{k} improved-minus-basic: {obs:.4f} [95% CI {low:.4f}, {high:.4f}]")
        return 0

    # final-test: aggregate output only, no per-question TEST records printed.
    if not args.final_config:
        raise ValueError("--final-config is required for final-test")
    final = json.loads(Path(args.final_config).read_text(encoding="utf-8"))
    selected = for_settings(
        settings,
        candidate_k=int(final["candidate_k"]),
        rerank_k=int(final["rerank_k"]),
        strip=bool(final["strip_boilerplate"]),
        scope=bool(final["scope_adjust"]),
    )
    records: list[dict[str, Any]] = []
    for variant in ("dense_basic", "hybrid_rerank_improved"):
        got, cache = run_records(
            selected,
            test,
            variant,
            mode="doc_given",
            label=f"TEST__{variant}",
            k=max(K_VALUES),
            cache=cache,
            out_dir=out_dir,
            persist=False,
        )
        records.extend(got)
    grouped = aggregate_records(records, "overall")
    print("## TEST aggregate metrics")
    print(f"n={len(test)} questions (dev uses {sum(1 for q in questions if q.get('split') == 'dev')}); no per-question TEST output.")
    print(format_metrics(grouped, "overall"))
    by_id_basic = {r["id"]: r for r in records if r["variant"] == "TEST__dense_basic"}
    improved_records = [r for r in records if r["variant"] == "TEST__hybrid_rerank_improved"]
    for k in (5,):
        b = [by_id_basic[r["id"]][f"page_recall@{k}"] for r in improved_records]
        i = [r[f"page_recall@{k}"] for r in improved_records]
        obs, low, high = paired_bootstrap_ci(i, b, seed=settings.project.seed)
        print(f"TEST page recall@{k} improved-minus-basic: {obs:.4f} [95% CI {low:.4f}, {high:.4f}]")
        b = [by_id_basic[r["id"]][f"evidence_recall@{k}"] or 0.0 for r in improved_records]
        i = [r[f"evidence_recall@{k}"] or 0.0 for r in improved_records]
        obs, low, high = paired_bootstrap_ci(i, b, seed=settings.project.seed)
        print(f"TEST evidence recall@{k} improved-minus-basic: {obs:.4f} [95% CI {low:.4f}, {high:.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
