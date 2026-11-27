"""Stage 7c retrieval-only confidence threshold study (no LLM, no gold edits).

Runs the exact improved retrieval variant used by generation over 23 dev answerable
questions and 12 NEW synthetic unanswerable questions, prints the top-score table,
AUC and percentile thresholds, and writes a reproducible JSON record. The chosen
threshold must then be copied into ``config.yaml`` before the guard is enabled.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from finrag.config import load_settings
from finrag.eval.guard_eval import auc_score, choose_threshold, threshold_rows
from finrag.eval.retrieval_eval import format_table
from finrag.eval.run_eval import load_questions
from finrag.generation.stage6 import stage6_settings
from finrag.retrieval.stage5 import Stage5Retriever

VARIANT = "hybrid_rerank_improved"
TOP_K = 5


def load_synthetic(path: Path) -> list[dict[str, Any]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rows = payload.get("questions") or []
    if not rows:
        raise ValueError(f"no questions in {path}")
    return [dict(row) for row in rows]


def top_scores(settings: Any, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Score every query with retrieval only; the top reranker score is hits[0].score."""
    cfg = stage6_settings(settings, "improved")
    retriever = Stage5Retriever(cfg, VARIANT)
    scored: list[dict[str, Any]] = []
    try:
        for row in rows:
            hits, timings = retriever.retrieve_timed(
                str(row["question"]), doc_ids=[str(row["doc_id"])], k=TOP_K
            )
            scored.append(
                {
                    **row,
                    "top_score": float(hits[0].score) if hits else 0.0,
                    "n_hits": len(hits),
                    "retrieve_ms": round(1000.0 * timings.total_s, 1),
                }
            )
    finally:
        for attr in ("_embedder", "_reranker", "_collection", "_bm25"):
            setattr(retriever, attr, None)
    return scored


def score_table(scored: list[dict[str, Any]]) -> str:
    rows = [
        [
            row["group"],
            row["id"],
            row["doc_id"],
            row["category"],
            f"{row['top_score']:.6f}",
            row["n_hits"],
            " ".join(str(row["question"]).split()),
        ]
        for row in sorted(
            scored,
            key=lambda item: (item["group"] != "dev_answerable", -item["top_score"], item["id"]),
        )
    ]
    return format_table(
        ["group", "id", "doc_id", "category", "top_score", "hits", "question"], rows
    )


def threshold_table(rows: list[dict[str, Any]]) -> str:
    return format_table(
        [
            "dev percentile",
            "threshold",
            "answerable wrongly abstained",
            "synthetic caught",
        ],
        [
            [
                row["percentile"],
                f"{row['threshold']:.6f}",
                f"{row['wrong_abstentions']}/{row['n_answerable']}",
                f"{row['caught']}/{row['n_unanswerable']}",
            ]
            for row in rows
        ],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    settings = load_settings(args.config)
    synthetic_path = settings.resolve(settings.guards.synthetic_questions)
    synthetic = load_synthetic(synthetic_path)

    all_questions = load_questions(settings.questions_path, split="all")
    gold_ids = {str(row["id"]) for row in all_questions}
    overlap = sorted({str(row["id"]) for row in synthetic} & gold_ids)
    if overlap:
        raise ValueError(f"synthetic ids overlap eval/questions.yaml: {overlap}")

    dev = [
        row
        for row in load_questions(settings.questions_path, split="dev")
        if str(row.get("qtype") or "").lower() != "unanswerable"
    ]
    if len(dev) != 23:
        raise ValueError(f"expected 23 dev answerable questions, got {len(dev)}")

    rows: list[dict[str, Any]] = [
        {
            "group": "dev_answerable",
            "id": str(row["id"]),
            "doc_id": str(row["doc_id"]),
            "category": "answerable",
            "question": str(row["question"]),
        }
        for row in dev
    ]
    rows.extend(
        {
            "group": "synthetic_unanswerable",
            "id": str(row["id"]),
            "doc_id": str(row["doc_id"]),
            "category": str(row["category"]),
            "question": str(row["question"]),
        }
        for row in synthetic
    )

    scored = top_scores(settings, rows)
    answerable_scores = [row["top_score"] for row in scored if row["group"] == "dev_answerable"]
    unanswerable_scores = [
        row["top_score"] for row in scored if row["group"] == "synthetic_unanswerable"
    ]
    auc = auc_score(
        [*answerable_scores, *unanswerable_scores],
        [1] * len(answerable_scores) + [0] * len(unanswerable_scores),
    )
    thresholds = threshold_rows(answerable_scores, unanswerable_scores)
    chosen = choose_threshold(thresholds, auc)

    print("## Stage 7c retrieval-only top reranker scores")
    print(score_table(scored))
    print()
    print(f"AUC (answerable vs synthetic unanswerable): {auc:.4f}")
    print()
    print("## Threshold candidates (guard fires when top_score < threshold)")
    print(threshold_table(thresholds))
    print()
    if chosen is None:
        reason = (
            "AUC < 0.70"
            if auc < 0.70
            else "no percentile wrongly abstains at most 2 of 23 answerable questions"
        )
        print(f"Decision: score guard DISABLED ({reason}).")
    else:
        print(
            f"Decision: score guard ENABLED at percentile {chosen['percentile']}, "
            f"threshold {chosen['threshold']:.6f}: catches {chosen['caught']}/12 synthetic, "
            f"wrongly abstains {chosen['wrong_abstentions']}/23 answerable."
        )
        print(
            "config.yaml -> guards: "
            f"score_guard_enabled: true, score_threshold: {chosen['threshold']:.6f}, "
            f"score_percentile: {chosen['percentile']}, score_auc: {auc:.4f}"
        )

    out_dir = settings.results_dir / "stage7c"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "guard_analysis.json"
    out_path.write_text(
        json.dumps(
            {
                "variant": VARIANT,
                "top_k": TOP_K,
                "auc": auc,
                "thresholds": thresholds,
                "chosen": chosen,
                "scores": scored,
            },
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"record: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
