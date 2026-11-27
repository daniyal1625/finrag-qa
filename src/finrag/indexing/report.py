"""Stage 4 report: chunk counts, wordpiece stats, timings and sample table chunks."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

from finrag.chunking.audit import LengthStats, format_table, length_stats
from finrag.chunking.chunker import chunks_path, read_chunks
from finrag.chunking.table_aware import MISSING_UNITS, chunks_path_improved
from finrag.chunking.tokenizer import TokenCounter, WordPieceTokenizer
from finrag.config import Settings

logger = logging.getLogger("finrag.indexing.report")


def _stats_lines(stats: list[Any], limit: int) -> list[str]:
    lines = [format_table(stats, limit=limit)]
    lines.append(
        "(wordpieces, no CLS/SEP; the retrieval header adds up to 13 for basic "
        "chunks, so the longest embedded passage is 413 - still under BGE's 512)"
    )
    return lines


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run the upstream Stage 4 target first")
    return json.loads(path.read_text(encoding="utf-8"))


def _detail_rows(chunks: list[dict], limit: int, counter: TokenCounter, *, improved: bool) -> list[Any]:
    groups: dict[str, list[str]] = defaultdict(list)
    for chunk in chunks:
        label = f"{chunk['doc_id']}/{chunk['chunk_type']}" if improved else str(chunk["doc_id"])
        text = str(chunk["search_text"]) if improved else str(chunk["text"])
        groups[label].append(text)
    return [length_stats(label, texts, counter, limit=limit) for label, texts in sorted(groups.items())]


def _count_rows(basic: list[dict], improved: list[dict]) -> list[str]:
    groups: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for chunk in basic:
        groups[str(chunk["doc_id"])]["basic"] += 1
    for chunk in improved:
        groups[str(chunk["doc_id"])][str(chunk["chunk_type"])] += 1
    lines = [f"{'doc_id':<18} {'basic':>7} {'table':>7} {'text':>7} {'improved':>10}"]
    lines.append("-" * 52)
    for doc_id in sorted(groups):
        counts = groups[doc_id]
        basic = counts.get("basic", 0)
        table = counts.get("table", 0)
        text = counts.get("text", 0)
        lines.append(
            f"{doc_id:<18} {basic:>7} {table:>7} {text:>7} {table + text:>10}"
        )
    totals = [sum(counts.get(key, 0) for counts in groups.values()) for key in ("basic", "table", "text")]
    lines.append("-" * 52)
    lines.append(
        f"{'ALL':<18} {totals[0]:>7} {totals[1]:>7} {totals[2]:>7} {totals[1] + totals[2]:>10}"
    )
    return lines


def _pick_sample(chunks: list[dict], doc_id: str, scope: str, keywords: list[str]) -> dict | None:
    candidates = [
        chunk
        for chunk in chunks
        if chunk["doc_id"] == doc_id and chunk["chunk_type"] == "table"
    ]
    if not candidates:
        return None

    def score(chunk: dict) -> tuple[int, int]:
        body = str(chunk["text"]).lower()
        hits = sum(keyword in body for keyword in keywords)
        return (hits + (5 if chunk["scope"] == scope else 0), -int(chunk["page"]))

    return max(candidates, key=score)


def _sample_block(chunk: dict | None, title: str, expected_scope: str) -> list[str]:
    if chunk is None:
        return [f"--- {title} ---", "NOT FOUND (no matching improved table chunk)", ""]
    units = str(chunk["units"])
    shown_units = units and units != MISSING_UNITS and units.lower() in str(chunk["text"]).lower()
    plausible = chunk["scope"] == expected_scope
    lines = [
        f"--- {title} ---",
        f"doc_id={chunk['doc_id']} page={chunk['page']} chunk_id={chunk['chunk_id']}",
        f"units={units!r} scope={chunk['scope']!r} section={chunk['section']!r}",
        f"units line shown: {'YES' if shown_units else 'NO'}; "
        f"plausible scope ({expected_scope}): {'YES' if plausible else 'NO'}",
        "",
        str(chunk["text"]),
        "",
    ]
    return lines


def build_report(settings: Settings) -> str:
    basic = read_chunks(chunks_path(settings))
    improved_rows = read_chunks(chunks_path_improved(settings))

    tokenizer = WordPieceTokenizer.load(
        settings.models.embedding, max_seq_length=settings.models.embedding_max_seq_length
    )
    # Plain wordpiece counts here (no CLS/SEP) so the 400 cap is measured the same
    # way as the chunkers enforce it. The MiniLM audit in section 1 includes specials.
    counter = tokenizer
    basic_limit = settings.chunking.max_tokens
    improved_limit = settings.chunking.table_max_tokens

    audit = load_json(settings.processed_dir / "chunk_audit_minilm.json")
    table_timing = load_json(settings.processed_dir / "tables.timing.json")
    index_timing = load_json(settings.index_dir / "stage4.timing.json")

    basic_stats = _detail_rows(basic, basic_limit, counter, improved=False)
    improved_stats = _detail_rows(improved_rows, improved_limit, counter, improved=True)
    all_stats = [
        length_stats(
            "ALL basic",
            [str(chunk["text"]) for chunk in basic],
            counter,
            limit=basic_limit,
        ),
        length_stats(
            "ALL improved",
            [str(chunk["search_text"]) for chunk in improved_rows],
            counter,
            limit=improved_limit,
        ),
    ]

    lines: list[str] = [
        "# Stage 4 report — chunking and indexing",
        "",
        f"embedding model (both systems): {settings.models.embedding}",
        "",
        "## 1. Audit of the pre-Stage-4 chunks (real all-MiniLM-L6-v2 tokenizer)",
        "",
        f"tokenizer={audit['model']} max_seq_length={audit['max_seq_length']} "
        "(counts include CLS/SEP)",
        "",
    ]
    lines.extend(
        format_table(
            [LengthStats(**row) for row in audit["rows"]], limit=audit["max_seq_length"]
        ).splitlines()
    )
    lines.extend(
        [
            "",
            "## 2. Chunk counts per document and type",
            "",
        ]
    )
    lines.extend(_count_rows(basic, improved_rows))
    lines.extend(["", "## 3. Wordpiece length stats", "", "basic (limit 400):"])
    lines.extend(_stats_lines(basic_stats, basic_limit))
    lines.extend(["", "improved (limit 400):"])
    lines.extend(_stats_lines(improved_stats, improved_limit))
    lines.extend(["", "overall:"])
    lines.extend(format_table(all_stats, limit=400).splitlines())

    lines.extend(
        [
            "",
            "## 4. Table extraction time per document",
            "",
            f"{'doc_id':<18} {'tables':>7} {'pages':>7} {'seconds':>9} {'workers':>9}",
            "-" * 60,
        ]
    )
    for doc_id in sorted(table_timing):
        info = table_timing[doc_id]
        lines.append(
            f"{doc_id:<18} {info['tables']:>7} {info['pages']:>7} "
            f"{info['seconds']:>8.2f}s {info.get('workers', '-')!s:>9}"
        )

    lines.extend(
        [
            "",
            "## 5. Index build time",
            "",
            f"model load: {index_timing['model_load_seconds']:.2f}s",
            f"total:      {index_timing['total_seconds']:.2f}s",
            "",
            f"{'stage':<20} {'seconds':>9} {'chunks':>8}",
            "-" * 40,
        ]
    )
    for key in ("bm25_basic", "bm25_improved", "chroma_basic", "chroma_improved"):
        info = index_timing[key]
        lines.append(
            f"{key:<20} {info['seconds']:>8.2f}s {info['n_chunks']:>8}"
        )
    lines.append(f"legacy collections deleted: {index_timing['prune']['deleted']}")

    lines.extend(
        [
            "",
            "## 6. Three improved table chunks as stored",
            "",
        ]
    )
    lines.extend(
        _sample_block(
            _pick_sample(
                improved_rows,
                "lucky_ar_2025",
                "consolidated",
                ["consolidated statement of profit or loss", "statement of profit or loss", "profit or loss"],
            ),
            "Lucky Cement — consolidated profit and loss",
            "consolidated",
        )
    )
    lines.extend(
        _sample_block(
            _pick_sample(
                improved_rows,
                "bank_ar_2025",
                "unconsolidated",
                ["profit after taxation", "profit before taxation", "unconsolidated statement of profit and loss"],
            ),
            "MCB Bank — standalone profit and loss",
            "unconsolidated",
        )
    )
    lines.extend(
        _sample_block(
            _pick_sample(
                improved_rows,
                "sec_10k_a",
                "consolidated",
                ["consolidated statements of operations", "statements of operations"],
            ),
            "AMD — income statement",
            "consolidated",
        )
    )
    return "\n".join(lines) + "\n"


def write_report(settings: Settings) -> Path:
    report = build_report(settings)
    out = settings.processed_dir / "stage4_report.md"
    out.write_text(report, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    from finrag.config import load_settings
    from finrag.logging_utils import configure_logging

    settings = load_settings(args.config)
    configure_logging(settings.project.log_level)
    out = write_report(settings)
    print(out.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
