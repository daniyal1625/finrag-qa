"""Pick SEC 10-K documents from the public FinanceBench sample.

Steps
-----
1. Fetch the two public metadata files from github.com/patronus-ai/financebench
   (``data/financebench_open_source.jsonl`` and ``data/financebench_document_information.jsonl``)
   into ``data/raw/financebench/`` — cached, so repeated runs are offline.
2. Count questions per ``doc_name`` and join company / doc_type / year.
3. List the top N documents by question count with PDF URL and file size.
4. Write the candidate table to ``data/processed/financebench_candidates.json``
   (gitignored, derived) and print it.

No PDFs are fetched here: two documents must be confirmed by the user first, then added
to ``data/sources.yaml`` and downloaded by ``make download``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.config import load_settings
from finrag.eval.financebench import (
    CONTENTS_API,
    DATA_FILES,
    RAW_BASE,
    build_candidates,
)
from finrag.ingest.http import fetch_cached
from finrag.logging_utils import configure_logging, timed


def fetch(url: str, dest: Path, user_agent: str, *, retries: int = 3, timeout: int = 120) -> Path:
    """Download once; reuse the cache afterwards. Errors are raised verbatim."""
    return fetch_cached(url, dest, user_agent, retries=retries, timeout=timeout)


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def fetch_pdf_sizes(user_agent: str) -> dict[str, int]:
    """File sizes from the GitHub contents API (metadata only, not the PDFs)."""
    try:
        response = requests.get(CONTENTS_API, headers={"User-Agent": user_agent}, timeout=60)
        response.raise_for_status()
        return {str(item["name"]): int(item["size"]) for item in response.json()}
    except (requests.RequestException, ValueError, KeyError) as exc:
        print(f"warning: could not list pdfs/ sizes: {type(exc).__name__}: {exc}", file=sys.stderr)
        return {}


def print_table(candidates: list[dict]) -> None:
    header = f"{'#':>2}  {'doc_name':30} {'qs':>3} {'company':26} {'type':5} {'year':5} {'MB':>6}"
    print(header)
    print("-" * len(header))
    for index, item in enumerate(candidates, start=1):
        mb = f"{item['bytes'] / 1e6:.1f}" if item.get("bytes") else "?"
        print(
            f"{index:>2}  {item['doc_name'][:30]:30} {item['questions']:>3} "
            f"{str(item['company'])[:26]:26} {str(item['doc_type'])[:5]:5} "
            f"{str(item['doc_period'])[:5]:5} {mb:>6}"
        )
    print()
    for index, item in enumerate(candidates, start=1):
        print(f"[{index}] {item['pdf_url']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List FinanceBench documents by question count.")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    settings = load_settings(args.config)
    configure_logging(settings.project.log_level)
    cache_dir = settings.raw_dir / "financebench"
    user_agent = settings.ingest.user_agent

    with timed("fetch financebench metadata", None):
        for name in DATA_FILES:
            fetch(f"{RAW_BASE}/data/{name}", cache_dir / name, user_agent)
        sizes = fetch_pdf_sizes(user_agent)

    questions = read_jsonl(cache_dir / DATA_FILES[0])
    documents = read_jsonl(cache_dir / DATA_FILES[1])
    candidates = build_candidates(questions, documents, sizes, top_n=args.top)

    print()
    print(
        f"FinanceBench open-source sample: {len(questions)} questions across "
        f"{len({q.get('doc_name') for q in questions if q.get('doc_name')})} documents"
    )
    print_table(candidates)

    out = settings.processed_dir / "financebench_candidates.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(candidates, indent=2) + "\n", encoding="utf-8")
    print(f"\ncandidate table: {out}")
    print("Confirm TWO documents before adding them to data/sources.yaml; no PDFs downloaded yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
