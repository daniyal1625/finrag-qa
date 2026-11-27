"""Count chunks whose exact embedding input exceeds the embedder's 512-token limit.

The HF ``537 > 512`` warning seen during generation is emitted while *counting* the
assembled prompt in ``select_context``; it is not an embedding call. This script checks
the actual stored inputs, including the provenance header, for both chunk sets.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.chunking.chunker import chunks_path, read_chunks
from finrag.chunking.table_aware import chunks_path_improved
from finrag.chunking.tokenizer import WordPieceTokenizer
from finrag.config import load_settings
from finrag.indexing.stage4 import basic_embedding_text, improved_embedding_text

SETS = (
    ("basic", chunks_path, basic_embedding_text),
    ("improved", chunks_path_improved, improved_embedding_text),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    settings = load_settings(args.config)
    limit = settings.models.embedding_max_seq_length
    tokenizer = WordPieceTokenizer.load(
        settings.models.embedding, max_seq_length=limit
    )
    for label, path_fn, text_fn in SETS:
        path = path_fn(settings)
        chunks = read_chunks(path)
        over: list[tuple[int, str, str, object]] = []
        for chunk in chunks:
            length = tokenizer.count_with_special_tokens(text_fn(chunk))
            if length > limit:
                over.append(
                    (
                        length,
                        str(chunk.get("chunk_id")),
                        str(chunk.get("doc_id")),
                        chunk.get("page"),
                    )
                )
        over.sort(reverse=True)
        worst = over[0][0] if over else 0
        print(
            f"{label}: {len(over)}/{len(chunks)} chunks exceed {limit} tokens "
            f"including header (max observed {worst})"
        )
        for row in over[:10]:
            print(f"  length={row[0]} chunk={row[1]} doc={row[2]} page={row[3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
