"""Thin entry point: page JSONL -> overlapping chunks."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.chunking.chunker import main

if __name__ == "__main__":
    raise SystemExit(main())
