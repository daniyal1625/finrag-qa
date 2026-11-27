"""Thin entry point: build Stage 4 basic + improved indexes (BGE + BM25)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.indexing.stage4 import main

if __name__ == "__main__":
    raise SystemExit(main())
