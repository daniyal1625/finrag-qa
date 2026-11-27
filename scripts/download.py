"""Thin entry point: download the public corpus. See finrag.ingest.download."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python scripts/<name>.py` without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.ingest.download import main

if __name__ == "__main__":
    raise SystemExit(main())
