"""Import FinanceBench gold answers (delegates to finrag.eval.financebench_import)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finrag.eval.financebench_import import main

if __name__ == "__main__":
    sys.exit(main())
