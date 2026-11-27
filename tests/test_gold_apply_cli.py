from __future__ import annotations

import importlib.util
from pathlib import Path


def test_gold_apply_parser_accepts_dry_run() -> None:
    path = Path(__file__).resolve().parents[1] / "scripts" / "gold_apply.py"
    spec = importlib.util.spec_from_file_location("gold_apply_cli", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    args = module.build_parser().parse_args(["bank_ar_2025", "--dry-run"])
    assert args.doc_id == "bank_ar_2025"
    assert args.dry_run is True
    assert args.confirm is False
    assert args.force is False
