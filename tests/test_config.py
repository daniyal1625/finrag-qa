from __future__ import annotations

import pytest
from pydantic import ValidationError

from finrag.config import (
    PROJECT_ROOT,
    ChunkingConfig,
    EvalConfig,
    RetrievalConfig,
    Settings,
    load_settings,
)


def test_repo_config_file_loads_with_expected_values() -> None:
    settings = load_settings()
    assert settings.project.name == "finrag-qa"
    assert settings.project.seed == 42
    assert settings.models.temperature == 0.0
    assert settings.models.device == "cpu"
    assert settings.retrieval.top_k == 5
    assert settings.chunking.target_tokens < settings.chunking.max_tokens
    assert settings.parse.extractor in {"pymupdf", "pdfplumber"}


def test_paths_resolve_against_project_root() -> None:
    settings = Settings()
    assert settings.raw_dir == PROJECT_ROOT / "data" / "raw"
    assert settings.questions_path == PROJECT_ROOT / "eval" / "questions.yaml"


def test_env_override_wins_over_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINRAG_RETRIEVAL__TOP_K", "9")
    monkeypatch.setenv("FINRAG_MODELS__TEMPERATURE", "0")
    settings = Settings()
    assert settings.retrieval.top_k == 9
    assert settings.models.temperature == 0.0


def test_invalid_chunk_sizes_are_rejected() -> None:
    with pytest.raises(ValidationError):
        ChunkingConfig(target_tokens=256, max_tokens=200, overlap_tokens=32)
    with pytest.raises(ValidationError):
        ChunkingConfig(target_tokens=100, max_tokens=200, overlap_tokens=100)


def test_retrieval_weights_cannot_both_be_zero() -> None:
    with pytest.raises(ValidationError):
        RetrievalConfig(bm25_weight=0.0, dense_weight=0.0)


def test_eval_split_defaults_are_fixed() -> None:
    cfg = EvalConfig()
    assert cfg.split == "all"
    assert cfg.seed == 42
    assert cfg.dev_fraction == 0.45
    assert cfg.k_values == [1, 3, 5]


def test_invalid_eval_split_is_rejected() -> None:
    with pytest.raises(ValidationError, match="all/dev/test"):
        EvalConfig(split="holdout")


def test_eval_targets_match_the_55_question_set() -> None:
    targets = EvalConfig().targets
    assert (targets.financebench, targets.lucky, targets.bank, targets.sbp) == (14, 14, 13, 9)
    assert targets.unanswerable == 5
    assert targets.total == 55
    assert targets.doc_targets == {
        "lucky_ar_2025": 14,
        "bank_ar_2025": 13,
        "sbp_aar_2025": 9,
        "sec_10k_a": 7,
        "sec_10k_b": 7,
    }


def test_eval_targets_reject_an_inconsistent_total() -> None:
    with pytest.raises(ValidationError, match="add up to"):
        EvalConfig(targets={"financebench": 14, "total": 40})


def test_fingerprint_is_stable_and_sensitive(monkeypatch: pytest.MonkeyPatch) -> None:
    base = Settings()
    same = Settings()
    assert base.fingerprint() == same.fingerprint()

    monkeypatch.setenv("FINRAG_RETRIEVAL__TOP_K", "7")
    assert Settings().fingerprint() != base.fingerprint()
    monkeypatch.delenv("FINRAG_RETRIEVAL__TOP_K")


def test_missing_config_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_settings("does/not/exist.yaml")
