"""Typed configuration loaded from ``config.yaml`` (pydantic-settings).

Precedence: explicit constructor args > ``FINRAG_*`` env vars > ``config.yaml`` > defaults.
Nested env overrides use a double underscore, e.g. ``FINRAG_RETRIEVAL__TOP_K=8``.
Point at a different YAML file with ``FINRAG_CONFIG=path/to/config.yaml``.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def default_config_file() -> Path:
    """Config path from ``FINRAG_CONFIG`` or ``<project root>/config.yaml``."""
    env = os.environ.get("FINRAG_CONFIG")
    return Path(env).expanduser() if env else PROJECT_ROOT / "config.yaml"


class ProjectConfig(BaseModel):
    name: str = "finrag-qa"
    seed: int = 42
    log_level: str = "INFO"


class ModelConfig(BaseModel):
    embedding: str = "BAAI/bge-small-en-v1.5"
    embedding_max_seq_length: int = Field(default=512, gt=0)
    embedding_query_instruction: str = (
        "Represent this sentence for searching relevant passages: "
    )
    llm: str = "qwen2.5:3b"
    ollama_host: str = "http://127.0.0.1:11434"
    device: str = "cpu"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = 42
    num_predict: int = Field(default=512, gt=0)
    num_ctx: int = Field(default=4096, gt=0)
    # Stage 5 cross-encoders. ``reranker`` is the default S3 reranker; the
    # alternate one is selected with --reranker=alt (config switch).
    reranker: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_alt: str = "BAAI/bge-reranker-base"


class PathsConfig(BaseModel):
    data_raw: Path = Path("data/raw")
    data_processed: Path = Path("data/processed")
    data_index: Path = Path("data/index")
    chroma_dir: Path = Path("data/index/chroma")
    bm25_dir: Path = Path("data/index/bm25")
    manifest: Path = Path("data/raw/manifest.lock.json")
    sources: Path = Path("data/sources.yaml")
    eval_dir: Path = Path("eval")
    questions: Path = Path("eval/questions.yaml")
    results_dir: Path = Path("eval/results")


class IngestConfig(BaseModel):
    user_agent: str = "finrag-qa/0.1 (local research project)"
    timeout_s: int = Field(default=120, gt=0)
    retries: int = Field(default=3, ge=1)
    backoff_s: float = Field(default=2.0, ge=0.0)
    verify_pages: int = Field(default=3, ge=1)
    min_pages: int = Field(default=20, ge=1)


class ParseConfig(BaseModel):
    extractor: str = "pymupdf"
    fallback_to_pdfplumber: bool = True
    min_page_chars: int = Field(default=20, ge=0)

    @model_validator(mode="after")
    def _check_extractor(self) -> ParseConfig:
        if self.extractor not in {"pymupdf", "pdfplumber"}:
            raise ValueError(
                f"parse.extractor must be pymupdf or pdfplumber, got {self.extractor!r}"
            )
        return self


class ChunkingConfig(BaseModel):
    target_tokens: int = Field(default=200, gt=0)
    max_tokens: int = Field(default=400, gt=0)
    overlap_tokens: int = Field(default=48, ge=0)
    min_chunk_chars: int = Field(default=80, ge=0)
    drop_repeated_headers: bool = True
    improved_target_tokens: int = Field(default=300, gt=0)
    improved_overlap_tokens: int = Field(default=40, ge=0)
    table_max_tokens: int = Field(default=400, gt=0)
    table_workers: int = Field(default=3, ge=1, le=3)

    @model_validator(mode="after")
    def _check_sizes(self) -> ChunkingConfig:
        if self.overlap_tokens >= self.target_tokens:
            raise ValueError("chunking.overlap_tokens must be smaller than target_tokens")
        if self.max_tokens < self.target_tokens:
            raise ValueError("chunking.max_tokens must be >= target_tokens")
        if self.improved_overlap_tokens >= self.improved_target_tokens:
            raise ValueError(
                "chunking.improved_overlap_tokens must be smaller than improved_target_tokens"
            )
        if self.table_max_tokens < self.improved_target_tokens:
            raise ValueError("chunking.table_max_tokens must be >= improved_target_tokens")
        return self


class RetrievalConfig(BaseModel):
    top_k: int = Field(default=5, ge=1)
    candidate_k: int = Field(default=20, ge=1)
    hybrid: bool = True
    rrf_k: int = Field(default=60, ge=1)
    embedding_batch_size: int = Field(default=16, ge=1, le=128)
    bm25_weight: float = Field(default=1.0, ge=0.0)
    dense_weight: float = Field(default=1.0, ge=0.0)
    # Stage 5: 30 candidates from each side before RRF, 30 before reranking.
    stage5_candidate_k: int = Field(default=30, ge=1)
    stage5_rerank_k: int = Field(default=30, ge=1)
    # Stage 5b switches (improved pipeline only; dense_basic ignores them).
    stage5b_strip_boilerplate: bool = True
    stage5b_scope_adjust: bool = True
    stage5b_scope_penalty: float = Field(default=0.7, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_weights(self) -> RetrievalConfig:
        if self.bm25_weight == 0.0 and self.dense_weight == 0.0:
            raise ValueError("at least one of bm25_weight / dense_weight must be > 0")
        return self


class GenerationConfig(BaseModel):
    top_k: int = Field(default=5, ge=1)
    max_context_chars: int = Field(default=6000, gt=0)
    allow_extractive_fallback: bool = True


class GuardConfig(BaseModel):
    """Stage 7c deterministic abstention guards.

    ``score_guard_enabled`` is only turned on by ``scripts/analyze_guards.py`` when
    the retrieval-only analysis clears both the AUC and false-abstention limits.
    """

    date_guard_enabled: bool = True
    score_guard_enabled: bool = False
    score_threshold: float | None = None
    score_percentile: float | None = None
    score_auc: float | None = None
    synthetic_questions: Path = Path("eval/guard_synthetic.yaml")

    @model_validator(mode="after")
    def _check_threshold(self) -> GuardConfig:
        if self.score_guard_enabled and self.score_threshold is None:
            raise ValueError("guards.score_threshold is required when score_guard_enabled")
        return self


class EvalTargets(BaseModel):
    """Required size of the evaluation set (see eval/questions.yaml).

    ``category`` totals include all rows. ``doc_targets`` counts *answerable* rows per
    document; unanswerable rows carry a doc_id too (the document they are asked against)
    but are deliberately excluded so the targets describe the answerable corpus only.
    """

    financebench: int = Field(default=14, ge=0)
    lucky: int = Field(default=14, ge=0)
    bank: int = Field(default=13, ge=0)
    sbp: int = Field(default=9, ge=0)
    unanswerable: int = Field(default=5, ge=0)
    total: int = Field(default=55, ge=1)
    doc_targets: dict[str, int] = Field(
        default_factory=lambda: {
            "lucky_ar_2025": 14,
            "bank_ar_2025": 13,
            "sbp_aar_2025": 9,
            "sec_10k_a": 7,
            "sec_10k_b": 7,
        }
    )

    @model_validator(mode="after")
    def _check_total(self) -> EvalTargets:
        summed = self.financebench + self.lucky + self.bank + self.sbp + self.unanswerable
        if summed != self.total:
            raise ValueError(
                f"eval.targets add up to {summed} but total is {self.total}; fix config.yaml"
            )
        answerable = summed - self.unanswerable
        doc_summed = sum(self.doc_targets.values())
        if doc_summed != answerable:
            raise ValueError(
                f"eval.targets.doc_targets add up to {doc_summed} but there are {answerable} "
                "answerable questions; fix config.yaml"
            )
        return self


class EvalConfig(BaseModel):
    split: str = "all"
    seed: int = 42
    dev_fraction: float = Field(default=0.45, ge=0.0, le=1.0)
    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5])
    results_filename_prefix: str = "run"
    targets: EvalTargets = EvalTargets()

    @model_validator(mode="after")
    def _check_ks(self) -> EvalConfig:
        if self.split not in {"all", "dev", "test"}:
            raise ValueError(f"eval.split must be one of all/dev/test, got {self.split!r}")
        if not self.k_values or any(k <= 0 for k in self.k_values):
            raise ValueError("eval.k_values must be a non-empty list of positive ints")
        return self


class Settings(BaseSettings):
    """Root settings object. Import via :func:`load_settings`."""

    model_config = SettingsConfigDict(
        yaml_file=str(default_config_file()),
        env_prefix="FINRAG_",
        env_nested_delimiter="__",
        extra="ignore",
        frozen=True,
    )

    project: ProjectConfig = ProjectConfig()
    models: ModelConfig = ModelConfig()
    paths: PathsConfig = PathsConfig()
    ingest: IngestConfig = IngestConfig()
    parse: ParseConfig = ParseConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    generation: GenerationConfig = GenerationConfig()
    guards: GuardConfig = GuardConfig()
    eval: EvalConfig = EvalConfig()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )

    # -- path helpers -------------------------------------------------------
    def resolve(self, path: Path | str) -> Path:
        """Resolve a configured path against the project root."""
        candidate = Path(path).expanduser()
        return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)

    @property
    def raw_dir(self) -> Path:
        return self.resolve(self.paths.data_raw)

    @property
    def processed_dir(self) -> Path:
        return self.resolve(self.paths.data_processed)

    @property
    def index_dir(self) -> Path:
        return self.resolve(self.paths.data_index)

    @property
    def chroma_dir(self) -> Path:
        return self.resolve(self.paths.chroma_dir)

    @property
    def bm25_dir(self) -> Path:
        return self.resolve(self.paths.bm25_dir)

    @property
    def manifest_path(self) -> Path:
        return self.resolve(self.paths.manifest)

    @property
    def sources_path(self) -> Path:
        return self.resolve(self.paths.sources)

    @property
    def questions_path(self) -> Path:
        return self.resolve(self.paths.questions)

    @property
    def results_dir(self) -> Path:
        return self.resolve(self.paths.results_dir)

    def ensure_dirs(self) -> None:
        """Create the gitignored working directories (safe to call repeatedly)."""
        for path in (
            self.raw_dir,
            self.processed_dir,
            self.index_dir,
            self.chroma_dir,
            self.bm25_dir,
            self.results_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def fingerprint(self) -> str:
        """Stable hash of the effective config, stored with eval results."""
        payload = self.model_dump_json(exclude_none=False, by_alias=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@lru_cache(maxsize=1)
def load_settings(config_file: Path | str | None = None) -> Settings:
    """Load settings once per process.

    ``config_file`` is honoured by re-pointing ``Settings.model_config['yaml_file']``,
    which keeps ``FINRAG_*`` overrides working for tests.
    """
    if config_file is None:
        return Settings()
    resolved = Path(config_file).expanduser()
    if not resolved.is_absolute():
        resolved = (PROJECT_ROOT / resolved).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"config file not found: {resolved}")
    patched = type(
        "PatchedSettings",
        (Settings,),
        {"model_config": Settings.model_config | {"yaml_file": str(resolved)}},
    )
    return patched()
