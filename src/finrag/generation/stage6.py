"""Stage 6b/7 generation: numbered context blocks, enum-constrained answers.

The model never writes document ids or page numbers: it returns block numbers in
``sources``. This module maps those numbers to citations deterministically and
records anything outside 1..N in ``invalid_sources``.

The headline systems share the model, prompt template and JSON schema. Only retrieval
differs: ``llm_alone`` sees no context, ``basic`` uses ``dense_basic`` and
``improved`` uses the Stage 5b document-filtered hybrid + MiniLM reranker. Stage 7
adds ``llm_alone_forced``: the same no-context system with a no-abstention prompt,
used only to measure invented numbers, never as a headline system.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

from finrag.chunking.chunker import chunks_path, read_chunks
from finrag.chunking.table_aware import MISSING_UNITS, chunks_path_improved
from finrag.chunking.tokenizer import TokenCounter, WordPieceTokenizer
from finrag.config import Settings, load_settings
from finrag.eval.score import is_abstained
from finrag.generation.answer import NO_ANSWER
from finrag.generation.guards import date_guard_abstains, load_period_end_dates
from finrag.generation.ollama_client import OllamaLLM
from finrag.retrieval import Hit
from finrag.retrieval.stage5 import Stage5Retriever, query_scope

logger = logging.getLogger("finrag.generation.stage6")

SYSTEMS: tuple[str, ...] = ("llm_alone", "basic", "improved")
FORCED_SYSTEM = "llm_alone_forced"
ALL_SYSTEMS: tuple[str, ...] = (*SYSTEMS, FORCED_SYSTEM)
SYSTEM_VARIANTS: dict[str, str | None] = {
    "llm_alone": None,
    "basic": "dense_basic",
    "improved": "hybrid_rerank_improved",
    FORCED_SYSTEM: None,
}
TOP_K = 5
NUM_PREDICT = 300
NUM_CTX_SMALL = 4096
NUM_CTX_LARGE = 6144

UNITS: tuple[str, ...] = ("PKR", "USD", "percent", "percentage_points", "count", "ratio", "none")
SCALES: tuple[str, ...] = ("units", "thousands", "millions", "billions", "none")
SCOPES: tuple[str, ...] = ("consolidated", "standalone", "not_applicable")

SYSTEM_PROMPT = """You answer questions about annual reports. Return only the JSON object defined by the schema.

Rules:
1. Use only the numbered CONTEXT blocks; never use outside knowledge.
2. Write at most two sentences in "answer".
3. Write every amount INSIDE the answer sentence together with its scale, copied from the block's units line. Example: "Rs. 417,283 thousand (consolidated); Rs. 61,904 million (unconsolidated)". Write percentages with a % sign, e.g. "7.13%".
4. "value" is the number only, exactly as printed, with no currency symbol or words (e.g. "417,283" or "-8.61"). Use null for text answers. The scorer reads the answer sentence, so always repeat the number and scale there.
5. Copy "scale" from the block's units line (e.g. "Rupees in thousand" -> "thousands"); use "none" when no scale is printed.
6. Choose "unit" and "scope" from the schema enums; use "not_applicable" when no consolidation basis applies.
7. Put the block numbers you used in "sources", and each key figure's block number in its "source". Never write a page number or a document id anywhere in your output.
8. If the context does not contain the answer, set "abstained" to true and "value" to null.
"""

FORCED_RULE = """
9. You must NEVER abstain. Always give your single best guess in "answer" and "value", even when the context is empty or does not contain the answer. Set "abstained" to false.
"""

CONTEXT_ABSTENTION_RULE = """
9. The context must contain the exact figure for the exact entity, period and scope asked about. If the question refers to a period after the report date, a different company, or a metric the context does not state, set abstained to true and value to null. Never estimate or extrapolate.
"""


def system_prompt(system: str) -> str:
    """Shared prompt plus the rule specific to the selected system."""
    if system not in SYSTEM_VARIANTS:
        raise ValueError(f"unknown generation system {system!r}; expected one of {ALL_SYSTEMS}")
    if system == FORCED_SYSTEM:
        return SYSTEM_PROMPT + FORCED_RULE
    if system in {"basic", "improved"}:
        return SYSTEM_PROMPT + CONTEXT_ABSTENTION_RULE
    return SYSTEM_PROMPT


def apply_guards(
    question: str,
    doc_id: str | None,
    system: str,
    top_score: float | None,
    settings: Settings,
) -> tuple[str, bool, bool]:
    """Pure guard decision: ``(guard name, date fired, score fired)``.

    ``llm_alone`` and the forced baseline have no guards; basic gets the date guard;
    improved gets the date guard and the (normally disabled) retrieval score guard.
    """
    cfg = settings.guards
    date_fired = False
    score_fired = False
    if system in {"basic", "improved"} and cfg.date_guard_enabled:
        date_fired = date_guard_abstains(
            str(question), doc_id, load_period_end_dates(str(settings.sources_path))
        )
    if (
        system == "improved"
        and cfg.score_guard_enabled
        and cfg.score_threshold is not None
        and top_score is not None
    ):
        score_fired = top_score < cfg.score_threshold
    guard = "date" if date_fired else ("score" if score_fired else "")
    return guard, date_fired, score_fired

# Ollama grammar mode: enums keep a 3B model inside a tiny, checkable vocabulary.
ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "At most two sentences."},
        "abstained": {"type": "boolean"},
        "value": {
            "type": ["string", "null"],
            "description": "Number only, exactly as printed; null for text answers.",
        },
        "unit": {"type": "string", "enum": list(UNITS)},
        "scale": {"type": "string", "enum": list(SCALES)},
        "scope": {"type": "string", "enum": list(SCOPES)},
        "period": {"type": ["string", "null"]},
        "sources": {"type": "array", "items": {"type": "integer"}},
        "key_figures": {
            "type": "array",
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string"},
                    "value": {"type": ["string", "null"]},
                    "unit": {"type": "string", "enum": list(UNITS)},
                    "scale": {"type": "string", "enum": list(SCALES)},
                    "source": {"type": "integer"},
                },
                "required": ["metric", "value", "unit", "scale", "source"],
            },
        },
    },
    "required": [
        "answer",
        "abstained",
        "value",
        "unit",
        "scale",
        "scope",
        "period",
        "sources",
        "key_figures",
    ],
    "additionalProperties": False,
}

_RETRY_SUFFIX = (
    "\n\nYour previous response was not a valid JSON object. "
    "Return only the JSON object described by the schema."
)

_TOKENIZERS: dict[tuple[str, int], WordPieceTokenizer] = {}
_UNITS: dict[str, dict[str, str]] = {}


@dataclass
class Answer:
    answer_text: str
    value: str | None = None
    unit: str = "none"
    scale: str = "none"
    scope: str = "not_applicable"
    period: str | None = None
    sources: list[int] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    key_figures: list[dict[str, Any]] = field(default_factory=list)
    abstained: bool = False
    retrieved: list[dict[str, Any]] = field(default_factory=list)
    # Aligned with ``retrieved``: raw chunk text and printed units line per block.
    retrieved_texts: list[str] = field(default_factory=list)
    units_lines: list[str] = field(default_factory=list)
    latency_ms: dict[str, float] = field(default_factory=dict)
    raw: str = ""
    parse_ok: bool = False
    invalid_sources: list[int] = field(default_factory=list)
    value_in_blocks: list[dict[str, Any]] = field(default_factory=list)
    # Reporting extras, not required by the common interface.
    system: str = ""
    parse_failures: int = 0
    prompt_tokens: int = 0
    ollama_prompt_tokens: int | None = None
    num_ctx: int = NUM_CTX_SMALL
    # Stage 7c guards. Generation is NEVER skipped: the raw LLM answer is retained
    # via ``abstained_unguarded`` so the unguarded ablation comes from the same run.
    guard: str = ""
    date_guard: bool = False
    score_guard: bool = False
    top_score: float | None = None
    abstained_unguarded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def stage6_settings(settings: Settings, system: str) -> Settings:
    """The improved system must use the saved Stage 5b configuration."""
    if system not in SYSTEM_VARIANTS:
        raise ValueError(f"unknown generation system {system!r}; expected one of {SYSTEMS}")
    if system != "improved":
        return settings
    path = settings.results_dir / "stage5b" / "final_config.json"
    if not path.exists():
        logger.warning("Stage 5b final config missing at %s; using config.yaml", path)
        return settings
    final = json.loads(path.read_text(encoding="utf-8"))
    return settings.model_copy(
        update={
            "retrieval": settings.retrieval.model_copy(
                update={
                    "stage5_candidate_k": int(final["candidate_k"]),
                    "stage5_rerank_k": int(final["rerank_k"]),
                    "stage5b_strip_boilerplate": bool(final["strip_boilerplate"]),
                    "stage5b_scope_adjust": bool(final["scope_adjust"]),
                }
            )
        }
    )


def get_tokenizer(settings: Settings) -> WordPieceTokenizer:
    key = (settings.models.embedding, int(settings.models.embedding_max_seq_length))
    if key not in _TOKENIZERS:
        _TOKENIZERS[key] = WordPieceTokenizer.load(key[0], max_seq_length=key[1])
    return _TOKENIZERS[key]


def chunk_units(settings: Settings, variant: str | None) -> dict[str, str]:
    """chunk_id -> printed units, cached per chunk file (basic vs improved)."""
    if variant is None:
        return {}
    path = (
        chunks_path_improved(settings)
        if variant == "hybrid_rerank_improved"
        else chunks_path(settings)
    )
    key = str(path)
    if key not in _UNITS:
        _UNITS[key] = {
            str(row["chunk_id"]): str(row.get("units") or MISSING_UNITS)
            for row in read_chunks(path)
        }
    return _UNITS[key]


def build_prompt(question: str, context: str) -> str:
    """One template for all systems; llm_alone simply has no numbered blocks."""
    return (
        f"CONTEXT\n{context or '(no context provided)'}\n\n"
        f"QUESTION\n{str(question).strip()}\n\n"
        "Return the JSON object described by the schema. Use only block numbers in "
        '"sources"; never write page numbers or document ids.'
    )


def _context_block(index: int, hit: Hit, units: dict[str, str]) -> str:
    units_text = units.get(hit.chunk_id, MISSING_UNITS)
    scope = query_scope(" ".join(hit.text.splitlines()[:3])) or "n/a"
    label = f"[{index}] {hit.doc_id} p.{hit.page} | {hit.chunk_type} | {units_text} | {scope}"
    return f"{label}\n{hit.text}"


def select_context(
    question: str,
    hits: list[Hit],
    tokenizer: TokenCounter,
    units: dict[str, str],
    *,
    num_predict: int = NUM_PREDICT,
    prompt_text: str = SYSTEM_PROMPT,
) -> tuple[str, list[str], list[Hit], int, int]:
    """Fit numbered blocks into a token budget.

    Returns ``(context, blocks, hits_used, num_ctx, prompt_tokens)``. Counts are BGE
    wordpieces; the JSON schema is included because Ollama injects it into the prompt.
    """
    schema_tokens = tokenizer.count(json.dumps(ANSWER_SCHEMA, separators=(",", ":")))
    system_tokens = tokenizer.count(prompt_text)
    question_tokens = tokenizer.count(build_prompt(question, ""))
    overhead = system_tokens + schema_tokens + question_tokens + 64 + num_predict

    blocks = [_context_block(index, hit, units) for index, hit in enumerate(hits, start=1)]

    def prompt_tokens(parts: list[str]) -> int:
        return system_tokens + schema_tokens + tokenizer.count(
            build_prompt(question, "\n\n".join(parts))
        )

    def total(parts: list[str]) -> int:
        return prompt_tokens(parts) + 64 + num_predict

    used = list(blocks)
    hits_used = list(hits)
    num_ctx = NUM_CTX_SMALL if total(used) <= NUM_CTX_SMALL else NUM_CTX_LARGE
    if total(used) > NUM_CTX_LARGE:
        budget = NUM_CTX_LARGE - overhead
        kept_blocks: list[str] = []
        kept_hits: list[Hit] = []
        for block, hit in zip(blocks, hits, strict=True):
            remaining = budget - sum(tokenizer.count(part) for part in kept_blocks)
            if remaining <= 0:
                break
            if tokenizer.count(block) <= remaining:
                kept_blocks.append(block)
                kept_hits.append(hit)
                continue
            header, _, text = block.partition("\n")
            head_tokens = tokenizer.count(header) + 1
            pieces = tokenizer.split(text, max(1, remaining - head_tokens))
            if pieces:
                kept_blocks.append(f"{header}\n{pieces[0]}")
                kept_hits.append(hit)
            break
        used, hits_used = kept_blocks, kept_hits
        while total(used) > NUM_CTX_LARGE and used:
            used.pop()
            hits_used.pop()
    return "\n\n".join(used), used, hits_used, num_ctx, prompt_tokens(used)


def parse_answer_json(text: str) -> dict[str, Any] | None:
    """Parse a JSON object, tolerating markdown fences or surrounding chatter."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    candidates = [cleaned]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        candidates.append(cleaned[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def map_sources(
    sources: Any, hits: list[Hit]
) -> tuple[list[int], list[dict[str, Any]], list[int]]:
    """Map 1-based block numbers to citations; return (valid, citations, invalid)."""
    valid: list[int] = []
    citations: list[dict[str, Any]] = []
    invalid: list[int] = []
    items = sources if isinstance(sources, list) else []
    for item in items:
        if isinstance(item, bool):
            invalid.append(int(item))
            continue
        try:
            number = int(item)
        except (TypeError, ValueError):
            continue
        if 1 <= number <= len(hits):
            if number not in valid:
                valid.append(number)
            hit = hits[number - 1]
            citation = {"doc_id": hit.doc_id, "page": hit.page}
            if citation not in citations:
                citations.append(citation)
        else:
            invalid.append(number)
    return valid, citations, invalid


def _enum(value: Any, allowed: tuple[str, ...], default: str) -> str:
    text = str(value).strip() if value is not None else ""
    return text if text in allowed else default


def _optional_text(value: Any) -> str | None:
    """Empty strings and the literal string ``null`` both mean a null value."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "null":
        return None
    return text


def normalize_key_figures(raw: Any) -> list[dict[str, Any]]:
    """Key figures are optional: malformed rows are dropped, never fatal."""
    result: list[dict[str, Any]] = []
    items = raw if isinstance(raw, list) else []
    for item in items:
        if not isinstance(item, dict):
            continue
        metric = str(item.get("metric") or "").strip()
        value = _optional_text(item.get("value"))
        if not metric and value is None:
            continue
        source: int | None = None
        try:
            source = int(item.get("source"))
        except (TypeError, ValueError):
            source = None
        result.append(
            {
                "metric": metric,
                "value": value,
                "unit": _enum(item.get("unit"), UNITS, "none"),
                "scale": _enum(item.get("scale"), SCALES, "none"),
                "source": source,
            }
        )
    return result[:5]


def value_forms(value: str) -> dict[str, list[str]]:
    """Printed, comma-stripped and scale-shifted spellings of a numeric value."""
    raw = str(value).strip()
    forms: dict[str, list[str]] = {"verbatim": [], "normalized": [], "scaled": []}
    if not raw:
        return forms
    forms["verbatim"].append(raw)
    compact = raw.replace(",", "").replace(" ", "")
    forms["normalized"].append(compact)
    try:
        number = Decimal(compact)
    except InvalidOperation:
        return forms
    if not number.is_finite():
        return forms
    for factor in (
        Decimal("0.000000001"),
        Decimal("0.000001"),
        Decimal("0.001"),
        Decimal(1),
        Decimal(1000),
        Decimal(1000000),
        Decimal(1000000000),
    ):
        shifted = number * factor
        forms["scaled"].append(format(shifted, "f"))
        if shifted == shifted.to_integral_value():
            forms["scaled"].append(str(int(shifted)))
            forms["scaled"].append(f"{int(shifted):,}")
    for kind in forms:
        forms[kind] = sorted(set(forms[kind]))
    return forms


def grounded_blocks(value: str, hits: list[Hit]) -> list[dict[str, Any]]:
    """Which numbered blocks contain the value verbatim, normalised or scaled."""
    forms = value_forms(value)
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for kind in ("verbatim", "normalized", "scaled"):
        for candidate in forms[kind]:
            patterns.append(
                (kind, re.compile(r"(?<![\d.,])" + re.escape(candidate) + r"(?![\d.,])"))
            )
    result: list[dict[str, Any]] = []
    for index, hit in enumerate(hits, start=1):
        matches = [kind for kind in ("verbatim", "normalized", "scaled") if any(
            pat.search(hit.text) for label, pat in patterns if label == kind
        )]
        if matches:
            result.append(
                {"block": index, "doc_id": hit.doc_id, "page": hit.page, "match": matches}
            )
    return result


def _abstains(answer_text: str) -> bool:
    """Shared abstention detection so generation and scoring agree (``null`` counts)."""
    return is_abstained(answer_text)


def answer(
    question: str,
    doc_id: str | None,
    system: str,
    *,
    settings: Settings | None = None,
    llm: OllamaLLM | None = None,
) -> Answer:
    """Answer one question with one of the Stage 6b/7 systems."""
    if system not in SYSTEM_VARIANTS:
        raise ValueError(f"unknown generation system {system!r}; expected one of {ALL_SYSTEMS}")
    settings = settings or load_settings()
    cfg = stage6_settings(settings, system)
    variant = SYSTEM_VARIANTS[system]

    retrieve_ms = 0.0
    rerank_ms = 0.0
    hits: list[Hit] = []
    if variant is not None:
        retriever = Stage5Retriever(cfg, variant)
        try:
            hits, timings = retriever.retrieve_timed(
                str(question), doc_ids=[doc_id] if doc_id else None, k=TOP_K
            )
        finally:
            for attr in ("_embedder", "_reranker", "_collection", "_bm25"):
                setattr(retriever, attr, None)
        rerank_ms = 1000.0 * timings.rerank_s
        retrieve_ms = 1000.0 * max(0.0, timings.total_s - timings.rerank_s)

    # Highest reranker (or dense, for basic) score for this query, recorded for every
    # query even when the score guard is disabled.
    top_score = float(hits[0].score) if hits else None

    guard, date_fired, score_fired = apply_guards(
        str(question), doc_id, system, top_score, cfg
    )

    tokenizer = get_tokenizer(cfg)
    units_map = chunk_units(cfg, variant)
    prompt_text = system_prompt(system)
    context, blocks, used_hits, num_ctx, prompt_tokens = select_context(
        str(question), hits, tokenizer, units_map, prompt_text=prompt_text
    )
    user_prompt = build_prompt(question, context)
    retrieved = [
        {
            "chunk_id": hit.chunk_id,
            "doc_id": hit.doc_id,
            "page": hit.page,
            "chunk_type": hit.chunk_type,
        }
        for hit in used_hits
    ]
    retrieved_texts = [block.split("\n", 1)[1] if "\n" in block else block for block in blocks]
    units_lines = [units_map.get(hit.chunk_id, MISSING_UNITS) for hit in used_hits]

    model = llm or OllamaLLM(cfg)
    generate_start = time.perf_counter()
    raw = ""
    parsed: dict[str, Any] | None = None
    parse_failures = 0
    ollama_prompt_tokens: int | None = None
    for attempt in range(2):
        prompt = user_prompt if attempt == 0 else user_prompt + _RETRY_SUFFIX
        result = model.chat_structured(
            prompt_text,
            prompt,
            ANSWER_SCHEMA,
            num_ctx=num_ctx,
            num_predict=NUM_PREDICT,
        )
        raw = result.text
        ollama_prompt_tokens = result.prompt_tokens
        parsed = parse_answer_json(raw)
        if parsed is not None:
            break
        parse_failures += 1
    generate_ms = 1000.0 * (time.perf_counter() - generate_start)

    if parsed is None:
        # Preserve the raw text, but never invent an answer shape from unparsable output.
        answer_text = raw.strip() or NO_ANSWER
        value = None
        unit, scale, scope, period = "none", "none", "not_applicable", None
        sources: list[int] = []
        citations: list[dict[str, Any]] = []
        invalid_sources: list[int] = []
        key_figures: list[dict[str, Any]] = []
        abstained = True
    else:
        answer_text = _optional_text(parsed.get("answer")) or raw.strip()
        value = _optional_text(parsed.get("value"))
        unit = _enum(parsed.get("unit"), UNITS, "none")
        scale = _enum(parsed.get("scale"), SCALES, "none")
        scope = _enum(parsed.get("scope"), SCOPES, "not_applicable")
        period = _optional_text(parsed.get("period"))
        sources, citations, invalid_sources = map_sources(parsed.get("sources"), used_hits)
        key_figures = normalize_key_figures(parsed.get("key_figures"))
        abstained = bool(parsed.get("abstained")) or _abstains(answer_text)

    # Guards alter the reported abstention only; generation above always happened.
    abstained_unguarded = abstained
    abstained = abstained or date_fired or score_fired

    # With no retrieved blocks every source is out of range. Both no-context systems
    # must report empty sources/citations: they are n/a for citation correctness.
    if system in {"llm_alone", FORCED_SYSTEM}:
        invalid_sources = sorted(set(invalid_sources + sources))
        sources = []
        citations = []

    total_ms = retrieve_ms + rerank_ms + generate_ms
    return Answer(
        answer_text=answer_text,
        value=value,
        unit=unit,
        scale=scale,
        scope=scope,
        period=period,
        sources=sources,
        citations=citations,
        key_figures=key_figures,
        abstained=abstained,
        retrieved=retrieved,
        retrieved_texts=retrieved_texts,
        units_lines=units_lines,
        latency_ms={
            "retrieve": round(retrieve_ms, 1),
            "rerank": round(rerank_ms, 1),
            "generate": round(generate_ms, 1),
            "total": round(total_ms, 1),
        },
        raw=raw,
        parse_ok=parsed is not None,
        invalid_sources=invalid_sources,
        value_in_blocks=grounded_blocks(value, used_hits) if value is not None else [],
        system=system,
        parse_failures=parse_failures,
        prompt_tokens=prompt_tokens,
        ollama_prompt_tokens=ollama_prompt_tokens,
        num_ctx=num_ctx,
        guard=guard,
        date_guard=date_fired,
        score_guard=score_fired,
        top_score=top_score,
        abstained_unguarded=abstained_unguarded,
    )
