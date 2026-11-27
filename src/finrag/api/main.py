"""FastAPI service for document-scoped answering over the local corpus."""

from __future__ import annotations

import json
import logging
import traceback
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import pymupdf
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from finrag.api.key_figures import table_rows_from_chunk
from finrag.chunking.chunker import chunks_path, read_chunks
from finrag.chunking.table_aware import MISSING_UNITS, chunks_path_improved
from finrag.config import Settings, load_settings
from finrag.generation.answer import NO_ANSWER
from finrag.generation.ollama_client import OllamaLLM
from finrag.generation.stage6 import Answer, answer, apply_guards
from finrag.ingest.parse import pages_path
from finrag.ingest.sources import SourceManifest, load_manifest
from finrag.logging_utils import configure_logging
from finrag.retrieval.stage5 import query_scope

logger = logging.getLogger("finrag.api")

SYSTEMS = ("llm_alone", "basic", "improved")
ASK_SYSTEM = Literal["llm_alone", "basic", "improved"]
COMPARE_SYSTEMS = ("llm_alone", "basic", "improved")
DATE_REASON = "The question asks about a period after the document's reporting period."
PAGE_DPI = 110
SNIPPET_CHARS = 200
# Display-only names. data/sources.yaml stays authoritative for all pipeline work.
FRIENDLY_TITLES = {
    "sec_10k_a": "AMD Form 10-K FY2022",
    "sec_10k_b": "American Express Form 10-K FY2022",
}


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    doc_id: str = Field(min_length=1, max_length=200)
    system: ASK_SYSTEM = "improved"


class CompareRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    doc_id: str = Field(min_length=1, max_length=200)


class DocumentInfo(BaseModel):
    doc_id: str
    title: str
    company: str
    period: str
    pages: int
    available: bool


class EnrichedCitation(BaseModel):
    n: int
    chunk_id: str | None = None
    doc_id: str
    page: int
    snippet: str
    units: str
    scope: str
    section: str | None = None


class RetrievedPage(BaseModel):
    n: int
    chunk_id: str | None = None
    doc_id: str
    page: int
    snippet: str
    units: str
    scope: str


class AskResponse(BaseModel):
    question: str
    doc_id: str
    system: str
    answer: dict[str, Any]
    citations: list[EnrichedCitation]
    retrieved_pages: list[RetrievedPage]
    key_figures: list[dict[str, Any]]
    abstained: bool
    guard: Literal["date", "none"]
    guard_reason: str
    latency_ms: dict[str, float]
    model: str
    value_found_in_retrieved_text: Literal["yes", "no", "n.a."]


class CompareResult(BaseModel):
    system: ASK_SYSTEM
    result: AskResponse


class CompareResponse(BaseModel):
    question: str
    doc_id: str
    systems: list[ASK_SYSTEM]
    results: list[CompareResult]


@dataclass
class AppState:
    settings: Settings
    llm: Any | None = None
    _manifest: SourceManifest | None = None
    _documents: list[dict[str, Any]] | None = None
    _chunk_cache: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)

    def manifest(self) -> SourceManifest:
        if self._manifest is None:
            self._manifest = load_manifest(self.settings.sources_path)
        return self._manifest

    def documents(self) -> list[dict[str, Any]]:
        if self._documents is not None:
            return self._documents
        docs: list[dict[str, Any]] = []
        for source in sorted(self.manifest().documents, key=lambda item: item.id):
            path = pages_path(self.settings, source.id)
            pages = 0
            if path.exists():
                with path.open("r", encoding="utf-8") as handle:
                    pages = sum(1 for line in handle if line.strip())
            docs.append(
                {
                    "doc_id": source.id,
                    "title": FRIENDLY_TITLES.get(source.id, source.title),
                    "company": source.company,
                    "period": source.period,
                    "pages": pages,
                    "available": (self.settings.raw_dir / source.filename).is_file(),
                }
            )
        self._documents = docs
        return docs

    def chunk_meta(self, system: str) -> dict[str, dict[str, Any]]:
        path = chunks_path_improved(self.settings) if system == "improved" else chunks_path(self.settings)
        key = str(path)
        if key not in self._chunk_cache:
            rows = read_chunks(path) if path.exists() else []
            self._chunk_cache[key] = {
                str(row["chunk_id"]): {
                    "chunk_id": str(row["chunk_id"]),
                    "doc_id": str(row.get("doc_id") or ""),
                    "page": int(row.get("page") or 0),
                    "chunk_type": str(row.get("chunk_type") or "text"),
                    "units": str(row.get("units") or MISSING_UNITS),
                    "scope": str(row.get("scope") or ""),
                    "section": str(row.get("section") or ""),
                    "text": str(row.get("text") or row.get("search_text") or ""),
                }
                for row in rows
                if row.get("chunk_id")
            }
        return self._chunk_cache[key]


def _require_known_doc(state: AppState, doc_id: str) -> None:
    try:
        state.manifest().get(doc_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _retrieved_record(answer: Answer, block: int | None) -> dict[str, Any]:
    if block is None or not 1 <= block <= len(answer.retrieved):
        return {}
    record = answer.retrieved[block - 1]
    return record if isinstance(record, dict) else {}


def _block_info(
    answer: Answer,
    state: AppState,
    system: str,
    block: int | None,
    *,
    fallback: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve one numbered block to its printed metadata, without guessing values."""
    record = _retrieved_record(answer, block)
    fallback = fallback or {}
    chunk_id = str(record.get("chunk_id") or fallback.get("chunk_id") or "") or None
    meta = state.chunk_meta(system).get(chunk_id, {}) if chunk_id else {}

    index = block - 1 if block is not None else -1
    retrieved_texts = answer.retrieved_texts or []
    text = str(meta.get("text") or "")
    if not text and 0 <= index < len(retrieved_texts):
        text = str(retrieved_texts[index])

    units_lines = answer.units_lines or []
    units = str(meta.get("units") or "")
    if not units and 0 <= index < len(units_lines):
        units = str(units_lines[index])
    units = units.strip() or MISSING_UNITS

    scope = str(meta.get("scope") or "").strip()
    if not scope or scope.lower() in {"unknown", "n/a"}:
        scope = query_scope(" ".join(text.splitlines()[:3])) or "n/a"

    doc_id = str(record.get("doc_id") or meta.get("doc_id") or fallback.get("doc_id") or "")
    raw_page = record.get("page", meta.get("page", fallback.get("page")))
    try:
        page = int(raw_page)
    except (TypeError, ValueError):
        page = 0

    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "page": page,
        "text": text,
        "units": units,
        "scope": scope,
        "section": str(meta.get("section") or "") or None,
    }


def _enriched_citations(answer: Answer, state: AppState, system: str) -> list[EnrichedCitation]:
    citations: list[EnrichedCitation] = []
    blocks: list[int | None] = []
    for value in answer.sources:
        try:
            block = int(value)
        except (TypeError, ValueError):
            continue
        if 1 <= block <= len(answer.retrieved) and block not in blocks:
            blocks.append(block)
    if not blocks:
        blocks = [None] * len(answer.citations)

    for position, block in enumerate(blocks):
        fallback = answer.citations[position] if position < len(answer.citations) else None
        info = _block_info(answer, state, system, block, fallback=fallback)
        if not info["doc_id"] or not info["page"]:
            continue
        citations.append(
            EnrichedCitation(
                n=0 if block is None else block,
                chunk_id=info["chunk_id"],
                doc_id=info["doc_id"],
                page=info["page"],
                snippet=" ".join(info["text"].split())[:SNIPPET_CHARS],
                units=info["units"],
                scope=info["scope"],
                section=info["section"],
            )
        )
    return citations


def _key_figures(answer: Answer, state: AppState, system: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in answer.key_figures:
        if not isinstance(item, dict):
            continue
        try:
            block = int(item.get("source"))
        except (TypeError, ValueError):
            block = None
        info = _block_info(answer, state, system, block)
        rows.append(
            {
                "metric": str(item.get("metric") or ""),
                "value": item.get("value"),
                "unit": item.get("unit", "none"),
                "scale": item.get("scale", "none"),
                "source": block,
                "doc_id": info["doc_id"],
                "page": info["page"],
                "units": info["units"],
                "scope": info["scope"],
                "origin": "model",
            }
        )
    if rows:
        return rows[:5]

    for block, record in enumerate(answer.retrieved, start=1):
        if str(record.get("chunk_type") or "").lower() != "table":
            continue
        info = _block_info(answer, state, system, block)
        if not info["text"]:
            continue
        table_rows = table_rows_from_chunk(
            text=info["text"],
            page=info["page"],
            units=info["units"],
            scope=info["scope"],
            source=block,
        )
        if table_rows:
            return table_rows[:5]
    return []


def _date_guard_answer(system: str) -> Answer:
    return Answer(
        answer_text=NO_ANSWER,
        abstained=True,
        system=system,
        guard="date",
        date_guard=True,
        latency_ms={"retrieve": 0.0, "rerank": 0.0, "generate": 0.0, "total": 0.0},
    )


def _retrieved_pages(answer: Answer, state: AppState, system: str) -> list[RetrievedPage]:
    """All numbered blocks shown to the model, for display after an abstention."""
    pages: list[RetrievedPage] = []
    seen: set[tuple[str, int, str | None]] = set()
    for block, record in enumerate(answer.retrieved, start=1):
        info = _block_info(answer, state, system, block)
        doc_id = str(info["doc_id"] or record.get("doc_id") or "")
        page = int(info["page"] or 0)
        if not doc_id or not page:
            continue
        chunk_id = info["chunk_id"]
        key = (doc_id, page, chunk_id)
        if key in seen:
            continue
        seen.add(key)
        pages.append(
            RetrievedPage(
                n=block,
                chunk_id=chunk_id,
                doc_id=doc_id,
                page=page,
                snippet=" ".join(info["text"].split())[:SNIPPET_CHARS],
                units=info["units"],
                scope=info["scope"],
            )
        )
    return pages


def _value_found(answer: Answer, system: str) -> Literal["yes", "no", "n.a."]:
    if system == "llm_alone" or answer.value is None:
        return "n.a."
    return "yes" if answer.value_in_blocks else "no"


def _ask_payload(
    state: AppState, question: str, doc_id: str, system: ASK_SYSTEM
) -> AskResponse:
    """One system's answer; shared by /ask and all three compare systems."""
    guard, date_fired, _ = apply_guards(question, doc_id, system, None, state.settings)
    if date_fired:
        result = _date_guard_answer(system)
        guard_name = "date"
    else:
        result = answer(
            question,
            doc_id,
            system,
            settings=state.settings,
            llm=state.llm,
        )
        guard_name = "date" if result.date_guard or result.guard == "date" else "none"

    citations = [] if date_fired else _enriched_citations(result, state, system)
    pages = [] if date_fired else _retrieved_pages(result, state, system)
    figures = [] if date_fired else _key_figures(result, state, system)
    logger.info(
        "answer doc_id=%s system=%s guard=%s latency_ms=%s",
        doc_id,
        system,
        guard or "none",
        result.latency_ms,
    )
    return AskResponse(
        question=question,
        doc_id=doc_id,
        system=system,
        answer=result.to_dict(),
        citations=citations,
        retrieved_pages=pages,
        key_figures=figures,
        abstained=bool(result.abstained),
        guard=guard_name,
        guard_reason=DATE_REASON if guard_name == "date" else "",
        latency_ms=result.latency_ms,
        model=state.settings.models.llm,
        value_found_in_retrieved_text=_value_found(result, system),
    )


def _iter_compare(state: AppState, question: str, doc_id: str):
    """Yield progress then the complete payload for each system, in fixed order."""
    for system in COMPARE_SYSTEMS:
        yield {
            "event": "progress",
            "system": system,
            "message": f"Running {system} ({COMPARE_SYSTEMS.index(system) + 1}/3)...",
        }
        payload = _ask_payload(state, question, doc_id, system)
        yield {
            "event": "result",
            "system": system,
            "message": f"{system} finished.",
            "payload": payload.model_dump(mode="json"),
        }
    yield {"event": "done", "message": "Compare complete."}


def _sse(event: dict[str, Any]) -> str:
    return "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"


def create_app(settings: Settings | None = None, *, llm: Any | None = None) -> FastAPI:
    resolved = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(resolved.project.log_level)
        app.state.finrag = AppState(settings=resolved, llm=llm)
        logger.info("finrag API starting (config %s)", resolved.fingerprint())
        yield
        app.state.finrag = None

    app = FastAPI(
        title="finrag-qa",
        version="0.1.0",
        description="Local CPU-only document-scoped answering over public annual reports.",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        state: AppState = app.state.finrag
        ok, reason = OllamaLLM(state.settings).available()
        return {
            "status": "ok",
            "config_fingerprint": state.settings.fingerprint(),
            "embedding_model": state.settings.models.embedding,
            "llm_model": state.settings.models.llm,
            "llm_available": ok,
            "llm_reason": reason,
            "retriever_loaded": False,
        }

    @app.get("/documents", response_model=list[DocumentInfo])
    def documents() -> list[dict[str, Any]]:
        state: AppState = app.state.finrag
        return state.documents()

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        state: AppState = app.state.finrag
        _require_known_doc(state, request.doc_id)
        return _ask_payload(state, request.question, request.doc_id, request.system)

    @app.post("/compare", response_model=CompareResponse)
    def compare(request: CompareRequest) -> CompareResponse:
        state: AppState = app.state.finrag
        _require_known_doc(state, request.doc_id)
        results: list[CompareResult] = []
        for event in _iter_compare(state, request.question, request.doc_id):
            if event["event"] == "result":
                results.append(
                    CompareResult(
                        system=event["system"],
                        result=AskResponse.model_validate(event["payload"]),
                    )
                )
        return CompareResponse(
            question=request.question,
            doc_id=request.doc_id,
            systems=list(COMPARE_SYSTEMS),
            results=results,
        )

    @app.post("/compare/stream")
    def compare_stream(request: CompareRequest) -> StreamingResponse:
        state: AppState = app.state.finrag
        _require_known_doc(state, request.doc_id)

        def events():
            try:
                for event in _iter_compare(state, request.question, request.doc_id):
                    yield _sse(event)
            except Exception:
                logger.exception("compare failed")
                yield _sse({"event": "error", "message": traceback.format_exc()})

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/page/{doc_id}/{n}")
    def page_preview(doc_id: str, n: int) -> Response:
        state: AppState = app.state.finrag
        source = None
        try:
            source = state.manifest().get(doc_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if n < 1:
            raise HTTPException(status_code=404, detail="page numbers start at 1")

        pdf_path = state.settings.raw_dir / source.filename
        if not pdf_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=(
                    f"PDF not found locally at {pdf_path}. Run `make download` to fetch "
                    "the public corpus before opening page previews."
                ),
            )
        try:
            with pymupdf.open(pdf_path) as document:
                if n > document.page_count:
                    raise HTTPException(
                        status_code=404,
                        detail=f"page {n} is out of range; {doc_id} has {document.page_count} pages",
                    )
                pixmap = document[n - 1].get_pixmap(dpi=PAGE_DPI)
                png = pixmap.tobytes("png")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"failed to render page {n} of {pdf_path}: {type(exc).__name__}: {exc}",
            ) from exc
        return Response(content=png, media_type="image/png")

    return app


app = create_app()


def main() -> int:
    import uvicorn

    settings = load_settings()
    uvicorn.run(
        "finrag.api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level=settings.project.log_level.lower(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
