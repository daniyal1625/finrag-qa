"""Grounded answering: context assembly, prompt building, citation-carrying answers."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field

from finrag.config import Settings
from finrag.generation.ollama_client import LLMUnavailable, OllamaLLM
from finrag.retrieval import Hit

logger = logging.getLogger("finrag.answer")

SYSTEM_PROMPT = """You answer questions about annual reports using ONLY the provided context.

Rules:
1. Every factual claim must come from the context. Never use outside knowledge.
2. Cite the source of each claim as [doc_id, p. PAGE] using the labels given to you.
3. If the context does not contain the answer, say exactly:
   "The provided documents do not contain enough information to answer this."
4. Quote figures exactly as printed, with their units and period (e.g. "Rs. 1,234 million").
5. Be concise: at most 4 sentences or a short bullet list.
"""

NO_ANSWER = "The provided documents do not contain enough information to answer this."


@dataclass
class AnswerResult:
    question: str
    answer: str
    citations: list[dict] = field(default_factory=list)
    contexts: list[dict] = field(default_factory=list)
    mode: str = "llm"  # llm | extractive
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def doc_titles(settings: Settings) -> dict[str, str]:
    """doc_id -> human title, for citations. Falls back to the id if unavailable."""
    try:
        from finrag.ingest.sources import load_manifest

        manifest = load_manifest(settings.sources_path)
        return {source.id: source.title for source in manifest.documents}
    except FileNotFoundError:
        return {}


def format_context(
    hits: list[Hit], max_chars: int, titles: dict[str, str] | None = None
) -> tuple[str, list[dict]]:
    """Render hits as numbered context blocks, truncated on chunk boundaries."""
    titles = titles or {}
    blocks: list[str] = []
    used: list[dict] = []
    total = 0
    for index, hit in enumerate(hits, start=1):
        header = (
            f"[{index}] doc_id={hit.doc_id} p.{hit.page} | {titles.get(hit.doc_id, hit.doc_id)}"
        )
        block = f"{header}\n{hit.text.strip()}"
        if total + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        total += len(block)
        used.append(
            {
                "n": index,
                "chunk_id": hit.chunk_id,
                "doc_id": hit.doc_id,
                "page": hit.page,
                "title": titles.get(hit.doc_id, hit.doc_id),
                "citation": hit.citation(titles.get(hit.doc_id)),
                "score": round(hit.score, 6),
            }
        )
    return "\n\n".join(blocks), used


def build_prompt(question: str, context: str) -> str:
    return (
        f"CONTEXT\n{context}\n\n"
        f"QUESTION\n{question.strip()}\n\n"
        "ANSWER (cite each claim as [doc_id, p. PAGE]):"
    )


def extractive_answer(hits: list[Hit], *, max_sentences: int = 3) -> str:
    """Deterministic fallback: quote the opening sentences of the best chunks."""
    from finrag.chunking.chunker import split_sentences

    if not hits:
        return NO_ANSWER
    sentences: list[str] = []
    for hit in hits:
        for sentence in split_sentences(hit.text):
            cleaned = " ".join(sentence.split())
            if len(cleaned) < 40:
                continue
            sentences.append(f"{cleaned} [{hit.doc_id}, p. {hit.page}]")
            if len(sentences) >= max_sentences:
                return " ".join(sentences)
    return " ".join(sentences) if sentences else NO_ANSWER


def answer_question(
    question: str,
    retriever,
    settings: Settings,
    *,
    top_k: int | None = None,
    llm: OllamaLLM | None = None,
    hits: list[Hit] | None = None,
) -> AnswerResult:
    """Retrieve, then generate. Falls back to quoting sources if Ollama is down.

    Pass ``hits`` to reuse an existing retrieval (eval does this to avoid embedding twice).
    """
    k = top_k or settings.generation.top_k
    warnings: list[str] = []

    start = time.perf_counter()
    hits = retriever.search(question, top_k=k) if hits is None else list(hits)[:k]
    retrieve_s = time.perf_counter() - start
    if not hits:
        return AnswerResult(
            question=question,
            answer=NO_ANSWER,
            mode="no-retrieval",
            timings={"retrieve_s": round(retrieve_s, 4)},
            warnings=["retrieval returned no chunks; is the index built?"],
        )

    titles = doc_titles(settings)
    context, used = format_context(hits, settings.generation.max_context_chars, titles)
    generation_s = 0.0
    mode = "llm"
    answer = ""

    try:
        model = llm or OllamaLLM(settings)
        result = model.chat(SYSTEM_PROMPT, build_prompt(question, context))
        answer = result.text or NO_ANSWER
        generation_s = result.total_seconds or 0.0
    except LLMUnavailable as exc:
        warnings.append(str(exc))
        if not settings.generation.allow_extractive_fallback:
            raise
        mode = "extractive"
        answer = extractive_answer(hits)

    if NO_ANSWER.lower() in answer.lower() and mode == "llm":
        warnings.append("model reported insufficient context; no_answer=true")

    return AnswerResult(
        question=question,
        answer=answer.strip(),
        citations=used,
        contexts=used,
        mode=mode,
        timings={
            "retrieve_s": round(retrieve_s, 4),
            "generate_s": round(generation_s, 4),
            "total_s": round(retrieve_s + generation_s, 4),
        },
        warnings=warnings,
    )
