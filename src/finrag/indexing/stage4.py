"""Stage 4: build both Chroma collections and both BM25 pickles with one BGE model.

This module only BUILDS indexes; it does not change any retrieval class. It writes:

  data/index/chroma/                  collections ``basic`` and ``improved``
  data/index/bm25_basic.pkl
  data/index/bm25_improved.pkl
  data/index/embedding_cache/<sha256>.npy   resumable hash-keyed vector cache
  data/index/dense.meta.json          kept in sync so DenseRetriever keeps ``basic``
  data/index/stage4.timing.json

Everything is resumable: existing chunk ids in Chroma and cached vectors are reused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from finrag.chunking.chunker import chunks_path, read_chunks
from finrag.chunking.table_aware import chunks_path_improved
from finrag.config import Settings, load_settings
from finrag.logging_utils import configure_logging, timed
from finrag.retrieval.bm25 import K1, B
from finrag.retrieval.scoring import tokenize

logger = logging.getLogger("finrag.indexing.stage4")

OLD_COLLECTION = "finrag_chunks"
BASIC = "basic"
IMPROVED = "improved"


# -- pure helpers -----------------------------------------------------------
def embedding_cache_dir(settings: Settings) -> Path:
    return settings.index_dir / "embedding_cache"


def text_hash(model_name: str, text: str) -> str:
    return hashlib.sha256(f"{model_name}\0{text}".encode()).hexdigest()


def basic_embedding_text(chunk: dict) -> str:
    """Same passage text DenseRetriever has always stored for basic chunks."""
    return f"{chunk['doc_id']} (page {chunk['page']}): {chunk['text']}"


def improved_embedding_text(chunk: dict) -> str:
    """Improved chunks carry a normalised, header-prefixed search text."""
    return str(chunk["search_text"])


def improved_bm25_text(chunk: dict) -> str:
    return str(chunk["search_text"])


def basic_bm25_text(chunk: dict) -> str:
    return str(chunk["text"])


def basic_metadata(chunk: dict) -> dict:
    return {
        "doc_id": str(chunk["doc_id"]),
        "page": int(chunk["page"]),
        "n_tokens": int(chunk.get("n_tokens", 0)),
    }


def improved_metadata(chunk: dict) -> dict:
    return {
        "doc_id": str(chunk["doc_id"]),
        "page": int(chunk["page"]),
        "n_tokens": int(chunk.get("n_tokens", 0)),
        "chunk_type": str(chunk["chunk_type"]),
        "units": str(chunk["units"]),
        "scope": str(chunk["scope"]),
        "section": str(chunk["section"]),
    }


def batched(items: list[dict], size: int) -> Iterable[list[dict]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def read_chunks_if_exists(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (run the matching chunk stage first)")
    return read_chunks(path)


# -- Chroma -----------------------------------------------------------------
def build_chroma(
    settings: Settings,
    chunks: list[dict],
    collection_name: str,
    *,
    embedder: Any,
    text_fn: Callable[[dict], str],
    metadata_fn: Callable[[dict], dict],
    force: bool = False,
) -> dict:
    """Embed missing chunks into a Chroma collection using the hash cache."""
    import chromadb
    import numpy as np

    with timed(f"build Chroma '{collection_name}' ({len(chunks)} chunks)", logger) as t:
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        if force and collection_name in {col.name for col in client.list_collections()}:
            client.delete_collection(collection_name)
        collection = client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )
        existing = set(collection.get(include=[])["ids"]) if collection.count() else set()
        pending = [chunk for chunk in chunks if str(chunk["chunk_id"]) not in existing]

        cache_dir = embedding_cache_dir(settings)
        cache_dir.mkdir(parents=True, exist_ok=True)
        batch_size = int(settings.retrieval.embedding_batch_size)
        model_name = settings.models.embedding
        embedded = 0
        from_cache = 0

        for batch in batched(pending, batch_size):
            texts = [text_fn(chunk) for chunk in batch]
            hashes = [text_hash(model_name, text) for text in texts]
            vectors: list[Any] = [None] * len(batch)
            missing: list[int] = []
            for index, digest in enumerate(hashes):
                cached = cache_dir / f"{digest}.npy"
                if cached.exists():
                    vectors[index] = np.load(cached)
                    from_cache += 1
                else:
                    missing.append(index)

            if missing:
                fresh = embedder.encode(
                    [texts[index] for index in missing],
                    batch_size=batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )
                for row, index in enumerate(missing):
                    vector = np.asarray(fresh[row], dtype="float32")
                    vectors[index] = vector
                    np.save(cache_dir / f"{hashes[index]}.npy", vector)

            collection.upsert(
                ids=[str(chunk["chunk_id"]) for chunk in batch],
                embeddings=np.asarray(vectors, dtype="float32").tolist(),
                documents=[str(chunk["text"]) for chunk in batch],
                metadatas=[metadata_fn(chunk) for chunk in batch],
            )
            embedded += len(batch)

    result = {
        "collection": collection_name,
        "n_chunks": len(chunks),
        "stored": collection.count(),
        "embedded": embedded,
        "from_cache": from_cache,
        "seconds": round(t.get("seconds", 0.0), 3),
    }
    logger.info(
        "%s: stored=%d embedded=%d cache_hits=%d in %.2fs",
        collection_name,
        result["stored"],
        embedded,
        from_cache,
        result["seconds"],
    )
    return result


def smoke_query(
    settings: Settings, embedder: Any, collection_name: str, query: str
) -> dict:
    """Verify a collection answers a BGE query with its retrieval instruction."""
    import chromadb

    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    collection = client.get_collection(collection_name)
    instruction = settings.models.embedding_query_instruction
    vector = embedder.encode(
        [f"{instruction}{query}"],
        batch_size=1,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]
    result = collection.query(
        query_embeddings=[vector.tolist()], n_results=3, include=["documents", "metadatas"]
    )
    hits = len(result.get("ids", [[]])[0])
    if not hits:
        raise RuntimeError(f"smoke query against '{collection_name}' returned no hits")
    return {"collection": collection_name, "query": query, "hits": hits}


def verify_and_prune(settings: Settings, n_basic: int) -> dict:
    """Verify the rebuilt basic collection, then delete the legacy collection."""
    import chromadb

    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    names = {col.name for col in client.list_collections()}
    if BASIC not in names:
        raise RuntimeError(f"collection '{BASIC}' is missing; refusing to delete '{OLD_COLLECTION}'")

    collection = client.get_collection(BASIC)
    if collection.count() != n_basic:
        raise RuntimeError(
            f"basic collection holds {collection.count()} chunks, expected {n_basic}; "
            f"refusing to delete '{OLD_COLLECTION}'"
        )
    sample = collection.get(limit=3, include=["documents", "metadatas"])
    if not sample.get("ids") or any(not text for text in sample.get("documents", [])):
        raise RuntimeError("basic collection sample is empty; refusing to delete legacy collection")

    deleted: list[str] = []
    if OLD_COLLECTION in names:
        client.delete_collection(OLD_COLLECTION)
        deleted.append(OLD_COLLECTION)

    after = sorted(col.name for col in client.list_collections())
    info = {
        "basic_count": collection.count(),
        "deleted": deleted,
        "collections_after": after,
    }
    logger.info("verified basic (%d chunks); deleted %s", info["basic_count"], deleted or "nothing")
    return info


# -- BM25 -------------------------------------------------------------------
def build_bm25(
    settings: Settings,
    chunks: list[dict],
    name: str,
    *,
    text_fn: Callable[[dict], str],
) -> dict:
    """Pickle a BM25 index plus the rows needed to render hits."""
    from rank_bm25 import BM25Okapi

    with timed(f"build BM25 '{name}' ({len(chunks)} chunks)", logger) as t:
        tokenized = [tokenize(text_fn(chunk)) for chunk in chunks]
        index = BM25Okapi(tokenized, k1=K1, b=B)
        keep = (
            "chunk_id",
            "doc_id",
            "page",
            "text",
            "n_tokens",
            "search_text",
            "chunk_type",
            "units",
            "scope",
            "section",
        )
        rows = [{key: chunk[key] for key in keep if key in chunk} for chunk in chunks]
        payload = {
            "index": index,
            "chunks": rows,
            "k1": K1,
            "b": B,
            "tokenizer": "finrag.retrieval.scoring.tokenize",
            "tokenizer_note": "lowercase, numbers and decimal points kept",
            "embedding_model": settings.models.embedding,
        }
        path = settings.index_dir / f"bm25_{name}.pkl"
        tmp = path.with_suffix(".pkl.tmp")
        with tmp.open("wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)

    result = {
        "name": name,
        "path": str(path),
        "n_chunks": len(chunks),
        "seconds": round(t.get("seconds", 0.0), 3),
    }
    logger.info("BM25 %s saved to %s in %.2fs", name, path, result["seconds"])
    return result


def write_dense_meta(settings: Settings, n_chunks: int, embedded: int) -> Path:
    """Keep DenseRetriever's model check happy after the BGE rebuild."""
    path = settings.index_dir / "dense.meta.json"
    path.write_text(
        json.dumps(
            {
                "collection": BASIC,
                "embedding_model": settings.models.embedding,
                "device": settings.models.device,
                "n_chunks": n_chunks,
                "embedded_this_run": embedded,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


# -- orchestration ----------------------------------------------------------
def build_all(settings: Settings, *, force: bool = False) -> dict:
    """Build both systems with one BGE model and write timing metadata."""
    settings.ensure_dirs()
    basic_chunks = read_chunks_if_exists(chunks_path(settings))
    improved_chunks = read_chunks_if_exists(chunks_path_improved(settings))

    from sentence_transformers import SentenceTransformer

    start = time.perf_counter()
    logger.info(
        "loading embedding model %s (cpu; max_seq_length=%d)",
        settings.models.embedding,
        settings.models.embedding_max_seq_length,
    )
    embedder = SentenceTransformer(settings.models.embedding, device=settings.models.device)
    embedder.max_seq_length = settings.models.embedding_max_seq_length

    timings: dict[str, Any] = {
        "model": settings.models.embedding,
        "model_load_seconds": round(time.perf_counter() - start, 3),
    }

    timings["bm25_basic"] = build_bm25(settings, basic_chunks, BASIC, text_fn=basic_bm25_text)
    timings["bm25_improved"] = build_bm25(
        settings, improved_chunks, IMPROVED, text_fn=improved_bm25_text
    )

    chroma_basic = build_chroma(
        settings,
        basic_chunks,
        BASIC,
        embedder=embedder,
        text_fn=basic_embedding_text,
        metadata_fn=basic_metadata,
        force=force,
    )
    chroma_improved = build_chroma(
        settings,
        improved_chunks,
        IMPROVED,
        embedder=embedder,
        text_fn=improved_embedding_text,
        metadata_fn=improved_metadata,
        force=force,
    )
    timings["chroma_basic"] = chroma_basic
    timings["chroma_improved"] = chroma_improved

    timings["smoke_basic"] = smoke_query(
        settings, embedder, BASIC, "revenue profit and loss consolidated"
    )
    timings["smoke_improved"] = smoke_query(
        settings, embedder, IMPROVED, "consolidated profit and loss statement"
    )

    write_dense_meta(settings, len(basic_chunks), chroma_basic["embedded"])
    timings["prune"] = verify_and_prune(settings, len(basic_chunks))
    timings["total_seconds"] = round(time.perf_counter() - start, 3)

    out = settings.index_dir / "stage4.timing.json"
    out.write_text(json.dumps(timings, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.info("Stage 4 index build complete in %.2fs", timings["total_seconds"])
    return timings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild Chroma collections from cached chunks/embeddings")
    parser.add_argument("--config", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    configure_logging(settings.project.log_level)
    build_all(settings, force=args.force)
    print(f"index timings: {settings.index_dir / 'stage4.timing.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
