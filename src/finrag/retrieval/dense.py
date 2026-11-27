"""Dense retrieval with sentence-transformers embeddings + a local Chroma store.

CPU-only and resumable: existing chunk ids are read back from Chroma and only the
missing ones are embedded. Batches are small (config ``retrieval.embedding_batch_size``)
to keep peak RAM well under the 16 GB laptop budget.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from finrag.config import Settings
from finrag.retrieval import Hit

logger = logging.getLogger("finrag.dense")

COLLECTION_NAME = "basic"


def _meta_path(settings: Settings) -> Path:
    return settings.index_dir / "dense.meta.json"


def _embedding_text(chunk: dict) -> str:
    """Prepend a light provenance header so the embedding knows what it reads."""
    return f"{chunk['doc_id']} (page {chunk['page']}): {chunk['text']}"


class DenseRetriever:
    def __init__(self, settings: Settings, *, embedder: Any | None = None) -> None:
        self.settings = settings
        self._embedder = embedder
        self._client: Any | None = None
        self._collection: Any | None = None

    # -- lazy resources -----------------------------------------------------
    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            logger.info(
                "loading embedding model %s on %s",
                self.settings.models.embedding,
                self.settings.models.device,
            )
            self._embedder = SentenceTransformer(
                self.settings.models.embedding,
                device=self.settings.models.device,
            )
        return self._embedder

    @property
    def collection(self) -> Any:
        if self._collection is None:
            import chromadb

            self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.settings.chroma_dir))
            self._collection = self._client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    # -- build --------------------------------------------------------------
    def _drop_collection(self) -> None:
        """Delete and recreate the collection (used by --force / model change)."""
        _ = self.collection  # ensure the client and collection exist
        try:
            self._client.delete_collection(COLLECTION_NAME)
        except Exception as exc:
            logger.warning("could not delete collection %s: %s", COLLECTION_NAME, exc)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def build(self, chunks: list[dict], *, force: bool = False) -> int:
        """Embed missing chunks. Returns the number of chunks embedded this call."""
        import numpy as np

        meta_path = _meta_path(self.settings)
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        model_matches = meta.get("embedding_model") == self.settings.models.embedding

        if force or (self.collection.count() and not model_matches):
            if not model_matches and not force and meta:
                logger.warning(
                    "existing embeddings came from %s, not %s; rebuilding",
                    meta.get("embedding_model"),
                    self.settings.models.embedding,
                )
            logger.warning("dropping Chroma collection %s", COLLECTION_NAME)
            self._drop_collection()

        existing: set[str] = set()
        if self.collection.count():
            existing = set(self.collection.get(include=[])["ids"])

        pending = [chunk for chunk in chunks if str(chunk["chunk_id"]) not in existing]
        if not pending:
            logger.info("skip embedding (%d chunks already stored)", len(chunks))
            return 0

        batch_size = self.settings.retrieval.embedding_batch_size
        embedded = 0
        from tqdm import tqdm

        for start in tqdm(range(0, len(pending), batch_size), desc="embed", unit="batch"):
            batch = pending[start : start + batch_size]
            vectors = self.embedder.encode(
                [_embedding_text(chunk) for chunk in batch],
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            self.collection.upsert(
                ids=[str(chunk["chunk_id"]) for chunk in batch],
                embeddings=np.asarray(vectors, dtype="float32").tolist(),
                documents=[str(chunk["text"]) for chunk in batch],
                metadatas=[
                    {
                        "doc_id": str(chunk["doc_id"]),
                        "page": int(chunk["page"]),
                        "n_tokens": int(chunk.get("n_tokens", 0)),
                    }
                    for chunk in batch
                ],
            )
            embedded += len(batch)

        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(
            json.dumps(
                {
                    "collection": COLLECTION_NAME,
                    "embedding_model": self.settings.models.embedding,
                    "device": self.settings.models.device,
                    "n_chunks": self.collection.count(),
                    "embedded_this_run": embedded,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        logger.info(
            "embedded %d new chunk(s); collection holds %d", embedded, self.collection.count()
        )
        return embedded

    # -- query --------------------------------------------------------------
    def search(self, query: str, k: int = 10) -> list[Hit]:
        if not query.strip():
            return []
        instruction = self.settings.models.embedding_query_instruction
        vector = self.embedder.encode(
            [f"{instruction}{query}" if instruction else query],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]
        result = self.collection.query(
            query_embeddings=[vector.tolist()],
            n_results=max(1, k),
            include=["documents", "metadatas", "distances"],
        )
        ids = result.get("ids", [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[Hit] = []
        for chunk_id, text, meta, distance in zip(
            ids, documents, metadatas, distances, strict=True
        ):
            meta = meta or {}
            hits.append(
                Hit(
                    chunk_id=str(chunk_id),
                    doc_id=str(meta.get("doc_id", "unknown")),
                    page=int(meta.get("page", 0)),
                    text=str(text),
                    score=1.0 - float(distance),  # cosine distance -> similarity
                    source="dense",
                )
            )
        return hits
