"""Persistent vector index (ChromaDB).

Stores only embeddings keyed by chunk id, plus the owning doc id for filtering.
"""

from collections.abc import Sequence
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

_BATCH = 1000


class VectorIndex:
    def __init__(self, path: Path, collection: str = "chunks"):
        # Telemetry off: nothing about the library should leave the laptop
        self._client = chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))
        self._col = self._client.get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def upsert(self, ids: Sequence[str], embeddings: Sequence[Sequence[float]], doc_id: str) -> None:
        for i in range(0, len(ids), _BATCH):
            batch = list(ids[i : i + _BATCH])
            self._col.upsert(
                ids=batch,
                embeddings=[list(e) for e in embeddings[i : i + _BATCH]],
                metadatas=[{"doc_id": doc_id}] * len(batch),
            )

    def query(
        self, embedding: Sequence[float], limit: int, doc_ids: Sequence[str] | None = None
    ) -> list[tuple[str, float]]:
        """Nearest chunks as (chunk_id, cosine similarity), best first."""
        if self._col.count() == 0:
            return []
        where = {"doc_id": {"$in": list(doc_ids)}} if doc_ids else None
        res = self._col.query(query_embeddings=[list(embedding)], n_results=limit, where=where, include=["distances"])
        return [(cid, 1.0 - dist) for cid, dist in zip(res["ids"][0], res["distances"][0], strict=True)]

    def delete_document(self, doc_id: str) -> None:
        self._col.delete(where={"doc_id": doc_id})

    def delete_ids(self, ids: Sequence[str]) -> None:
        for i in range(0, len(ids), _BATCH):
            self._col.delete(ids=list(ids[i : i + _BATCH]))

    def all_ids(self) -> set[str]:
        ids: set[str] = set()
        offset = 0
        while True:
            page = self._col.get(include=[], limit=_BATCH * 5, offset=offset)["ids"]
            if not page:
                return ids
            ids.update(page)
            offset += len(page)

    def count(self) -> int:
        return self._col.count()
