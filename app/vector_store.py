"""Meaning search: chunk vectors stored in ChromaDB on disk.

Kept thin on purpose: moving to pgvector later means rewriting only this file.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import chromadb

from app.schema import Chunk

BATCH = 256


@lru_cache(maxsize=4)
def _client(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=path)


class VectorStore:
    def __init__(self, persist_dir: Path | str, collection: str):
        self.client = _client(str(persist_dir))
        self.name = collection
        self.collection = self._open()

    def _open(self):
        return self.client.get_or_create_collection(
            name=self.name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)

    def count(self) -> int:
        return self.collection.count()

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        for i in range(0, len(chunks), BATCH):
            batch = chunks[i : i + BATCH]
            self.collection.upsert(
                ids=[c.id for c in batch],
                embeddings=vectors[i : i + BATCH],
                metadatas=[{"source_type": c.source_type} for c in batch],
            )

    def existing_ids(self) -> set[str]:
        return set(self.collection.get(include=[])["ids"])

    def search(self, vector: list[float], k: int) -> list[tuple[str, float]]:
        """[(chunk_id, cosine_similarity), ...] best first."""
        n = self.count()
        if n == 0:
            return []
        res = self.collection.query(query_embeddings=[vector], n_results=min(k, n), include=["distances"])
        return [(cid, 1.0 - float(d)) for cid, d in zip(res["ids"][0], res["distances"][0])]

    def reset(self) -> None:
        self.client.delete_collection(self.name)
        self.collection = self._open()
