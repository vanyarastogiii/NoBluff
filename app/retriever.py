"""Find the best chunks for a question: hybrid search + rank fusion + re-ranking.

1. Meaning search (embeddings in ChromaDB) -> top 30
2. Keyword search (BM25)                  -> top 30
3. Reciprocal rank fusion merges the two lists: each chunk scores
   sum(1 / (60 + rank)) over the lists it appears in. Ranks, not raw scores, are
   combined, because cosine similarities and BM25 scores aren't on the same scale.
4. A cross-encoder re-reads the top 30 fused results with the question and keeps
   the best 5.

retrieval_mode switches this between "hybrid", "dense" (embeddings only) and
"bm25" (keywords only) for the experiments.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from app.config import Settings
from app.keyword_index import KeywordIndex
from app.models import Embedder, Reranker
from app.schema import Chunk, read_chunks
from app.vector_store import VectorStore


@dataclass
class Hit:
    chunk: Chunk
    similarity: Optional[float] = None   # cosine similarity from meaning search
    bm25: Optional[float] = None
    rrf: float = 0.0
    rerank: Optional[float] = None

    @property
    def score(self) -> float:
        return self.rerank if self.rerank is not None else self.rrf


@dataclass
class Retrieval:
    hits: list[Hit] = field(default_factory=list)
    best_similarity: Optional[float] = None   # best cosine similarity seen, for the refusal gate


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


class Retriever:
    def __init__(self, settings: Settings, chunks: dict[str, Chunk], embedder: Optional[Embedder] = None,
                 store: Optional[VectorStore] = None, keyword: Optional[KeywordIndex] = None,
                 reranker: Optional[Reranker] = None):
        self.s = settings
        self.chunks = chunks
        self.embedder = embedder
        self.store = store
        self.keyword = keyword
        self.reranker = reranker

    @classmethod
    def from_settings(cls, s: Settings, embedder: Optional[Embedder] = None,
                      reranker: Optional[Reranker] = None) -> "Retriever":
        if s.retrieval_mode == "none":
            return cls(s, {})
        if not s.chunks_file().exists():
            raise FileNotFoundError(f"No index found at {s.chunks_file()}. Build it with: python -m ingest.build_index"
                                    + (" --chunking fixed" if s.chunking == "fixed" else ""))
        chunks = {c.id: c for c in read_chunks(s.chunks_file())}
        keyword = KeywordIndex.load(s.bm25_dir()) if s.retrieval_mode in ("hybrid", "bm25") else None
        store = None
        if s.retrieval_mode in ("hybrid", "dense"):
            from app.models import get_embedder
            store = VectorStore(s.chroma_dir, s.collection_name())
            if store.count() == 0:
                raise FileNotFoundError(f"The vector index {s.collection_name()} is empty. "
                                        "Run python -m ingest.build_index (without --skip-embeddings).")
            embedder = embedder or get_embedder(s.embedding_model, s.query_prefix, s.embedding_trust_remote_code,
                                                s.embedding_max_tokens)
        if s.use_reranker and reranker is None:
            from app.models import get_reranker
            reranker = get_reranker(s.reranker_model)
        return cls(s, chunks, embedder, store, keyword, reranker if s.use_reranker else None)

    def search(self, query: str, rerank_query: Optional[str] = None) -> Retrieval:
        """rerank_query: what the re-ranker compares against (defaults to query). With query expansion,
        the expanded query finds candidates and the original question judges them."""
        s = self.s
        rankings: list[list[str]] = []
        sims: dict[str, float] = {}
        kw: dict[str, float] = {}
        if self.store is not None and self.embedder is not None:
            dense = self.store.search(self.embedder.embed_query(query), s.fetch_k)
            sims = dict(dense)
            rankings.append([cid for cid, _ in dense])
        if self.keyword is not None:
            sparse = self.keyword.search(query, s.fetch_k)
            kw = dict(sparse)
            rankings.append([cid for cid, _ in sparse])

        fused = reciprocal_rank_fusion(rankings, s.rrf_k)
        hits = [Hit(self.chunks[cid], sims.get(cid), kw.get(cid), score)
                for cid, score in sorted(fused.items(), key=lambda x: -x[1]) if cid in self.chunks]

        if self.reranker is not None and hits:
            hits = hits[: s.rerank_k]
            scores = self.reranker.score(rerank_query or query, [f"{h.chunk.title}\n{h.chunk.text}" for h in hits])
            for h, sc in zip(hits, scores):
                h.rerank = sc
            hits.sort(key=lambda h: h.rerank, reverse=True)
        return Retrieval(hits[: s.top_k], max(sims.values()) if sims else None)

    def passes_gate(self, r: Retrieval) -> bool:
        """False when even the best result is a poor match, so we should say "I don't know"."""
        if not r.hits:
            return False
        if r.hits[0].rerank is not None:
            return r.hits[0].rerank >= self.s.min_rerank_score
        if r.best_similarity is not None:
            return r.best_similarity >= self.s.min_similarity
        return True   # keyword-only search has no calibrated score

    @staticmethod
    def gate_score(r: Retrieval) -> Optional[float]:
        if r.hits and r.hits[0].rerank is not None:
            return r.hits[0].rerank
        return r.best_similarity
