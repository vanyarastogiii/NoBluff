"""The two local Hugging Face models.

* Embedder (bi-encoder): text -> vector. Chunks are embedded once at index time,
  questions at query time; similar meaning -> similar vectors.
* Re-ranker (cross-encoder): reads the question and one chunk *together* and
  scores how well the chunk answers it. Much more accurate, but too slow to run
  on every chunk, so it only re-orders the top ~30 candidates.

Both import lazily so tests (and the rest of the app) don't need torch loaded.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Protocol, Sequence


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, query_prefix: str = "", trust_remote_code: bool = False,
                 max_tokens: int = 512, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu", trust_remote_code=trust_remote_code)
        self.model.max_seq_length = min(max_tokens, self.model.max_seq_length or max_tokens)
        self.query_prefix = query_prefix
        self.batch_size = batch_size

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                    show_progress_bar=len(texts) > 256)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([self.query_prefix + text], normalize_embeddings=True)[0].tolist()


class CrossEncoderReranker:
    def __init__(self, model_name: str, max_words: int = 250):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu")
        self.max_words = max_words

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        pairs = [(query, " ".join(p.split()[: self.max_words])) for p in passages]
        return [float(s) for s in self.model.predict(pairs, batch_size=16)]


@lru_cache(maxsize=4)
def get_embedder(model_name: str, query_prefix: str = "", trust_remote_code: bool = False,
                 max_tokens: int = 512) -> Embedder:
    return SentenceTransformerEmbedder(model_name, query_prefix, trust_remote_code, max_tokens)


@lru_cache(maxsize=2)
def get_reranker(model_name: str) -> Reranker:
    return CrossEncoderReranker(model_name)
