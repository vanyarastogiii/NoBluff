"""Keyword search with BM25, tuned for code.

Embeddings are good at meaning but weak at exact identifiers: "StratifiedKFold"
and "GroupKFold" look almost identical to an embedding model. BM25 (the classic
search-engine formula) matches exact words, so we run both and merge.

The tokenizer is the important part. `train_test_split` is kept whole AND split
into train / test / split, and `StratifiedKFold` becomes stratifiedkfold /
stratified / k / fold, so both "train_test_split" and "train test split" match.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import bm25s

STOPWORDS = set("""a an the of to in for and or is are be by on at as it its this that with from what how
who when where which do does can i my me you your we our if then than so not no but into about
should would could will use using used get gets set""".split())

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|[A-Z]+|\d+")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for word in _WORD.findall(text):
        low = word.lower()
        parts = []
        if "_" in word.strip("_"):
            parts = [p.lower() for p in word.split("_") if p]
        elif any(c.isupper() for c in word[1:]):
            parts = [p.lower() for p in _CAMEL.findall(word)]
        if low not in STOPWORDS:
            tokens.append(low)
        tokens += [p for p in parts if p != low and p not in STOPWORDS and (len(p) > 1 or p.isdigit())]
    return tokens


class KeywordIndex:
    def __init__(self, retriever: bm25s.BM25, ids: list[str]):
        self.retriever = retriever
        self.ids = ids

    @classmethod
    def build(cls, ids: list[str], texts: list[str]) -> "KeywordIndex":
        retriever = bm25s.BM25()
        retriever.index([tokenize(t) or ["_empty_"] for t in texts], show_progress=False)
        return cls(retriever, ids)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.retriever.save(str(directory))
        (directory / "ids.json").write_text(json.dumps(self.ids))

    @classmethod
    def load(cls, directory: Path) -> "KeywordIndex":
        return cls(bm25s.BM25.load(str(directory)), json.loads((directory / "ids.json").read_text()))

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """[(chunk_id, bm25_score), ...] best first. Empty if no query word is in the index."""
        toks = [t for t in tokenize(query) if t in self.retriever.vocab_dict]
        if not toks or not self.ids:
            return []
        docs, scores = self.retriever.retrieve([toks], k=min(k, len(self.ids)), show_progress=False)
        return [(self.ids[int(d)], float(s)) for d, s in zip(docs[0], scores[0]) if s > 0]
