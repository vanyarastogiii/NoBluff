"""The one data type everything shares: a Chunk (one "card" of text we can search)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Literal

SourceType = Literal["docs", "code", "issue"]

BADGES = {"docs": "📘 Docs", "code": "💻 Code", "issue": "🐛 Issue"}


@dataclass
class Chunk:
    id: str
    source_type: SourceType
    title: str                 # e.g. "Cross-validation › K-fold" or "KFold · Parameters"
    text: str                  # what gets embedded and shown to the LLM
    url: str                   # where the citation links to
    symbols: list[str] = field(default_factory=list)   # scikit-learn names this chunk is about
    path: str = ""             # file path inside the scikit-learn repo, if any
    meta: dict = field(default_factory=dict)

    @property
    def badge(self) -> str:
        return BADGES.get(self.source_type, self.source_type)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def write_chunks(path: Path, chunks: Iterable[Chunk]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]
