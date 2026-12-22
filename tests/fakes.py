"""Lightweight stand-ins for the real models so the tests run in seconds, offline,
with no model downloads and no API key. The app itself never uses these."""
from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

from app.keyword_index import tokenize


class HashingEmbedder:
    """Bag of (code-aware) words hashed into a fixed-size unit vector."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for t in tokenize(text):
            h = int(hashlib.md5(t.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class OverlapReranker:
    """Fraction of question words found in the passage, scaled to roughly -5..5."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        q = set(tokenize(query))
        return [10 * len(q & set(tokenize(p))) / (len(q) or 1) - 5 for p in passages]


class FakeLLM:
    """Plays every role the pipeline needs:

    * question rewriting: returns the latest question unchanged
    * answering: copies the source sentence that best matches the question, with a citation,
      or NOT_FOUND when nothing matches; can append made-up code to exercise the checker
    * fixing: returns the answer without the made-up code
    * baseline / judge: canned replies
    """

    def __init__(self, min_overlap: float = 0.4, bad_code: str | None = None, baseline_reply: str = "",
                 judge_reply: str = "CORRECT"):
        self.min_overlap = min_overlap
        self.bad_code = bad_code
        self.baseline_reply = baseline_reply or "Use `RandomForestClassifier(learning_rate=0.1)`."
        self.judge_reply = judge_reply
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], max_tokens: int | None = None) -> str:
        self.calls.append(messages)
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        last = messages[-1]["content"]
        if system.startswith("Rewrite"):
            return last.split("Latest question:", 1)[1].strip()
        if system.startswith("You grade"):
            return self.judge_reply
        if system.startswith("You are a helpful assistant"):
            return self.baseline_reply
        if system.startswith("You help search"):       # query expansion
            return "KFold, shuffle, StratifiedKFold"
        if "Your answer has problems" in last:          # the fix request
            draft = messages[-2]["content"]
            return re.sub(r"```.*?```", "", draft, flags=re.DOTALL).strip()
        user = messages[1]["content"]
        question = user.rsplit("Question:", 1)[1].split("\n")[0]
        q = set(tokenize(question))
        body_part = user.split("Sources:\n\n", 1)[1].rsplit("\n\nQuestion:", 1)[0]
        body_part = body_part.split("\n\nNoBluff checked the question", 1)[0]
        sources = body_part.split("\n\n---\n\n")
        best, best_score, best_n = "", 0.0, 0
        for n, block in enumerate(sources, start=1):
            body = block.split("\n", 1)[-1]
            for sent in re.split(r"(?<=[.!?])\s+|\n", body):
                score = len(q & set(tokenize(sent))) / (len(q) or 1)
                if score > best_score:
                    best, best_score, best_n = sent.strip(), score, n
        if best_score < self.min_overlap:
            return "NOT_FOUND"
        reply = f"{best} [{best_n}]"
        if self.bad_code:
            reply += f"\n\n```python\n{self.bad_code}\n```"
        return reply
