"""The NoBluff pipeline: question in, cited and checked answer out.

    question
      -> 1. check the question for made-up APIs (e.g. RandomForestClassifier(learning_rate=...))
      -> 2. rewrite follow-ups ("and for regression?") into standalone questions
      -> 3. retrieve: hybrid search + re-ranking -> top 5 sources
      -> 4. gate: best source too weak? -> "I don't know" (the LLM is never asked)
      -> 5. generate: answer only from the sources, cite [n], or say NOT_FOUND
      -> 6. check the answer's code for made-up APIs, and run it on sample data; if either
            finds a problem, regenerate once with the list of problems; anything still
            wrong is flagged to the user

With retrieval_mode="none" it becomes the baseline: the same LLM answering from
memory, which the evaluation compares NoBluff against.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

from app.checker import APIChecker, APIIssue
from app.code_runner import CodeRunner, RunResult
from app.config import Settings, get_settings
from app.llm import ChatModel, LLMNotConfigured, OpenAICompatibleLLM
from app.retriever import Hit, Retrieval, Retriever

log = logging.getLogger(__name__)

NOT_FOUND = "NOT_FOUND"
REFUSAL = "I don't know. I couldn't find this in the scikit-learn {version} docs, source code or issues I have, so I won't guess."

SYSTEM_PROMPT = """You are NoBluff, an assistant for scikit-learn {version}. You answer ONLY from the numbered sources you are given: official docs, source code and GitHub issues for this exact version.

Rules:
1. Every fact must come from the sources. Never answer from memory, even if you are confident.
2. Cite the source number after each fact, like [2]. Cite only sources you actually used.
3. Code examples are welcome but keep them short, and use only classes, functions, parameters and methods that appear in the sources.
4. If the sources do not answer the question, reply with exactly: {not_found}
5. If the question uses a function, class, parameter or method that does not exist, say so plainly and point to the correct one if the sources show it.
6. Be concise: 2-6 sentences plus an optional code block. Quote default values exactly."""

BASELINE_PROMPT = """You are a helpful assistant for scikit-learn {version}. Answer the question concisely (2-6 sentences), with a short code example if useful."""

REWRITE_PROMPT = """Rewrite the user's latest question so it makes sense on its own, filling in what words like "it", "that" or "this model" refer to from the conversation. Keep code and names exactly as written. If it already stands alone, return it unchanged. Return only the question."""

FIX_PROMPT = """Your answer has problems found by checking it against scikit-learn {version}:
{problems}
Rewrite the answer so its code uses only APIs that exist and appear in the sources, and runs correctly. Keep the [n] citations."""

EXPAND_PROMPT = """You help search scikit-learn's documentation. Which scikit-learn classes, functions, parameters or technical terms is this question most likely about? Reply with up to 6 of them separated by commas, and nothing else. Do not answer the question."""

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SOFT_REFUSAL = re.compile(
    r"\b(sources? (do|does) not (contain|mention|include|say|cover)|not (mentioned|covered|provided) in the sources|"
    r"no information|don'?t know|do not know|cannot find|can't find)\b", re.IGNORECASE)


@dataclass
class Citation:
    n: int
    title: str
    url: str
    source_type: str
    badge: str
    text: str
    score: float


@dataclass
class Answer:
    question: str
    standalone_question: str
    answer: str
    refused: bool
    refusal_reason: Optional[str]            # no_index | low_retrieval_score | not_in_sources
    citations: list[Citation] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    question_issues: list[APIIssue] = field(default_factory=list)   # made-up APIs in the question
    draft_issues: list[APIIssue] = field(default_factory=list)      # made-up APIs in the first draft
    api_issues: list[APIIssue] = field(default_factory=list)        # still there after the fix
    code_run: Optional[RunResult] = None                            # result of running the final answer's code
    draft_code_error: Optional[str] = None                          # the first draft's code crashed with this
    search_query: str = ""                                          # what was searched (differs with query expansion)
    gate_score: Optional[float] = None
    timings_ms: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hits"] = [{"id": h.chunk.id, "title": h.chunk.title, "url": h.chunk.url, "source_type": h.chunk.source_type,
                      "badge": h.chunk.badge, "symbols": h.chunk.symbols, "similarity": h.similarity,
                      "bm25": h.bm25, "rerank": h.rerank, "score": h.score} for h in self.hits]
        return d


def format_sources(hits: list[Hit]) -> str:
    return "\n\n---\n\n".join(
        f"[{i}] {h.chunk.badge}: {h.chunk.title}\n{h.chunk.text}" for i, h in enumerate(hits, start=1))


def parse_citations(text: str, hits: list[Hit]) -> list[Citation]:
    nums: list[int] = []
    for group in _CITE.findall(text):
        for n in group.split(","):
            n = int(n.strip())
            if 1 <= n <= len(hits) and n not in nums:
                nums.append(n)
    out = []
    for n in sorted(nums):
        c = hits[n - 1].chunk
        out.append(Citation(n, c.title, c.url, c.source_type, c.badge, c.text, hits[n - 1].score))
    return out


def is_not_found(text: str) -> bool:
    cleaned = text.strip().strip(".\"'`*").upper()
    if cleaned.startswith(NOT_FOUND):
        return True
    cited = bool(_CITE.search(text))
    return not cited and (NOT_FOUND in cleaned or bool(_SOFT_REFUSAL.search(text)))


class NoBluff:
    def __init__(self, settings: Settings, retriever: Retriever, llm: Optional[ChatModel],
                 checker: Optional[APIChecker] = None, runner: Optional[CodeRunner] = None):
        self.s = settings
        self.retriever = retriever
        self.llm = llm
        self.checker = checker
        self.runner = runner
        self.version = checker.version if checker else settings.sklearn_version

    def _llm(self) -> ChatModel:
        if self.llm is None:
            raise LLMNotConfigured("No LLM configured. Set LLM_API_KEY (and LLM_BASE_URL / LLM_MODEL) in .env.")
        return self.llm

    def rewrite(self, question: str, history: list[dict]) -> str:
        recent = history[-2 * self.s.history_turns:]
        if not recent:
            return question
        convo = "\n".join(f"{m['role'].upper()}: {m['content'][:600]}" for m in recent)
        out = self._llm().chat([{"role": "system", "content": REWRITE_PROMPT},
                                {"role": "user", "content": f"Conversation:\n{convo}\n\nLatest question: {question}"}],
                               max_tokens=150).strip().strip('"')
        return out if 3 <= len(out) <= 800 else question

    def expand(self, question: str) -> str:
        """Ask the LLM which API names the question is probably about, to widen the search."""
        terms = self._llm().chat([{"role": "system", "content": EXPAND_PROMPT},
                                  {"role": "user", "content": question}], max_tokens=60)
        terms = " ".join(terms.replace("\n", " ").split())[:300]
        return f"{question}\n{terms}" if terms and not is_not_found(terms) else question

    def _run(self, text: str) -> Optional[RunResult]:
        if not self.runner or not self.s.run_code:
            return None
        return self.runner.run_answer(text)

    def _check(self, text: str, question: bool = False) -> list[APIIssue]:
        if not self.checker or not self.s.use_checker:
            return []
        return self.checker.check_text(text, is_question=question)

    def _baseline(self, question: str, t0: float) -> Answer:
        text = self._llm().chat([{"role": "system", "content": BASELINE_PROMPT.format(version=self.version)},
                                 {"role": "user", "content": question}])
        return Answer(question, question, text, False, None, timings_ms={"total": round((time.perf_counter() - t0) * 1000)})

    def answer(self, question: str, history: Optional[list[dict]] = None) -> Answer:
        t0 = time.perf_counter()
        question = question.strip()
        if self.s.retrieval_mode == "none":
            return self._baseline(question, t0)

        q_issues = self._check(question, question=True) if self.s.check_question else []
        standalone = self.rewrite(question, history) if history else question
        t1 = time.perf_counter()

        search_query = self.expand(standalone) if self.s.query_expansion else standalone
        retrieval: Retrieval = self.retriever.search(search_query, rerank_query=standalone)
        t2 = time.perf_counter()
        hits = retrieval.hits
        gate = Retriever.gate_score(retrieval)
        result = Answer(question, standalone, "", False, None, hits=hits, question_issues=q_issues,
                        search_query=search_query, gate_score=gate)

        if not hits or not self.retriever.passes_gate(retrieval):
            result.refused = True
            result.refusal_reason = "low_retrieval_score" if hits else "no_index"
            result.answer = self._refusal_text(q_issues)
        else:
            notes = ""
            if q_issues:
                notes = (f"NoBluff checked the question against the installed scikit-learn {self.version}:\n"
                         + "\n".join(f"- {i.render()}" for i in q_issues) + "\n\n")
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT.format(version=self.version, not_found=NOT_FOUND)},
                {"role": "user", "content": f"Sources:\n\n{format_sources(hits)}\n\n{notes}"
                                            f"Question: {standalone}\n\nAnswer with [n] citations, or {NOT_FOUND}:"},
            ]
            text = self._llm().chat(messages)
            if is_not_found(text):
                result.refused, result.refusal_reason = True, "not_in_sources"
                result.answer = self._refusal_text(q_issues)
            else:
                result.draft_issues = self._check(text)
                run = self._run(text)
                problems = [i.render() for i in result.draft_issues]
                if run is not None and run.status == "error":
                    result.draft_code_error = run.message
                    problems.append(f"Running the example code failed with: {run.message}")
                if problems:
                    fixed = self._llm().chat(messages + [
                        {"role": "assistant", "content": text},
                        {"role": "user", "content": FIX_PROMPT.format(
                            version=self.version, problems="\n".join(f"- {p}" for p in problems))}])
                    if not is_not_found(fixed):
                        text = fixed
                        result.api_issues = self._check(text)
                        run = self._run(text)
                    else:
                        result.api_issues = result.draft_issues
                result.code_run = run
                result.answer = text
                result.citations = parse_citations(text, hits)
        t3 = time.perf_counter()
        result.timings_ms = {"rewrite": round((t1 - t0) * 1000), "retrieve": round((t2 - t1) * 1000),
                             "generate": round((t3 - t2) * 1000), "total": round((t3 - t0) * 1000)}
        return result

    def _refusal_text(self, q_issues: list[APIIssue]) -> str:
        if q_issues:   # the question itself used something that doesn't exist: say that instead
            return "Heads up:\n" + "\n".join(f"- {i.render()}" for i in q_issues)
        return REFUSAL.format(version=self.version)


def build_nobluff(settings: Optional[Settings] = None, *, with_llm: bool = True, embedder=None,
                  reranker=None, llm: Optional[ChatModel] = None, checker: Optional[APIChecker] = None) -> NoBluff:
    s = settings or get_settings()
    retriever = Retriever.from_settings(s, embedder=embedder, reranker=reranker)
    if llm is None and with_llm:
        try:
            llm = OpenAICompatibleLLM(s.llm_base_url, s.llm_api_key, s.llm_model, s.llm_temperature,
                                      s.llm_max_tokens, s.llm_timeout,
                                      cache_path=s.cache_db if s.llm_cache else None,
                                      reasoning_effort=s.llm_reasoning_effort)
        except LLMNotConfigured as e:
            log.warning("%s Search will work; answering will not.", e)
    if checker is None and (s.use_checker or s.check_question):
        try:
            checker = APIChecker()
        except ImportError:
            log.warning("scikit-learn is not installed, so the made-up-API checker is off.")
    runner = CodeRunner(checker.registry if checker else None, s.run_code_timeout) if s.run_code else None
    return NoBluff(s, retriever, llm, checker, runner)
