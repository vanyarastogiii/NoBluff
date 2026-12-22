"""Every setting in one place, read from environment variables or the .env file.

Experiment knobs (search mode, re-ranking, chunking, models, thresholds) are all
settings, so the evaluation can build different pipelines without code changes.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    # ---- which scikit-learn we answer about ----
    sklearn_version: str = "1.10.0"          # the git tag we index; install the same version!
    github_repo: str = "scikit-learn/scikit-learn"
    docs_base_url: str = "https://scikit-learn.org/{minor}"   # {minor} -> e.g. 1.10

    # ---- keys (only needed for data collection and answering) ----
    github_token: str = ""
    stackexchange_key: str = ""

    # ---- paths ----
    data_dir: Path = PROJECT_ROOT / "data"
    index_repo: str = ""   # optional Hugging Face dataset holding a pre-built index (for deployment)

    # ---- chunking ----
    chunking: Literal["structured", "fixed"] = "structured"
    max_chunk_words: int = 300        # structured chunks longer than this get split
    fixed_chunk_words: int = 300      # only for the "fixed" experiment
    fixed_chunk_overlap: int = 30
    include_source_chunks: bool = True   # also index function/method bodies, not just docstrings
    max_issues: int = 1500

    # ---- embeddings ----
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    embedding_trust_remote_code: bool = False   # needed for some code models (e.g. jina)
    embedding_max_tokens: int = 512

    # ---- retrieval ----
    retrieval_mode: Literal["hybrid", "dense", "bm25", "none"] = "hybrid"   # "none" = LLM alone (baseline)
    fetch_k: int = 30          # candidates from each search before fusion
    rrf_k: int = 60            # reciprocal rank fusion constant
    use_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_k: int = 30         # how many fused candidates the re-ranker reads
    top_k: int = 5             # sources given to the LLM

    # ---- "I don't know" gate (tune with eval/run_eval.py; it suggests values) ----
    min_similarity: float = 0.50     # cosine similarity, used when re-ranking is off
    min_rerank_score: float = -3.0   # cross-encoder score, used when re-ranking is on

    # ---- made-up-function checker and code runner ----
    use_checker: bool = True
    check_question: bool = True      # catch made-up names in the question itself
    run_code: bool = True            # run the answer's example code on sample data (see app/code_runner.py)
    run_code_timeout: float = 20.0

    # ---- query expansion (experiment): the LLM suggests API names to add to the search ----
    query_expansion: bool = False

    # ---- LLM (any OpenAI-compatible API) ----
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_api_key: str = ""
    llm_model: str = "gemini-3.8-flash"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 2048       # room for "thinking" models; short replies still stop early
    llm_reasoning_effort: str = ""   # e.g. "low" for Gemini/OpenAI reasoning models; empty = don't send
    llm_timeout: float = 60.0
    llm_cache: bool = False          # the evaluation turns this on so re-runs cost nothing
    judge_model: str = ""            # model for the evaluation's LLM judge; empty = same as LLM_MODEL

    # ---- chat ----
    history_turns: int = 3

    # ---- derived paths ----
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def sklearn_src(self) -> Path:
        return self.raw_dir / "scikit-learn"

    @property
    def issues_file(self) -> Path:
        return self.raw_dir / "issues.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def chroma_dir(self) -> Path:
        return self.index_dir / "chroma"

    @property
    def history_db(self) -> Path:
        return self.data_dir / "nobluff.db"

    @property
    def cache_db(self) -> Path:
        return self.data_dir / "cache" / "llm_cache.sqlite"

    @property
    def minor_version(self) -> str:
        return ".".join(self.sklearn_version.split(".")[:2])

    @property
    def docs_url(self) -> str:
        return self.docs_base_url.format(minor=self.minor_version).rstrip("/")

    def chunks_file(self) -> Path:
        return self.index_dir / f"chunks_{self.chunking}.jsonl"

    def bm25_dir(self) -> Path:
        return self.index_dir / f"bm25_{self.chunking}"

    def collection_name(self) -> str:
        model = self.embedding_model.split("/")[-1].lower()
        model = "".join(c if c.isalnum() else "-" for c in model).strip("-")[:40]
        return f"{self.chunking}_{model}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
