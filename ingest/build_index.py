"""Build the search indexes: parse everything into chunks, then BM25 + embeddings.

    python -m ingest.build_index                      # structured chunks, default model
    python -m ingest.build_index --chunking fixed     # the naive baseline for experiments
    python -m ingest.build_index --embedding-model jinaai/jina-embeddings-v2-base-code --trust-remote-code
    python -m ingest.build_index --skip-embeddings    # chunks + BM25 only (fast, no model download)

Embedding ~7,000 chunks takes roughly 10-30 minutes on a laptop CPU. It only
happens once per (chunking, model): re-running skips chunks already embedded.
"""
from __future__ import annotations

import argparse
import time
from collections import Counter

from tqdm import tqdm

from app.config import Settings, get_settings
from app.keyword_index import KeywordIndex
from app.schema import Chunk, write_chunks
from ingest.code_parser import CodeParser
from ingest.docs_parser import DocsParser
from ingest.fixed_chunks import fixed_chunks
from ingest.issues import issue_to_chunks, load_issues
from ingest.symbols import PublicAPI

EMBED_BATCH = 128


def parse_all(s: Settings) -> list[Chunk]:
    if not s.sklearn_src.exists():
        raise SystemExit("scikit-learn source not found. Run first:  python -m ingest.fetch_sklearn")
    api = PublicAPI.from_source(s.sklearn_src)
    api.save(s.index_dir / "api_names.json")
    short = set(api.by_short)
    issues = load_issues(s.issues_file)
    if not issues:
        print("Note: no GitHub issues found (data/raw/issues.jsonl). Run `python -m ingest.issues` to add them.")

    if s.chunking == "fixed":
        return fixed_chunks(s.sklearn_src, short, s.docs_url, s.github_repo, s.sklearn_version, issues,
                            s.fixed_chunk_words, s.fixed_chunk_overlap)

    chunks = CodeParser(s.sklearn_src, api, s.sklearn_version, s.docs_url, s.github_repo,
                        s.max_chunk_words, s.include_source_chunks).parse()
    chunks += DocsParser(s.sklearn_src, short, s.docs_url, s.max_chunk_words).parse()
    for issue in issues:
        chunks += issue_to_chunks(issue, short, s.max_chunk_words)
    return chunks


def build(s: Settings, *, skip_embeddings: bool = False, rebuild: bool = False, embedder=None) -> dict:
    t0 = time.time()
    chunks = parse_all(s)
    n = write_chunks(s.chunks_file(), chunks)
    counts = Counter(c.source_type for c in chunks)
    print(f"Parsed {n} chunks ({', '.join(f'{k}: {v}' for k, v in sorted(counts.items()))}) -> {s.chunks_file().name}")

    KeywordIndex.build([c.id for c in chunks], [f"{c.title}\n{c.text}" for c in chunks]).save(s.bm25_dir())
    print(f"BM25 keyword index saved -> {s.bm25_dir().name}")

    if not skip_embeddings:
        from app.models import get_embedder
        from app.vector_store import VectorStore

        store = VectorStore(s.chroma_dir, s.collection_name())
        if rebuild:
            store.reset()
        have = store.existing_ids()
        todo = [c for c in chunks if c.id not in have]
        if todo:
            embedder = embedder or get_embedder(s.embedding_model, s.query_prefix,
                                                s.embedding_trust_remote_code, s.embedding_max_tokens)
            print(f"Embedding {len(todo)} chunks with {s.embedding_model} (this is the slow part)...")
            for i in tqdm(range(0, len(todo), EMBED_BATCH), desc="embedding"):
                batch = todo[i : i + EMBED_BATCH]
                store.add(batch, embedder.embed_documents([c.text for c in batch]))
        print(f"Vector index: {store.count()} chunks in collection {s.collection_name()}")
    print(f"Done in {time.time() - t0:.0f}s")
    return dict(counts)


def main(argv=None) -> None:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunking", choices=["structured", "fixed"], default=s.chunking)
    ap.add_argument("--embedding-model", default=s.embedding_model)
    ap.add_argument("--query-prefix", default=None, help="override the query prefix for the embedding model")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--skip-embeddings", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="re-embed everything from scratch")
    args = ap.parse_args(argv)
    update = {"chunking": args.chunking, "embedding_model": args.embedding_model,
              "embedding_trust_remote_code": args.trust_remote_code or s.embedding_trust_remote_code}
    if args.query_prefix is not None:
        update["query_prefix"] = args.query_prefix
    build(s.model_copy(update=update), skip_embeddings=args.skip_embeddings, rebuild=args.rebuild)


if __name__ == "__main__":
    main()
