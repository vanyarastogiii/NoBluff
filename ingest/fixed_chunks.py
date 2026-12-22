"""The "naive" baseline for the chunking experiment: fixed 300-word windows.

Same content as the structured chunks (docs, source files, issues), but cut every
N words with no regard for functions, sections or parameters. Comparing the two
in the evaluation shows what structure-aware chunking is worth.
"""
from __future__ import annotations

import re
from pathlib import Path

from app.schema import Chunk
from ingest.docs_parser import DocsParser, clean_rst
from ingest.issues import issue_to_chunks
from ingest.symbols import find_symbols, iter_package_files


def windows(text: str, size: int, overlap: int) -> list[str]:
    toks = re.findall(r"\S+\s*", text)     # each word keeps its following whitespace (code stays readable)
    step = max(size - overlap, 1)
    out = []
    for start in range(0, max(len(toks) - overlap, 1), step):
        piece = "".join(toks[start : start + size]).strip()
        if len(piece.split()) >= 10:
            out.append(piece)
    return out


def fixed_chunks(src_root: Path, short_names: set[str], docs_url: str, repo: str, version: str,
                 issues: list[dict], size: int = 300, overlap: int = 30) -> list[Chunk]:
    chunks: list[Chunk] = []

    # docs: whole page, cleaned, then windows
    dp = DocsParser(src_root, short_names, docs_url)
    for path in dp.files():
        rel = path.relative_to(dp.doc_root)
        text = clean_rst(path.read_text(encoding="utf-8").splitlines())
        url = f"{docs_url}/{rel.with_suffix('.html').as_posix()}"
        for i, w in enumerate(windows(text, size, overlap)):
            chunks.append(Chunk(id=f"fixed::docs::{rel.as_posix()}::{i}", source_type="docs",
                                title=f"{rel.as_posix()} (window {i + 1})", text=w, url=url,
                                symbols=find_symbols(w, short_names), path=f"doc/{rel.as_posix()}"))

    # code: whole source file, then windows
    for path, rel in iter_package_files(src_root):
        text = path.read_text(encoding="utf-8")
        url = f"https://github.com/{repo}/blob/{version}/{rel.as_posix()}"
        for i, w in enumerate(windows(text, size, overlap)):
            chunks.append(Chunk(id=f"fixed::code::{rel.as_posix()}::{i}", source_type="code",
                                title=f"{rel.as_posix()} (window {i + 1})", text=w, url=url,
                                symbols=find_symbols(w, short_names, code=True), path=rel.as_posix()))

    # issues: already one thread each; re-cut to the same window size
    for issue in issues:
        for c in issue_to_chunks(issue, short_names, max_words=size):
            for i, w in enumerate(windows(c.text, size, overlap)):
                chunks.append(Chunk(id=f"fixed::{c.id}::{i}", source_type="issue", title=c.title, text=w,
                                    url=c.url, symbols=c.symbols, meta=c.meta))
    return chunks
