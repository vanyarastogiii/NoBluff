"""Turn scikit-learn's source code into chunks, one piece of the API at a time.

Fixed-size chunking cuts code in random places: half a function here, the next
function's docstring there. Instead we use Python's own parser (the `ast` module):

* each public class gets an overview chunk (signature + description) and one chunk
  per docstring section (Parameters, Attributes, Examples, ...). Long sections are
  split at parameter boundaries, so "n_estimators : int, default=100" always stays
  next to its explanation;
* each public function and public method gets the same treatment;
* optionally, each function/method body gets a "source code" chunk.

Every chunk links to its API page and to the exact lines on GitHub.
"""
from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

from app.schema import Chunk
from ingest.symbols import PublicAPI, iter_package_files, module_name, split_by_words, words

MAX_SOURCE_LINES = 120
_SECTION_UNDERLINE = re.compile(r"^-{3,}\s*$")
_ITEM_START = re.compile(r"^\S")   # in numpydoc, a new parameter starts at column 0


def split_docstring(doc: str) -> list[tuple[str, str]]:
    """Split a numpydoc docstring into [(section_name, text), ...]. First section is 'Description'."""
    lines = inspect.cleandoc(doc).splitlines()
    sections: list[tuple[str, list[str]]] = [("Description", [])]
    i = 0
    while i < len(lines):
        if (i + 1 < len(lines) and lines[i].strip() and _SECTION_UNDERLINE.match(lines[i + 1])
                and len(lines[i + 1].strip()) == len(lines[i].strip())):
            sections.append((lines[i].strip(), []))
            i += 2
            continue
        sections[-1][1].append(lines[i])
        i += 1
    return [(name, "\n".join(body).strip()) for name, body in sections if "\n".join(body).strip()]


def split_items(section_text: str) -> list[str]:
    """Split a Parameters/Attributes/Returns section into one block per item."""
    items, current = [], []
    for line in section_text.splitlines():
        if _ITEM_START.match(line) and current:
            items.append("\n".join(current).strip())
            current = []
        current.append(line)
    if current:
        items.append("\n".join(current).strip())
    return [i for i in items if i]


def signature_of(node: ast.FunctionDef | ast.ClassDef) -> str:
    """'(n_estimators=100, *, criterion='gini', ...)' straight from the source, defaults included."""
    if isinstance(node, ast.ClassDef):
        init = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        if init is None:
            return "()"
        node = init
    args = node.args
    # hide self/cls
    if args.posonlyargs and args.posonlyargs[0].arg in ("self", "cls"):
        args = ast.arguments(posonlyargs=args.posonlyargs[1:], args=args.args, vararg=args.vararg,
                             kwonlyargs=args.kwonlyargs, kw_defaults=args.kw_defaults, kwarg=args.kwarg,
                             defaults=args.defaults)
    elif args.args and args.args[0].arg in ("self", "cls"):
        args = ast.arguments(posonlyargs=args.posonlyargs, args=args.args[1:], vararg=args.vararg,
                             kwonlyargs=args.kwonlyargs, kw_defaults=args.kw_defaults, kwarg=args.kwarg,
                             defaults=args.defaults)
    try:
        return f"({ast.unparse(args)})"
    except Exception:
        return "(...)"


def _is_property(node: ast.FunctionDef) -> bool:
    return any(isinstance(d, ast.Name) and d.id == "property" for d in node.decorator_list)


def _body_without_docstring(node: ast.FunctionDef, source_lines: list[str]) -> tuple[str, int, int]:
    start = node.lineno
    body_start = node.body[0].lineno
    if ast.get_docstring(node) and len(node.body) > 1:
        body_start = node.body[1].lineno
    elif ast.get_docstring(node):
        return "", start, node.end_lineno
    header = source_lines[start - 1 : node.body[0].lineno - 1] or [source_lines[start - 1]]
    body = source_lines[body_start - 1 : node.end_lineno]
    if len(body) > MAX_SOURCE_LINES:
        body = body[:MAX_SOURCE_LINES] + ["    # ... (truncated)"]
    return "\n".join(header + body), start, node.end_lineno


class CodeParser:
    def __init__(self, src_root: Path, api: PublicAPI, version: str, docs_url: str, repo: str,
                 max_words: int = 300, include_source: bool = True):
        self.src_root = src_root
        self.api = api
        self.version = version
        self.docs_url = docs_url
        self.repo = repo
        self.max_words = max_words
        self.include_source = include_source
        self._ids: dict[str, int] = {}

    # ---- helpers ----
    def _id(self, base: str) -> str:
        n = self._ids.get(base, 0)
        self._ids[base] = n + 1
        return base if n == 0 else f"{base}~{n}"

    def github_url(self, rel: Path, start: int, end: int) -> str:
        return f"https://github.com/{self.repo}/blob/{self.version}/{rel.as_posix()}#L{start}-L{end}"

    def api_url(self, public: str, anchor: str | None = None) -> str:
        url = f"{self.docs_url}/modules/generated/{public}.html"
        return f"{url}#{anchor}" if anchor else url

    def _doc_chunks(self, *, public: str, kind: str, signature: str, doc: str, symbols: list[str],
                    rel: Path, start: int, end: int, url: str, short: str) -> list[Chunk]:
        """One chunk per docstring section; long sections are split at item boundaries."""
        chunks = []
        header = f"{public}{signature}  [{kind}]"
        for section, text in split_docstring(doc):
            if section in ("Parameters", "Attributes", "Returns", "Yields", "Raises", "Other Parameters"):
                pieces = split_by_words(split_items(text), self.max_words)
            else:
                pieces = split_by_words(re.split(r"\n\s*\n", text), self.max_words)
            for i, piece in enumerate(pieces, start=1):
                part = f" ({i}/{len(pieces)})" if len(pieces) > 1 else ""
                title = f"{short} · {section}{part}"
                chunks.append(Chunk(
                    id=self._id(f"code::{public}::{section}::{i}"),
                    source_type="code",
                    title=title,
                    text=f"{header}\n{section}{part}:\n{piece}",
                    url=url,
                    symbols=symbols,
                    path=rel.as_posix(),
                    meta={"kind": kind, "section": section, "public": public,
                          "github_url": self.github_url(rel, start, end)},
                ))
        if not chunks:   # no docstring: still index the signature
            chunks.append(Chunk(
                id=self._id(f"code::{public}::signature"), source_type="code", title=short,
                text=header, url=url, symbols=symbols, path=rel.as_posix(),
                meta={"kind": kind, "section": "Signature", "public": public,
                      "github_url": self.github_url(rel, start, end)},
            ))
        return chunks

    def _source_chunk(self, node: ast.FunctionDef, public: str, short: str, rel: Path,
                      source_lines: list[str], symbols: list[str]) -> list[Chunk]:
        code, start, end = _body_without_docstring(node, source_lines)
        if not code or len(code.splitlines()) < 3:
            return []
        gh = self.github_url(rel, start, end)
        return [Chunk(
            id=self._id(f"code::{public}::source"),
            source_type="code",
            title=f"{short} · source code",
            text=f"{public} source code ({rel.as_posix()}, lines {start}-{end}):\n{code}",
            url=gh, symbols=symbols, path=rel.as_posix(),
            meta={"kind": "source", "section": "Source", "public": public, "github_url": gh},
        )]

    # ---- main ----
    def parse_file(self, path: Path, rel: Path) -> list[Chunk]:
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []
        lines = source.splitlines()
        module = module_name(rel)
        chunks: list[Chunk] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                public = self.api.public_path(module, node.name)
                if not public:
                    continue
                symbols = [node.name, public]
                chunks += self._doc_chunks(
                    public=public, kind="function", signature=signature_of(node),
                    doc=ast.get_docstring(node) or "", symbols=symbols, rel=rel,
                    start=node.lineno, end=node.end_lineno, url=self.api_url(public), short=node.name)
                if self.include_source:
                    chunks += self._source_chunk(node, public, node.name, rel, lines, symbols)

            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                public = self.api.public_path(module, node.name)
                if not public:
                    continue
                cls_symbols = [node.name, public]
                chunks += self._doc_chunks(
                    public=public, kind="class", signature=signature_of(node),
                    doc=ast.get_docstring(node) or "", symbols=cls_symbols, rel=rel,
                    start=node.lineno, end=node.end_lineno, url=self.api_url(public), short=node.name)
                for item in node.body:
                    if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) or item.name.startswith("_"):
                        continue
                    kind = "property" if _is_property(item) else "method"
                    qual = f"{public}.{item.name}"
                    short = f"{node.name}.{item.name}"
                    m_symbols = [node.name, public, short]
                    doc = ast.get_docstring(item) or ""
                    if doc:
                        chunks += self._doc_chunks(
                            public=qual, kind=kind, signature=signature_of(item), doc=doc,
                            symbols=m_symbols, rel=rel, start=item.lineno, end=item.end_lineno,
                            url=self.api_url(public, anchor=qual), short=short)
                    if self.include_source and kind == "method":
                        chunks += self._source_chunk(item, qual, short, rel, lines, m_symbols)
        return chunks

    def parse(self) -> list[Chunk]:
        chunks: list[Chunk] = []
        for path, rel in iter_package_files(self.src_root):
            if path.name == "__init__.py" or words(path.read_text(encoding="utf-8")) == 0:
                continue
            chunks += self.parse_file(path, rel)
        return chunks
