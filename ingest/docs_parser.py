"""Turn scikit-learn's documentation (.rst files) into one chunk per section.

The docs are written in reStructuredText. A heading is a line of text underlined
with a row of =, -, ~, ^ ... characters, and the order in which the underline
styles first appear decides the heading level. We split at every heading, clean
the markup into readable text, and link each chunk to its section on
scikit-learn.org.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from app.schema import Chunk
from ingest.symbols import find_symbols, split_by_words, words

DOC_DIRS = ["modules", "computing", "datasets"]
TOP_LEVEL_DOCS = [
    "getting_started", "glossary", "faq", "common_pitfalls", "model_persistence", "install",
    "metadata_routing", "data_transforms", "dispatching", "inspection", "model_selection",
    "supervised_learning", "unsupervised_learning", "visualizations", "presentations",
]
MIN_SECTION_WORDS = 15

_ADORNMENT = re.compile(r"""^([=\-~^"'`#*+.:_])\1{2,}\s*$""")
_DIRECTIVE = re.compile(r"^(\s*)\.\.\s+([\w:-]+)::\s*(.*)$")
_COMMENT_OR_LABEL = re.compile(r"^(\s*)\.\.(\s|$)")
_LABEL = re.compile(r"^\.\.\s+_([^:]+):\s*$")
_ROLE = re.compile(r":(?:[\w-]+:)?[\w-]+:`([^`]+)`")
_LINK = re.compile(r"`([^`<]*?)\s*<[^>]+>`__?")
_SUBSTITUTION = re.compile(r"\|[\w-]+\|")
_OPTION = re.compile(r"^\s+:[\w-]+:.*$")

# directives whose whole block is dropped
DROP = {"image", "figure", "currentmodule", "toctree", "include", "raw", "plot", "only", "contents",
        "meta", "highlight", "testsetup", "testcleanup", "tabularcolumns", "rst-class", "div",
        "sectionauthor", "moduleauthor", "literalinclude", "minigallery", "raw:html"}
# directives whose argument becomes a short label
LABELS = {"note": "Note", "warning": "Warning", "tip": "Tip", "topic": "Topic", "seealso": "See also",
          "versionadded": "Added in version", "versionchanged": "Changed in version",
          "deprecated": "Deprecated since version", "dropdown": "", "rubric": "", "admonition": "",
          "centered": ""}


def make_id(title: str) -> str:
    """The HTML anchor Sphinx/docutils generates for a section title."""
    s = re.sub(r"[^a-z0-9]+", "-", " ".join(title.lower().split()))
    return re.sub(r"^[-0-9]+|-+$", "", s)


def clean_role(inner: str) -> str:
    if inner.endswith(">") and "<" in inner:
        text = inner[: inner.index("<")].strip()
        return text or inner[inner.index("<") + 1 : -1].lstrip("~").rsplit(".", 1)[-1]
    if inner.startswith("~"):
        return inner[1:].rsplit(".", 1)[-1]
    return inner.lstrip("!")


def clean_rst(lines: list[str]) -> str:
    """Strip directives, roles and markup, keeping the readable text and code."""
    out: list[str] = []
    skip_indent: int | None = None
    in_options = False
    for line in lines:
        indent = len(line) - len(line.lstrip())
        if skip_indent is not None:
            if not line.strip() or indent > skip_indent:
                continue
            skip_indent = None
        if in_options:
            if _OPTION.match(line):
                continue
            in_options = False
        m = _DIRECTIVE.match(line)
        if m:
            name, arg = m.group(2).lower(), m.group(3).strip()
            if name in DROP or name.startswith("|"):
                skip_indent = len(m.group(1))
                continue
            label = LABELS.get(name)
            if label is None and name not in ("code-block", "code", "math", "glossary", "autosummary",
                                              "list-table", "doctest", "testcode", "testoutput"):
                label = ""
            text = " ".join(x for x in (label, arg) if x)
            if name == "autosummary":
                text = "Related API:"
            if text:
                out.append(m.group(1) + (text if text.endswith((":", ".")) else text + ":"))
            in_options = True
            continue
        if _COMMENT_OR_LABEL.match(line) and "::" not in line:
            skip_indent = indent   # comments and labels, plus their indented continuation
            continue
        if line.rstrip().endswith("::"):
            line = line.rstrip()[:-2].rstrip() + (":" if line.strip() != "::" else "")
        out.append(line.rstrip())
    text = "\n".join(out)
    # roles and links can wrap onto the next line, so clean them on the joined text
    text = _ROLE.sub(lambda mm: clean_role(" ".join(mm.group(1).split())), text)
    text = _LINK.sub(lambda mm: " ".join(mm.group(1).split()), text)
    text = _SUBSTITUTION.sub("", text).replace("``", "`")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def raw_symbols(lines: list[str], short_names: set[str], current_module: str) -> list[str]:
    """API names from RST roles (:class:`KFold`), ``literals`` and doctest lines."""
    found: dict[str, None] = {}
    text = "\n".join(lines)
    for inner in _ROLE.findall(text):
        target = inner[inner.index("<") + 1 : -1] if inner.endswith(">") and "<" in inner else inner
        short = target.lstrip("~!").rsplit(".", 1)[-1].rstrip("()")
        if short in short_names:
            found[short] = None
    code = "\n".join(l for l in lines if l.strip().startswith((">>>", "...")))
    code += "\n" + "\n".join(re.findall(r"``(.+?)``", text))
    for s in find_symbols(code, short_names, code=True):
        found[s] = None
    for s in find_symbols(text, short_names):   # distinctive names in prose
        found[s] = None
    return list(found)


@dataclass
class Section:
    path: list[str]
    lines: list[str] = field(default_factory=list)
    module: str = ""


def split_sections(lines: list[str]) -> list[Section]:
    styles: list[tuple[str, str]] = []
    titles: list[str] = []
    sections: list[Section] = [Section(path=[])]
    current_module = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^\.\.\s+currentmodule::\s*(\S+)", line)
        if m:
            current_module = m.group(1)
        over = (i + 2 < len(lines) and _ADORNMENT.match(line) and lines[i + 1].strip()
                and _ADORNMENT.match(lines[i + 2]) and lines[i + 2].strip()[0] == line.strip()[0])
        under = (i + 1 < len(lines) and line.strip() and not line.startswith(" ") and not _ADORNMENT.match(line)
                 and _ADORNMENT.match(lines[i + 1]) and len(lines[i + 1].strip()) >= len(line.strip()))
        if over or under:
            title = (lines[i + 1] if over else line).strip()
            style = ("over" if over else "under", (line if over else lines[i + 1]).strip()[0])
            if style not in styles:
                styles.append(style)
            level = styles.index(style)
            titles = titles[:level] + [title]
            sections.append(Section(path=list(titles), module=current_module))
            i += 3 if over else 2
            continue
        sections[-1].lines.append(line)
        i += 1
    return sections


class DocsParser:
    def __init__(self, src_root: Path, short_names: set[str], docs_url: str, max_words: int = 300):
        self.doc_root = src_root / "doc"
        self.short_names = short_names
        self.docs_url = docs_url
        self.max_words = max_words

    def files(self) -> list[Path]:
        files = []
        for d in DOC_DIRS:
            files += sorted((self.doc_root / d).glob("*.rst"))
        files += [self.doc_root / f"{n}.rst" for n in TOP_LEVEL_DOCS if (self.doc_root / f"{n}.rst").exists()]
        return files

    def parse_file(self, path: Path) -> list[Chunk]:
        rel = path.relative_to(self.doc_root)
        page_url = f"{self.docs_url}/{rel.with_suffix('.html').as_posix()}"
        lines = path.read_text(encoding="utf-8").splitlines()
        chunks: list[Chunk] = []
        for s_idx, sec in enumerate(split_sections(lines)):
            body = clean_rst(sec.lines)
            if words(body) < MIN_SECTION_WORDS:
                continue
            sec.path = [_ROLE.sub(lambda mm: clean_role(mm.group(1)), t).replace("``", "") for t in sec.path]
            path_titles = sec.path or [rel.stem.replace("_", " ").title()]
            title = " › ".join(path_titles[-3:])
            anchor = make_id(sec.path[-1]) if len(sec.path) > 1 else ""
            url = f"{page_url}#{anchor}" if anchor else page_url
            symbols = raw_symbols(sec.lines, self.short_names, sec.module)
            pieces = split_by_words(re.split(r"\n\s*\n", body), self.max_words)
            for p_idx, piece in enumerate(pieces, start=1):
                part = f" (part {p_idx}/{len(pieces)})" if len(pieces) > 1 else ""
                chunks.append(Chunk(
                    id=f"docs::{rel.as_posix()}::{s_idx}::{p_idx}",
                    source_type="docs",
                    title=title + part,
                    text=f"{title}{part}\n\n{piece}",
                    url=url,
                    symbols=symbols,
                    path=f"doc/{rel.as_posix()}",
                    meta={"page": rel.as_posix(), "section": sec.path[-1] if sec.path else ""},
                ))
        return chunks

    def parse(self) -> list[Chunk]:
        chunks = []
        for f in self.files():
            chunks += self.parse_file(f)
        return chunks
