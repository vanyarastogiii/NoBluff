"""Work out scikit-learn's public API from its source code, and find API names in text.

Why: a function is usually *defined* in a private module (sklearn/model_selection/_split.py)
but *used* via a public path (sklearn.model_selection.train_test_split). Citations and
doc links should use the public path, and each chunk records which API names it is about
(its "symbols"), which the evaluation uses to check retrieval.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

SKIP_DIR_PARTS = {"tests", "externals", "_build_utils", "__pycache__"}


def iter_package_files(src_root: Path, package: str = "sklearn"):
    """All .py files of the package, minus tests and vendored code."""
    for path in sorted((src_root / package).rglob("*.py")):
        rel = path.relative_to(src_root)
        if SKIP_DIR_PARTS & set(rel.parts) or path.name in {"conftest.py", "setup.py"}:
            continue
        yield path, rel


def module_name(rel: Path) -> str:
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def is_public_module(module: str) -> bool:
    return not any(p.startswith("_") for p in module.split("."))


def _all_names(tree: ast.Module) -> list[str] | None:
    names: list[str] | None = None
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            targets = [node.target.id]
        if "__all__" in targets and isinstance(node.value, (ast.List, ast.Tuple)):
            vals = [e.value for e in node.value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
            names = (names or []) + vals
    return names


class PublicAPI:
    """Maps where things are defined to where users import them from."""

    def __init__(self, exports: dict[str, list[str]]):
        # "sklearn.model_selection._split.train_test_split" -> ["sklearn.model_selection.train_test_split"]
        self.exports = exports
        self.public_paths: set[str] = {p for paths in exports.values() for p in paths}
        self.by_short: dict[str, set[str]] = {}
        for p in self.public_paths:
            self.by_short.setdefault(p.rsplit(".", 1)[-1], set()).add(p)

    @classmethod
    def from_source(cls, src_root: Path, package: str = "sklearn") -> "PublicAPI":
        exports: dict[str, list[str]] = {}
        for path, rel in iter_package_files(src_root, package):
            if path.name != "__init__.py":
                continue
            pkg = module_name(rel)
            if not is_public_module(pkg):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            allowed = _all_names(tree)
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or node.module is None and node.level == 0:
                    continue
                if node.level:   # relative import: from ._split import KFold
                    base = pkg.split(".")
                    base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
                    source_mod = ".".join(base + ([node.module] if node.module else []))
                else:
                    source_mod = node.module
                if not source_mod.startswith(package):
                    continue
                for alias in node.names:
                    exported = alias.asname or alias.name
                    if exported.startswith("_") or (allowed is not None and exported not in allowed):
                        continue
                    exports.setdefault(f"{source_mod}.{alias.name}", []).append(f"{pkg}.{exported}")
        return cls(exports)

    def public_path(self, module: str, name: str) -> str | None:
        """Best public path for `name` defined in `module`, or None if it's internal."""
        candidates = list(self.exports.get(f"{module}.{name}", []))
        if candidates and is_public_module(module):
            candidates.append(f"{module}.{name}")   # e.g. sklearn.base.clone, documented there
        if candidates:
            # prefer the export closest to where it's defined: sklearn.base.clone over sklearn.clone
            return max(candidates, key=lambda p: (_common_prefix(p, module), -len(p)))
        if is_public_module(module) and not name.startswith("_"):
            return f"{module}.{name}"
        return None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sorted(self.public_paths), indent=0))

    @staticmethod
    def load_names(path: Path) -> list[str]:
        return json.loads(path.read_text())


def _common_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a.split("."), b.split(".")):
        if x != y:
            break
        n += 1
    return n


# --------------------------------------------------------------------------- #
# Finding API names in text
# --------------------------------------------------------------------------- #
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_CODE_SPAN = re.compile(r"``(.+?)``|`([^`\n]+)`")
_FENCE = re.compile(r"```.*?```", re.DOTALL)


def is_distinctive(name: str) -> bool:
    """Names safe to spot in plain prose: snake_case or CamelCase, not plain words like 'scale'."""
    short = name.rsplit(".", 1)[-1]
    return "_" in short.strip("_") or any(c.isupper() for c in short[1:])


def find_symbols(text: str, short_names: set[str] | dict, code: bool = False) -> list[str]:
    """Return the scikit-learn short names mentioned in `text`.

    Inside code (code=True, backtick spans, fenced blocks) any known name counts.
    In plain prose only distinctive names count, so "we shuffle the data" doesn't
    tag the chunk with sklearn.utils.shuffle.
    """
    found: dict[str, None] = {}

    def scan(fragment: str, in_code: bool):
        for ident in _IDENT.findall(fragment):
            for part in {ident.rsplit(".", 1)[-1], ident}:
                short = part.rsplit(".", 1)[-1]
                if short in short_names and (in_code or is_distinctive(short)):
                    found[short] = None

    if code:
        scan(text, True)
        return list(found)
    for block in _FENCE.findall(text):
        scan(block, True)
    prose = _FENCE.sub(" ", text)
    for a, b in _CODE_SPAN.findall(prose):
        scan(a or b, True)
    scan(_CODE_SPAN.sub(" ", prose), False)
    return list(found)


def words(text: str) -> int:
    return len(text.split())


def split_by_words(paragraphs: list[str], max_words: int) -> list[str]:
    """Greedily pack paragraphs into pieces of at most max_words (a huge paragraph is cut)."""
    pieces, current, count = [], [], 0
    for para in paragraphs:
        n = words(para)
        if n > max_words:   # cut an oversized paragraph on word boundaries
            if current:
                pieces.append("\n\n".join(current))
                current, count = [], 0
            toks = para.split(" ")
            for i in range(0, len(toks), max_words):
                pieces.append(" ".join(toks[i : i + max_words]))
            continue
        if count + n > max_words and current:
            pieces.append("\n\n".join(current))
            current, count = [], 0
        current.append(para)
        count += n
    if current:
        pieces.append("\n\n".join(current))
    return [p for p in pieces if p.strip()]
