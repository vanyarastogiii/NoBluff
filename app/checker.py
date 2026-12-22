"""NoBluff's signature feature: catch made-up scikit-learn APIs.

LLMs often invent functions (`sklearn.auto_tune`), parameters
(`RandomForestClassifier(learning_rate=0.1)`), methods (`model.fit(X, y, epochs=10)`)
or old import paths (`from sklearn.cross_validation import ...`). Prose can't be
fact-checked automatically, but code can: we parse every code snippet with Python's
`ast` module and check each scikit-learn name, parameter and method against the
*installed* library using `importlib` and `inspect.signature`.

Only names that resolve to scikit-learn are checked. Your own variables and other
libraries are ignored, so the checker doesn't cry wolf.
"""
from __future__ import annotations

import ast
import difflib
import importlib
import inspect
import re
from dataclasses import asdict, dataclass, field
from functools import cached_property

_FENCE = re.compile(r"```[a-zA-Z0-9]*\n?(.*?)```", re.DOTALL)
_INLINE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")
_DOTTED = re.compile(r"\bsklearn(?:\.[A-Za-z_]\w*)+")
_CALL = re.compile(r"\b[A-Za-z_][\w.]*\([^()\n]*\)")
_FITTED_ATTR = re.compile(r"^\s*(\w+_)\s*:", re.MULTILINE)


@dataclass
class APIIssue:
    kind: str            # missing | wrong_import | bad_param | missing_method
    name: str            # what was wrong, e.g. "RandomForestClassifier(learning_rate=...)"
    message: str
    suggestions: list[str] = field(default_factory=list)

    def render(self) -> str:
        if self.suggestions:
            return f"{self.message} Did you mean {', '.join(f'`{s}`' for s in self.suggestions)}?"
        return self.message

    def to_dict(self) -> dict:
        return asdict(self)


class _Missing:
    def __init__(self, resolved: str, missing: str, parent=None):
        self.resolved, self.missing, self.parent = resolved, missing, parent


class APIChecker:
    def __init__(self, package: str = "sklearn"):
        self.package = package
        self.module = importlib.import_module(package)
        self.version = getattr(self.module, "__version__", "?")

    # ------------------------------------------------------------------ #
    # What exists
    # ------------------------------------------------------------------ #
    @cached_property
    def registry(self) -> dict[str, list[str]]:
        """Short public name -> full public paths, e.g. 'KFold' -> ['sklearn.model_selection.KFold']."""
        reg: dict[str, list[str]] = {}
        for sub in getattr(self.module, "__all__", []):
            full = f"{self.package}.{sub}"
            try:
                mod = importlib.import_module(full)
            except Exception:
                if hasattr(self.module, sub):
                    reg.setdefault(sub, []).append(full)
                continue
            reg.setdefault(sub, []).append(full)   # the submodule itself
            names = getattr(mod, "__all__", None) or [n for n in dir(mod) if not n.startswith("_")]
            for name in names:
                reg.setdefault(name, []).append(f"{full}.{name}")
        return reg

    def resolve(self, dotted: str):
        """The object at a dotted path, or a _Missing saying which part doesn't exist."""
        parts = dotted.split(".")
        if parts[0] != self.package:
            return _Missing("", dotted)
        obj, i = None, len(parts)
        for i in range(len(parts), 0, -1):
            try:
                obj = importlib.import_module(".".join(parts[:i]))
                break
            except ImportError:
                continue
            except Exception:
                return _Missing(".".join(parts[:i - 1]), ".".join(parts[:i]))
        if obj is None:
            return _Missing("", dotted)
        for j in range(i, len(parts)):
            if not hasattr(obj, parts[j]):
                return _Missing(".".join(parts[:j]), parts[j], parent=obj)
            obj = getattr(obj, parts[j])
        return obj

    def close_names(self, name: str, candidates, n: int = 3, cutoff: float = 0.75) -> list[str]:
        return difflib.get_close_matches(name, list(candidates), n=n, cutoff=cutoff)

    def suggest_paths(self, short: str) -> list[str]:
        if short in self.registry:
            return self.registry[short][:2]
        return [p for name in self.close_names(short, self.registry) for p in self.registry[name][:1]]

    @staticmethod
    def params_of(obj) -> tuple[list[str], bool] | None:
        """(parameter names, accepts **kwargs) or None if no signature is available."""
        try:
            sig = inspect.signature(obj)
        except (TypeError, ValueError):
            return None
        names = [p.name for p in sig.parameters.values() if p.name not in ("self", "cls")]
        has_kwargs = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
        return names, has_kwargs

    @staticmethod
    def has_member(cls, name: str) -> bool:
        if hasattr(cls, name):
            return True
        # fitted attributes like coef_ only exist after .fit(); they're listed in the docstring
        return name.endswith("_") and re.search(rf"^\s*{re.escape(name)}\s*:", cls.__doc__ or "", re.M) is not None

    @staticmethod
    def members_of(cls) -> list[str]:
        return [n for n in dir(cls) if not n.startswith("_")] + _FITTED_ATTR.findall(cls.__doc__ or "")

    # ------------------------------------------------------------------ #
    # Checking
    # ------------------------------------------------------------------ #
    def check_code(self, code: str) -> list[APIIssue]:
        tree = _parse_leniently(code)
        if tree is None:
            return []
        visitor = _Visitor(self, tree)
        visitor.visit(tree)
        return _dedupe(visitor.issues)

    def check_text(self, text: str, is_question: bool = False) -> list[APIIssue]:
        """Check every code block and inline code span in a piece of markdown."""
        issues: list[APIIssue] = []
        for block in _FENCE.findall(text):
            issues += self.check_code(block)
        prose = _FENCE.sub(" ", text)
        spans = _INLINE.findall(prose)
        for span in spans:
            if "(" in span or "sklearn" in span or "=" in span or "." in span:
                issues += self.check_code(span)
            elif is_question:
                issues += self._check_bare_name(span.strip())
        if is_question:   # people often write code in questions without backticks
            plain = _INLINE.sub(" ", prose)
            for ref in _DOTTED.findall(plain) + _CALL.findall(plain):
                issues += self.check_code(ref)
        return _dedupe(issues)

    def _check_bare_name(self, name: str) -> list[APIIssue]:
        """A lone name in backticks: flag only near-misses of real names (likely typos)."""
        if not re.fullmatch(r"[A-Za-z_]\w{5,}", name) or name in self.registry:
            return []
        close = self.close_names(name, self.registry, n=2, cutoff=0.88)
        if not close:
            return []
        return [APIIssue("missing", name, f"`{name}` does not exist in scikit-learn {self.version}.",
                         [self.registry[c][0] for c in close])]


def _parse_leniently(code: str) -> ast.Module | None:
    code = code.strip()
    if not code:
        return None
    try:
        return ast.parse(code)
    except SyntaxError:
        pass
    # doctest style: keep only the code lines
    lines = []
    for line in code.splitlines():
        s = line.strip()
        if s.startswith(">>> ") or s.startswith("... "):
            lines.append(s[4:])
        elif s in (">>>", "..."):
            continue
    try:
        return ast.parse("\n".join(lines)) if lines else None
    except SyntaxError:
        pass
    # last resort: keep the lines that parse on their own
    good = []
    for line in code.splitlines():
        try:
            ast.parse(line.strip())
            good.append(line.strip())
        except SyntaxError:
            continue
    try:
        return ast.parse("\n".join(good)) if good else None
    except SyntaxError:
        return None


def _dedupe(issues: list[APIIssue]) -> list[APIIssue]:
    seen, out = set(), []
    for i in issues:
        key = (i.kind, i.name)
        if key not in seen:
            seen.add(key)
            out.append(i)
    return out


def _chain(node) -> list[str] | None:
    """a.b.c -> ['a', 'b', 'c'] when the chain is made only of names."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return [node.id] + parts[::-1]
    return None


class _Visitor(ast.NodeVisitor):
    def __init__(self, checker: APIChecker, tree: ast.Module):
        self.c = checker
        self.pkg = checker.package
        self.issues: list[APIIssue] = []
        self.env: dict[str, str] = {}        # local name -> sklearn dotted path
        self.instances: dict[str, object] = {}  # variable -> sklearn class it holds
        # names the snippet defines itself are never treated as sklearn names
        self.user_names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        self.user_names |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        for n in ast.walk(tree):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                mod = getattr(n, "module", None) or ""
                for a in n.names:
                    if not (mod.startswith(self.pkg) or a.name.startswith(self.pkg)):
                        self.user_names.add(a.asname or a.name.split(".")[0])

    # ---- helpers ----
    def _add(self, kind, name, message, suggestions=None):
        self.issues.append(APIIssue(kind, name, message, suggestions or []))

    def _path_of_name(self, name: str) -> str | None:
        if name in self.env:
            return self.env[name]
        if name == self.pkg and name not in self.user_names:
            return self.pkg                    # "sklearn.something" written without an import
        if name not in self.user_names and name in self.c.registry:
            return self.c.registry[name][0]   # used without importing it, e.g. in a question
        return None

    def _resolve_expr(self, node):
        """Resolve a Name/Attribute to a sklearn object (reporting nothing)."""
        chain = _chain(node)
        if not chain:
            return None
        base = self._path_of_name(chain[0])
        if base is None:
            return None
        obj = self.c.resolve(".".join([base] + chain[1:]))
        return None if isinstance(obj, _Missing) else obj

    def _class_of(self, node):
        """The sklearn class an expression evaluates to: a variable or a direct constructor call."""
        if isinstance(node, ast.Name) and node.id in self.instances:
            return self.instances[node.id]
        if isinstance(node, ast.Call):
            obj = self._resolve_expr(node.func)
            if inspect.isclass(obj):
                return obj
        return None

    def _check_kwargs(self, call: ast.Call, obj, label: str):
        info = self.c.params_of(obj)
        if info is None:
            return
        params, has_kwargs = info
        if has_kwargs:
            return
        for kw in call.keywords:
            if kw.arg and kw.arg not in params:
                self._add("bad_param", f"{label}({kw.arg}=...)",
                          f"`{label}` has no parameter `{kw.arg}` in scikit-learn {self.c.version}.",
                          self.c.close_names(kw.arg, params, cutoff=0.6))

    # ---- imports ----
    def visit_Import(self, node: ast.Import):
        for a in node.names:
            if a.name.split(".")[0] != self.pkg:
                continue
            obj = self.c.resolve(a.name)
            if isinstance(obj, _Missing):
                self._add("missing", a.name, f"Module `{a.name}` does not exist in scikit-learn {self.c.version}.",
                          self.c.suggest_paths(a.name.rsplit(".", 1)[-1]))
            self.env[a.asname or a.name.split(".")[0]] = a.name if a.asname else self.pkg

    def visit_ImportFrom(self, node: ast.ImportFrom):
        mod = node.module or ""
        if node.level or mod.split(".")[0] != self.pkg:
            return
        for a in node.names:
            if a.name == "*":
                continue
            full = f"{mod}.{a.name}"
            obj = self.c.resolve(full)
            local = a.asname or a.name
            if isinstance(obj, _Missing):
                right = self.c.registry.get(a.name)
                if right:   # exists, but somewhere else (often an old import path)
                    self._add("wrong_import", full, f"`{a.name}` is not in `{mod}` in scikit-learn {self.c.version}; "
                              f"import it from `{right[0].rsplit('.', 1)[0]}`.", right[:1])
                    self.env[local] = right[0]
                else:
                    self._add("missing", full, f"`{full}` does not exist in scikit-learn {self.c.version}.",
                              self.c.suggest_paths(a.name))
            else:
                self.env[local] = full

    # ---- assignments: remember which variables hold which estimator ----
    def visit_Assign(self, node: ast.Assign):
        cls = self._class_of(node.value)
        self.generic_visit(node)
        for t in node.targets:
            if isinstance(t, ast.Name):
                if cls is not None:
                    self.instances[t.id] = cls
                else:
                    self.instances.pop(t.id, None)

    # ---- calls: check keyword arguments ----
    def visit_Call(self, node: ast.Call):
        func = node.func
        obj = self._resolve_expr(func)
        if obj is not None and callable(obj):
            self._check_kwargs(node, obj, ".".join(_chain(func) or ["?"]))
        elif isinstance(func, ast.Attribute):
            cls = self._class_of(func.value)
            if cls is not None and hasattr(cls, func.attr):
                self._check_kwargs(node, getattr(cls, func.attr), f"{cls.__name__}.{func.attr}")
        self.generic_visit(node)

    # ---- attributes: check that names, methods and fitted attributes exist ----
    def visit_Attribute(self, node: ast.Attribute):
        chain = _chain(node)
        if chain:
            root = chain[0]
            if root in self.instances:                       # model.fit_transfrom
                cls = self.instances[root]
                if not self.c.has_member(cls, chain[1]):
                    self._add("missing_method", f"{cls.__name__}.{chain[1]}",
                              f"`{cls.__name__}` has no method or attribute `{chain[1]}` in scikit-learn {self.c.version}.",
                              self.c.close_names(chain[1], self.c.members_of(cls), cutoff=0.7))
                return
            base = self._path_of_name(root)
            if base is not None:                              # sklearn.metrics.f1score
                dotted = ".".join([base] + chain[1:])
                obj = self.c.resolve(dotted)
                if isinstance(obj, _Missing):
                    shown = ".".join(chain[: chain.index(obj.missing) + 1]) if obj.missing in chain else dotted
                    cands = [n for n in dir(obj.parent) if not n.startswith("_")] if obj.parent is not None else []
                    sugg = [f"{obj.resolved}.{n}" for n in self.c.close_names(obj.missing, cands)] or \
                        self.c.suggest_paths(obj.missing)
                    self._add("missing", shown, f"`{shown}` does not exist in scikit-learn {self.c.version}.", sugg)
            return
        cls = self._class_of(node.value)                      # RandomForestClassifier().predikt
        if cls is not None and not self.c.has_member(cls, node.attr):
            self._add("missing_method", f"{cls.__name__}.{node.attr}",
                      f"`{cls.__name__}` has no method or attribute `{node.attr}` in scikit-learn {self.c.version}.",
                      self.c.close_names(node.attr, self.c.members_of(cls), cutoff=0.7))
        self.generic_visit(node)
