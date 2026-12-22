"""Run the example code from an answer, to prove it actually works.

The API checker proves every name exists. This goes one step further: it runs the
answer's code on a small sample dataset and reports one of

    ok          the code ran without errors (its printed output is shown)
    error       it crashed, e.g. a wrong parameter value or shape mismatch
    needs_data  it uses the user's own data (df, corpus...), so it can't run here
    timeout     it took too long
    skipped     it isn't safe or possible to run automatically (see the reason)

Running model-written code is risky, so it's done defensively:
1. Static checks first: only imports from an allowlist (sklearn, numpy, scipy,
   pandas, matplotlib, a few standard modules); no file, network or OS access;
   no exec/eval/open/getattr; no dunder tricks (__class__, __builtins__ ...).
2. A separate Python process (`-I`, isolated mode) in an empty temp folder,
   with a timeout, secrets removed from the environment and, on Linux/macOS,
   CPU, memory and file-size limits.
This is defence in depth, not a perfect sandbox. If you deploy publicly, keep it
on only with these checks, or set RUN_CODE=false.
"""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

SAFE_MODULES = {"sklearn", "numpy", "scipy", "pandas", "matplotlib", "math", "statistics", "random",
                "itertools", "collections", "functools", "warnings", "time", "pprint", "typing", "dataclasses"}
BLOCKED_SUBMODULES = ("scipy.io", "numpy.ctypeslib", "numpy.f2py", "numpy.distutils", "pandas.io")
BLOCKED_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars",
                 "getattr", "setattr", "delattr", "breakpoint", "exit", "quit", "memoryview", "help"}
# names that read/write files, touch the network or the OS (checked as attributes AND as imported names)
BLOCKED_ATTRS = {
    "save", "savez", "savez_compressed", "savetxt", "load", "loads", "loadtxt", "fromfile", "tofile", "genfromtxt",
    "memmap", "ctypes", "npyio", "DataSource", "io", "system", "popen", "savefig", "imsave", "dump", "dumps",
    "to_csv", "to_pickle", "to_parquet", "to_excel", "to_json", "to_hdf", "to_sql", "to_feather", "to_html",
    "to_latex", "to_stata", "to_clipboard", "to_xml", "to_orc", "ExcelWriter", "HDFStore",
    "load_files", "load_svmlight_file", "load_svmlight_files", "dump_svmlight_file", "get_data_home", "clear_data_home",
}
BLOCKED_ATTR_PREFIXES = ("read_", "fetch_", "__")

PRELUDE = """\
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.datasets import make_classification as _nb_make
X, y = _nb_make(n_samples=120, n_features=6, n_informative=4, random_state=0)
from sklearn.model_selection import train_test_split as _nb_split
X_train, X_test, y_train, y_test = _nb_split(X, y, random_state=0)
"""
SAMPLE_NAMES = {"X", "y", "X_train", "X_test", "y_train", "y_test", "np"}

_FENCE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
_SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.IGNORECASE)


@dataclass
class RunResult:
    status: str               # ok | error | needs_data | timeout | skipped
    message: str
    output: str = ""
    code: str = ""

    @property
    def ran(self) -> bool:
        return self.status in ("ok", "error", "timeout")

    def to_dict(self) -> dict:
        return asdict(self)


def extract_python(text: str) -> str:
    """All Python code blocks of a markdown answer, joined in order ('' if none)."""
    blocks = [code for lang, code in _FENCE.findall(text) if lang.lower() in ("", "python", "py", "python3")]
    cleaned = []
    for b in blocks:
        lines = b.strip().splitlines()
        if any(l.lstrip().startswith(">>>") for l in lines):   # doctest style -> plain code
            lines = [l.lstrip()[4:] for l in lines if l.lstrip().startswith((">>> ", "... "))]
        cleaned.append("\n".join(lines))
    return "\n\n".join(c for c in cleaned if c.strip())


def safety_problem(tree: ast.Module) -> Optional[str]:
    """Why this code must not run, or None if it passes the static checks."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if isinstance(node, ast.ImportFrom) and node.level:
                return "it uses a relative import"
            for name in names:
                if name.split(".")[0] not in SAFE_MODULES:
                    return f"it imports `{name}`, which NoBluff doesn't run automatically"
                if name.startswith(BLOCKED_SUBMODULES):
                    return f"it imports `{name}` (file access)"
            if isinstance(node, ast.ImportFrom):   # from sklearn.datasets import fetch_openml
                for a in node.names:
                    if a.name == "*" or a.name in BLOCKED_ATTRS or a.name.startswith(BLOCKED_ATTR_PREFIXES):
                        return f"it imports `{a.name}` (file, network or system access)"
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_NAMES or node.id.startswith(("__", "fetch_", "read_")):
                return f"it uses `{node.id}`"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return f"it uses `{node.attr}`"
            if node.attr in BLOCKED_ATTRS or node.attr.startswith(BLOCKED_ATTR_PREFIXES):
                return f"it calls `.{node.attr}` (file, network or system access)"
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await)):
            return "it uses constructs NoBluff doesn't run automatically"
    return None


def _missing_imports(tree: ast.Module, registry: dict[str, list[str]]) -> list[str]:
    """Short answers often skip imports: add them for scikit-learn names used bare."""
    defined = set(SAMPLE_NAMES)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            defined |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined.add(node.name)
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in defined \
                and node.id in registry and "." in registry[node.id][0]:
            module, name = registry[node.id][0].rsplit(".", 1)
            lines.append(f"from {module} import {name}")
            defined.add(node.id)
    if any(isinstance(n, ast.Name) and n.id == "pd" for n in ast.walk(tree)) and "pd" not in defined:
        lines.append("import pandas as pd")
    if any(isinstance(n, ast.Name) and n.id == "plt" for n in ast.walk(tree)) and "plt" not in defined:
        lines.append("import matplotlib.pyplot as plt")
    return lines


def _limits():   # runs in the child process on Linux/macOS
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000, 1_000_000))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (3_000_000_000, 3_000_000_000))
    except (ValueError, OSError):
        pass


def _classify(stderr: str) -> tuple[str, str]:
    last = next((l for l in reversed(stderr.strip().splitlines()) if l.strip()), "unknown error")
    m = re.match(r"NameError: name '(\w+)' is not defined", last)
    if m:
        return "needs_data", f"needs your own `{m.group(1)}`, so it couldn't run on sample data"
    if last.startswith(("FileNotFoundError", "PermissionError", "OSError")):
        return "needs_data", "needs a file from your machine"
    last = re.sub(r"^(?:\w+\.)+(\w+(?:Error|Exception|Warning)\b)", r"\1", last)   # drop module path
    return "error", last[:300]


class CodeRunner:
    def __init__(self, registry: Optional[dict[str, list[str]]] = None, timeout: float = 20.0):
        self.registry = registry or {}
        self.timeout = timeout

    def run_answer(self, answer: str) -> Optional[RunResult]:
        code = extract_python(answer)
        return self.run(code) if code else None

    def run(self, code: str) -> RunResult:
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return RunResult("error", f"SyntaxError: {e.msg} (line {e.lineno})", code=code)
        problem = safety_problem(tree)
        if problem:
            return RunResult("skipped", f"Not run automatically because {problem}.", code=code)

        script = PRELUDE + "\n".join(_missing_imports(tree, self.registry)) + "\n\n" + code + "\n"
        env = {k: v for k, v in os.environ.items() if not _SECRET_ENV.search(k)}
        env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MPLBACKEND": "Agg",
                    "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore"})
        with tempfile.TemporaryDirectory(prefix="nobluff_run_", ignore_cleanup_errors=True) as tmp:  # Windows may lock files
            path = Path(tmp) / "snippet.py"
            path.write_text(script, encoding="utf-8")
            try:
                proc = subprocess.run([sys.executable, "-I", str(path)], cwd=tmp, env=env, capture_output=True,
                                      text=True, encoding="utf-8", errors="replace", timeout=self.timeout,
                                      preexec_fn=_limits if os.name == "posix" else None)
            except subprocess.TimeoutExpired:
                return RunResult("timeout", f"Stopped after {self.timeout:.0f} seconds.", code=code)
        output = proc.stdout.strip()[-1500:]
        if proc.returncode == 0:
            return RunResult("ok", "Ran without errors on sample data.", output, code)
        status, message = _classify(proc.stderr)
        return RunResult(status, message, output, code)
