"""Catch mistakes in a test set before they look like model failures.

    python -m eval.validate_dataset eval/datasets/handwritten.jsonl

Checks: every symbol is a real scikit-learn name (via the installed library), every
must_include fact appears in at least one indexed chunk about that symbol, trap
questions are marked answerable=false, and there are enough traps.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from app.checker import APIChecker
from app.config import get_settings
from app.schema import read_chunks
from eval.metrics import contains_fact, load_dataset


def validate(dataset: Path, chunks_file: Path | None = None, checker: APIChecker | None = None) -> list[str]:
    items = load_dataset(dataset)
    checker = checker or APIChecker()
    problems: list[str] = []
    by_symbol: dict[str, list[str]] = {}
    if chunks_file and chunks_file.exists():
        for c in read_chunks(chunks_file):
            for sym in c.symbols:
                by_symbol.setdefault(sym.rsplit(".", 1)[-1].lower(), []).append(c.text)
    else:
        problems.append("(index not built, so facts weren't checked against the sources; run python -m ingest.build_index)")

    for it in items:
        for sym in it.symbols:
            if sym.rsplit(".", 1)[-1] not in checker.registry:
                problems.append(f"{it.id}: symbol {sym!r} is not a public scikit-learn {checker.version} name")
        if not it.answerable:
            continue
        if not it.must_include and it.source != "stackoverflow":
            problems.append(f"{it.id}: no must_include facts, so it can only be scored by the LLM judge")
        if not it.symbols:
            continue   # retrieval can't be scored, but that's allowed (e.g. glossary concepts)
        if by_symbol:
            texts = [t for s in it.symbols for t in by_symbol.get(s.rsplit(".", 1)[-1].lower(), [])]
            if not texts:
                problems.append(f"{it.id}: no indexed chunk is tagged with {it.symbols}")
            for fact in it.must_include:
                if texts and not any(contains_fact(t, fact) for t in texts):
                    problems.append(f"{it.id}: fact {fact!r} not found in any chunk about {it.symbols}")

    n = len(items)
    traps = sum(not i.answerable for i in items)
    print(f"{dataset.name}: {n} questions ({n - traps} answerable, {traps} traps) · "
          + ", ".join(f"{t}={k}" for t, k in sorted(Counter(i.type for i in items).items())))
    if n and traps / n < 0.15 and items[0].source != "stackoverflow":
        problems.append(f"only {traps} trap questions; aim for 15-25% so trap accuracy means something")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, nargs="?", default=Path("eval/datasets/handwritten.jsonl"))
    args = ap.parse_args(argv)
    problems = validate(args.dataset, get_settings().chunks_file())
    for p in problems:
        print("  ⚠", p)
    print("OK, no problems found." if not problems else f"{len(problems)} problem(s) found.")
    return 1 if any(not p.startswith("(") for p in problems) else 0


if __name__ == "__main__":
    sys.exit(main())
