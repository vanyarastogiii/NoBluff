"""NoBluff from the terminal: handy for quick checks without the UI.

    python scripts/cli.py search "Does KFold shuffle by default?"   # see retrieved sources and scores (no LLM)
    python scripts/cli.py ask "Does KFold shuffle by default?"      # full answer
    python scripts/cli.py check "KMeans(n_cluster=3)"               # only the made-up API checker
"""
from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["search", "ask", "check"])
    ap.add_argument("text")
    args = ap.parse_args()

    if args.command == "check":
        from app.checker import APIChecker
        issues = APIChecker().check_text(f"```\n{args.text}\n```")
        print("\n".join(f"- {i.render()}" for i in issues) or "No made-up scikit-learn APIs found.")
        return

    from app.rag import build_nobluff
    nb = build_nobluff(get_settings(), with_llm=args.command == "ask")
    if args.command == "search":
        r = nb.retriever.search(args.text)
        print(f"Gate: {'PASS' if nb.retriever.passes_gate(r) else 'REFUSE'} (score {nb.retriever.gate_score(r)})")
        for i, h in enumerate(r.hits, 1):
            scores = f"rerank={h.rerank:.2f} " if h.rerank is not None else ""
            scores += f"cos={h.similarity:.3f} " if h.similarity is not None else ""
            scores += f"bm25={h.bm25:.1f}" if h.bm25 is not None else ""
            print(f"\n[{i}] {h.chunk.badge} {h.chunk.title}\n    {h.chunk.url}\n    {scores}")
            print(textwrap.indent(textwrap.shorten(h.chunk.text, 300), "    "))
        return

    a = nb.answer(args.text)
    for issue in a.question_issues:
        print(f"⚠ {issue.render()}")
    print("\n" + a.answer + "\n")
    for c in a.citations:
        print(f"  [{c.n}] {c.badge} {c.title}\n      {c.url}")
    if a.draft_issues:
        print(f"\n🛡️ Fixed made-up APIs in the first draft: {', '.join(i.name for i in a.draft_issues)}")
    for issue in a.api_issues:
        print(f"⚠ Still wrong: {issue.render()}")
    print(f"\n({a.timings_ms['total']} ms, refused={a.refused} {a.refusal_reason or ''})")


if __name__ == "__main__":
    main()
