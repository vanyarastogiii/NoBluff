"""Turn 👎 answers from real users into new test questions.

    python -m eval.export_feedback
    -> eval/datasets/feedback_review.jsonl

Each line has the question, NoBluff's answer and what it cited. For each one:
work out the correct answer, fill in "answer", "must_include" and "symbols"
(or mark it "answerable": false if it should have been refused), delete the
"nobluff_answer"/"review" fields, and move it into handwritten.jsonl. Re-run the
evaluation: the failure is now a permanent test, so you'll notice if it ever
comes back. This is how real products improve from user feedback.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import PROJECT_ROOT, get_settings
from app.history import ChatHistory


def export(db: Path, out: Path) -> int:
    if not db.exists():
        print(f"No chat history yet ({db}). Use the app and rate some answers first.")
        return 0
    rows = ChatHistory(db).rated_answers(0)
    existing = set()
    if out.exists():
        existing = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    new = 0
    with out.open("a", encoding="utf-8") as f:
        for r in rows:
            item_id = f"feedback-{r['id']}"
            if item_id in existing or not r["question"]:
                continue
            extra = r["extra"] or {}
            f.write(json.dumps({
                "id": item_id,
                "question": r["question"],
                "answer": "",
                "must_include": [],
                "symbols": [],
                "type": "from_feedback",
                "nobluff_answer": r["answer"],
                "cited": [f"{c['title']} - {c['url']}" for c in extra.get("citations", [])],
                "refused": extra.get("refused", False),
                "review": "TODO: fill answer/must_include/symbols, or set answerable=false; then move to handwritten.jsonl",
            }, ensure_ascii=False) + "\n")
            new += 1
    print(f"{len(rows)} thumbs-down answers found, {new} new ones added to {out}")
    return new


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "eval" / "datasets" / "feedback_review.jsonl")
    args = ap.parse_args(argv)
    export(get_settings().history_db, args.out)


if __name__ == "__main__":
    main()
