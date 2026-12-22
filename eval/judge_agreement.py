"""How much can you trust the LLM judge? Grade a sample yourself and compare.

    python -m eval.judge_agreement eval/results/<run>/nobluff_per_question.csv --n 30

Report the agreement next to any judged accuracy, e.g. "judged accuracy 81%
(the judge agreed with my own grading on 27/30 = 90% of a random sample)".
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


def main(argv=None, input_fn=input) -> float | None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rows = [r for r in csv.DictReader(args.csv.open(encoding="utf-8")) if r["judge_used"] == "True"]
    if not rows:
        print("No judged rows in this file (judging is used for questions without must_include facts).")
        return None
    random.Random(args.seed).shuffle(rows)
    sample = rows[: args.n]
    agree = graded = 0
    both = {("True", "y"): 0, ("True", "n"): 0, ("False", "y"): 0, ("False", "n"): 0}
    for i, r in enumerate(sample, start=1):
        print("=" * 80)
        print(f"[{i}/{len(sample)}] QUESTION: {r['question']}\n\nANSWER:\n{r['answer']}\n")
        you = input_fn("Is this answer correct? [y]es / [n]o / [s]kip / [q]uit > ").strip().lower()
        if you == "q":
            break
        if you not in ("y", "n"):
            continue
        graded += 1
        both[(r["correct"], you)] += 1
        agree += (r["correct"] == "True") == (you == "y")
    if not graded:
        return None
    rate = agree / graded
    print(f"\nThe judge agreed with you on {agree}/{graded} answers ({rate:.0%}).")
    print(f"Judge correct & you correct: {both[('True', 'y')]}, judge correct & you wrong: {both[('True', 'n')]}, "
          f"judge wrong & you correct: {both[('False', 'y')]}, both wrong: {both[('False', 'n')]}")
    return rate


if __name__ == "__main__":
    main()
