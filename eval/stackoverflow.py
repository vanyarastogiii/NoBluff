"""Build the real-question test set from Stack Overflow.

    python -m eval.stackoverflow fetch --n 500          # candidates -> eval/datasets/so_candidates.jsonl
    python -m eval.stackoverflow review                 # keep/drop each one -> eval/datasets/so_eval.jsonl

Uses the Stack Exchange API (free key from stackapps.com; set STACKEXCHANGE_KEY).
Content is CC BY-SA: each item keeps its link, and the README credits Stack Overflow.

IMPORTANT: these questions are a *test set*. Never add Stack Overflow content to
the index, or every score you report is meaningless.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import httpx

from app.config import PROJECT_ROOT, get_settings
from ingest.symbols import find_symbols

API = "https://api.stackexchange.com/2.3"
DATASETS = PROJECT_ROOT / "eval" / "datasets"
CANDIDATES = DATASETS / "so_candidates.jsonl"
OUTPUT = DATASETS / "so_eval.jsonl"
REVIEWED = DATASETS / ".so_reviewed.json"


class _HTMLToText(HTMLParser):
    """Stack Overflow HTML -> markdown-ish text: code blocks fenced, inline code in backticks."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.in_pre = False

    def handle_starttag(self, tag, attrs):
        if tag == "pre":
            self.in_pre = True
            self.out.append("\n```\n")
        elif tag == "code" and not self.in_pre:
            self.out.append("`")
        elif tag in ("p", "div", "br", "h1", "h2", "h3", "blockquote"):
            self.out.append("\n")
        elif tag == "li":
            self.out.append("\n- ")

    def handle_endtag(self, tag):
        if tag == "pre":
            self.in_pre = False
            self.out.append("\n```\n")
        elif tag == "code" and not self.in_pre:
            self.out.append("`")
        elif tag in ("p", "div", "ul", "ol"):
            self.out.append("\n")

    def handle_data(self, data):
        self.out.append(data)


def html_to_text(html: str) -> str:
    p = _HTMLToText()
    p.feed(html or "")
    text = "".join(p.out)
    text = re.sub(r"\n```\n\n*```\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _truncate_words(text: str, n: int) -> str:
    toks = text.split(" ")
    return text if len(text.split()) <= n else " ".join(toks[:n]) + " ..."


def _get(client: httpx.Client, path: str, params: dict) -> dict:
    r = client.get(f"{API}{path}", params=params)
    r.raise_for_status()
    data = r.json()
    if data.get("backoff"):
        time.sleep(int(data["backoff"]))
    return data


def fetch_candidates(n: int, from_date: str, key: str = "", short_names: set[str] | None = None,
                     client: httpx.Client | None = None, tag: str = "scikit-learn") -> list[dict]:
    client = client or httpx.Client(timeout=30, headers={"User-Agent": "nobluff-rag-project"})
    base = {"site": "stackoverflow", "filter": "withbody"}
    if key:
        base["key"] = key
    since = int(datetime.fromisoformat(from_date).replace(tzinfo=timezone.utc).timestamp())
    questions, page = [], 1
    while len(questions) < n:
        data = _get(client, "/search/advanced", {**base, "tagged": tag, "accepted": "True", "sort": "votes",
                                                 "order": "desc", "fromdate": since, "pagesize": 100, "page": page})
        questions += [q for q in data.get("items", []) if q.get("accepted_answer_id")]
        if not data.get("has_more"):
            break
        page += 1
    questions = questions[:n]

    answers: dict[int, dict] = {}
    data: dict = {}
    ids = [q["accepted_answer_id"] for q in questions]
    for i in range(0, len(ids), 100):
        data = _get(client, f"/answers/{';'.join(map(str, ids[i:i + 100]))}", {**base, "pagesize": 100})
        answers.update({a["answer_id"]: a for a in data.get("items", [])})
    if "quota_remaining" in data:
        print(f"Stack Exchange API quota remaining today: {data['quota_remaining']}")

    out = []
    for q in questions:
        a = answers.get(q["accepted_answer_id"])
        if not a:
            continue
        q_text, a_text = html_to_text(q.get("body", "")), html_to_text(a.get("body", ""))
        symbols = find_symbols(f"{q['title']}\n{q_text}\n{a_text}", short_names) if short_names else []
        out.append({
            "id": f"so-{q['question_id']}",
            "title": html_to_text(q["title"]),
            "question_text": q_text,
            "answer_text": a_text,
            "link": q["link"],
            "score": q.get("score", 0),
            "created": datetime.fromtimestamp(q["creation_date"], tz=timezone.utc).date().isoformat(),
            "symbols": symbols,
            "attribution": {"question_by": q.get("owner", {}).get("display_name"),
                            "answer_by": a.get("owner", {}).get("display_name")},
        })
    return out


def to_eval_item(c: dict, key_point: str = "", symbols: list[str] | None = None) -> dict:
    question = c["title"] + "\n\n" + _truncate_words(c["question_text"], 150)
    return {"id": c["id"], "source": "stackoverflow", "type": "stackoverflow", "question": question,
            "answer": _truncate_words(c["answer_text"], 400), "key_point": key_point,
            "symbols": symbols if symbols is not None else c["symbols"], "link": c["link"]}


def review(candidates_path: Path = CANDIDATES, out_path: Path = OUTPUT, input_fn=input) -> int:
    """Interactive: keep only clear questions whose accepted answer still holds for your version."""
    if not candidates_path.exists():
        raise SystemExit("No candidates yet. Run: python -m eval.stackoverflow fetch")
    cands = [json.loads(l) for l in candidates_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    state_path = out_path.parent / REVIEWED.name
    reviewed = set(json.loads(state_path.read_text())) if state_path.exists() else set()
    kept = 0
    todo = [c for c in cands if c["id"] not in reviewed]
    print(f"{len(todo)} candidates to review. Keep a question only if it is clear, about scikit-learn itself, "
          f"and its accepted answer is still right for scikit-learn {get_settings().sklearn_version}.\n")
    with out_path.open("a", encoding="utf-8") as out:
        for i, c in enumerate(todo, start=1):
            print("=" * 80)
            print(f"[{i}/{len(todo)}] {c['title']}   ({c['created']}, score {c['score']})\n{c['link']}\n")
            print("QUESTION:", _truncate_words(c["question_text"], 80), "\n")
            print("ACCEPTED ANSWER:", _truncate_words(c["answer_text"], 100), "\n")
            print("API names found:", ", ".join(c["symbols"]) or "(none)")
            choice = input_fn("[k]eep  [d]rop  [s]kip for now  [q]uit > ").strip().lower()
            if choice == "q":
                break
            if choice == "s":
                continue
            if choice == "k":
                kp = input_fn("Key point of the accepted answer in one line (Enter to skip): ").strip()
                sym = input_fn(f"API names this is about [{', '.join(c['symbols'])}] (Enter keeps them): ").strip()
                symbols = [s.strip() for s in sym.split(",") if s.strip()] if sym else c["symbols"]
                out.write(json.dumps(to_eval_item(c, kp, symbols), ensure_ascii=False) + "\n")
                kept += 1
            reviewed.add(c["id"])
            state_path.write_text(json.dumps(sorted(reviewed)))
    print(f"\nKept {kept} questions this session -> {out_path}")
    return kept


def main(argv=None) -> None:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--n", type=int, default=500)
    f.add_argument("--from-date", default="2021-01-01", help="skip older questions (often outdated)")
    sub.add_parser("review")
    args = ap.parse_args(argv)
    if args.cmd == "fetch":
        names_file = s.index_dir / "api_names.json"
        short = {n.rsplit(".", 1)[-1] for n in json.loads(names_file.read_text())} if names_file.exists() else None
        if short is None:
            print("Tip: run `python -m ingest.build_index` first so API names can be detected automatically.")
        cands = fetch_candidates(args.n, args.from_date, s.stackexchange_key, short)
        DATASETS.mkdir(parents=True, exist_ok=True)
        CANDIDATES.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cands) + "\n", encoding="utf-8")
        print(f"Saved {len(cands)} candidates to {CANDIDATES}. Next: python -m eval.stackoverflow review")
    else:
        review()


if __name__ == "__main__":
    main()
