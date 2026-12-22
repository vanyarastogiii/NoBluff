"""Fetch closed GitHub issues and turn each into a chunk.

Issues hold knowledge the docs don't: "why does X raise this warning?", "is this a
bug?", with a maintainer's answer. We fetch the most-discussed closed issues
(pull requests excluded) plus their comments, and keep the replies from
maintainers, who answer authoritatively.

    python -m ingest.issues --max 1500     # needs GITHUB_TOKEN in .env
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import httpx
from tqdm import tqdm

from app.config import get_settings
from app.schema import Chunk
from ingest.symbols import find_symbols, split_by_words

API = "https://api.github.com"
MAINTAINER_ROLES = {"MEMBER", "OWNER", "COLLABORATOR"}
BODY_WORDS = 250
COMMENT_WORDS = 150
MAX_REPLIES = 3


def _client(token: str) -> httpx.Client:
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
               "User-Agent": "nobluff-rag-project"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return httpx.Client(base_url=API, headers=headers, timeout=30)


def _get(client: httpx.Client, url: str, params: dict | None = None):
    """GET with patience for GitHub's rate limit."""
    for attempt in range(5):
        r = client.get(url, params=params)
        if r.status_code in (403, 429) and r.headers.get("X-RateLimit-Remaining") == "0":
            wait = max(int(r.headers.get("X-RateLimit-Reset", time.time() + 60)) - time.time(), 5)
            print(f"GitHub rate limit reached; waiting {wait / 60:.0f} min...")
            time.sleep(wait)
            continue
        if r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"GitHub API kept failing for {url}")


def fetch_issues(repo: str, token: str, max_issues: int, out_path: Path, client: httpx.Client | None = None) -> int:
    """Write up to max_issues closed issues (with comments) to out_path as JSON lines.

    Re-running resumes: issues already in the file are skipped.
    """
    client = client or _client(token)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(l)["number"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}

    # 1. list closed issues, most discussed first
    listed, page = [], 1
    while len(listed) < max_issues:
        items = _get(client, f"/repos/{repo}/issues",
                     {"state": "closed", "sort": "comments", "direction": "desc", "per_page": 100, "page": page})
        if not items:
            break
        listed += [it for it in items if "pull_request" not in it]   # this endpoint also returns PRs
        page += 1
    listed = listed[:max_issues]

    # 2. fetch comments for each new issue
    written = 0
    with out_path.open("a", encoding="utf-8") as f:
        for it in tqdm([i for i in listed if i["number"] not in done], desc="issues"):
            comments = _get(client, f"/repos/{repo}/issues/{it['number']}/comments", {"per_page": 100}) if it["comments"] else []
            record = {
                "number": it["number"],
                "title": it["title"],
                "body": it.get("body") or "",
                "url": it["html_url"],
                "created_at": it["created_at"],
                "closed_at": it.get("closed_at"),
                "state_reason": it.get("state_reason"),
                "labels": [l["name"] for l in it.get("labels", [])],
                "comments": [{"body": c.get("body") or "", "role": c.get("author_association", "")} for c in comments],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    return written


def _clean_markdown(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)       # issue-template comments
    text = re.sub(r"<details>.*?</details>", "[details omitted]", text, flags=re.DOTALL)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)               # images
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _truncate(text: str, max_words: int) -> str:
    toks = text.split(" ")
    return text if len(text.split()) <= max_words else " ".join(toks[:max_words]) + " ..."


def issue_to_chunks(issue: dict, short_names: set[str], max_words: int = 300) -> list[Chunk]:
    body = _truncate(_clean_markdown(issue["body"]), BODY_WORDS)
    replies = [c for c in issue["comments"] if c["role"] in MAINTAINER_ROLES][:MAX_REPLIES]
    reply_text = "\n".join(f"- {_truncate(_clean_markdown(c['body']), COMMENT_WORDS)}" for c in replies)
    header = (f"GitHub issue #{issue['number']}: {issue['title']}\n"
              f"Closed ({issue.get('state_reason') or 'closed'}), opened {issue['created_at'][:10]}"
              + (f". Labels: {', '.join(issue['labels'])}" if issue["labels"] else ""))
    full = f"Report:\n{body}" + (f"\n\nMaintainer replies:\n{reply_text}" if reply_text else "")
    symbols = find_symbols(f"{issue['title']}\n{full}", short_names)
    pieces = split_by_words(re.split(r"\n\s*\n", full), max_words * 3 // 2)[:3]
    chunks = []
    for i, piece in enumerate(pieces, start=1):
        part = f" (part {i}/{len(pieces)})" if len(pieces) > 1 else ""
        chunks.append(Chunk(
            id=f"issue::{issue['number']}::{i}",
            source_type="issue",
            title=f"Issue #{issue['number']}: {issue['title'][:90]}{part}",
            text=f"{header}{part}\n\n{piece}",
            url=issue["url"],
            symbols=symbols,
            meta={"number": issue["number"], "created_at": issue["created_at"], "labels": issue["labels"]},
        ))
    return chunks


def load_issues(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main(argv=None) -> None:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max", type=int, default=s.max_issues)
    args = ap.parse_args(argv)
    if not s.github_token:
        raise SystemExit("Set GITHUB_TOKEN in .env first (a read-only fine-grained token is enough).")
    n = fetch_issues(s.github_repo, s.github_token, args.max, s.issues_file)
    print(f"Saved {n} new issues to {s.issues_file}")


if __name__ == "__main__":
    main()
