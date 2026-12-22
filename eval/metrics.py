"""Scoring for the evaluation. Pure functions, no I/O beyond loading datasets."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Optional

# phrases that count as correctly pushing back on a trap question
DEFAULT_PUSHBACK = ("does not exist|doesn't exist|do not exist|has no parameter|no parameter|not a parameter|"
                    "no such|has no method|has no attribute|does not have|doesn't have|is not available|"
                    "isn't available|not supported|did you mean|was removed|has been removed|deprecated")


@dataclass
class EvalItem:
    id: str
    question: str
    answerable: bool = True
    type: str = "fact"
    answer: str = ""                                          # reference answer (judge + humans)
    key_point: str = ""                                       # one-line summary of the reference, optional
    must_include: list[str] = field(default_factory=list)     # exact key facts; "a|b" means a OR b
    symbols: list[str] = field(default_factory=list)          # API names a relevant source is about
    accept_if: list[str] = field(default_factory=list)        # trap questions: phrases that count as correct
    source: str = "handwritten"                               # handwritten | stackoverflow
    link: str = ""


def load_dataset(path: str | Path) -> list[EvalItem]:
    items = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{n}: invalid JSON ({e})") from e
        known = {k: raw[k] for k in EvalItem.__dataclass_fields__ if k in raw}
        if "id" not in known or "question" not in known:
            raise ValueError(f"{path}:{n}: every item needs 'id' and 'question'")
        if not known.get("answerable", True):
            known.setdefault("type", "trap")
        items.append(EvalItem(**known))
    ids = [i.id for i in items]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"Duplicate ids in {path}: {dupes}")
    return items


# --------------------------------------------------------------------------- #
# Answer matching
# --------------------------------------------------------------------------- #
def normalize(text: str) -> str:
    t = text.lower()
    t = re.sub(r"[*_`]", "", t)               # markdown emphasis and code ticks
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)   # 1,000 -> 1000
    t = t.replace("\u2019", "'")
    return re.sub(r"\s+", " ", t).strip()


def contains_fact(answer: str, fact: str) -> bool:
    """Whole-word match of a fact (or any of its '|' alternatives), ignoring case and markdown."""
    norm = normalize(answer)
    for alt in fact.split("|"):
        alt = normalize(alt)
        if not alt:
            continue
        pattern = re.escape(alt)
        if alt[0].isalnum():
            pattern = r"(?<![\w.])" + pattern
        if alt[-1].isalnum():
            pattern += r"(?![\w]|\.\d)"
        if re.search(pattern, norm):
            return True
    return False


def facts_found(answer: str, facts: list[str]) -> tuple[bool, list[str]]:
    missing = [f for f in facts if not contains_fact(answer, f)]
    return not missing, missing


def pushed_back(answer: str, item: EvalItem) -> bool:
    phrases = item.accept_if or [DEFAULT_PUSHBACK]
    return any(contains_fact(answer, p) for p in phrases)


# --------------------------------------------------------------------------- #
# Retrieval matching
# --------------------------------------------------------------------------- #
def _short(name: str) -> str:
    return name.rsplit(".", 1)[-1].lower()


def first_relevant_rank(hit_symbols: list[list[str]], item: EvalItem) -> Optional[int]:
    wanted = {_short(s) for s in item.symbols}
    if not wanted:
        return None
    for rank, symbols in enumerate(hit_symbols, start=1):
        if wanted & {_short(s) for s in symbols}:
            return rank
    return None


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def rate(values) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return round(mean(1.0 if v else 0.0 for v in vals), 4) if vals else None


def best_gate_threshold(rows: list[dict]) -> tuple[Optional[float], Optional[float]]:
    """Refusal threshold that best separates answerable from unanswerable questions."""
    scored = [(r["gate_score"], r["answerable"]) for r in rows if r.get("gate_score") is not None]
    if not scored or all(a for _, a in scored) or not any(a for _, a in scored):
        return None, None
    cands = sorted({s for s, _ in scored})
    best_t, best_acc = None, -1.0
    for i, t in enumerate(cands):
        thr = (t + cands[i - 1]) / 2 if i else t - 1e-6
        acc = mean(1.0 if (s >= thr) == a else 0.0 for s, a in scored)
        if acc > best_acc:
            best_t, best_acc = thr, acc
    return round(best_t, 4), round(best_acc, 4)


def summarize(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    traps = [r for r in rows if not r["answerable"]]
    answered = [r for r in rows if not r["refused"]]
    with_rank = [r for r in ans if r["has_labels"] and r["retrieval_ran"]]
    thr, gate_acc = best_gate_threshold(rows)
    ran = [r for r in rows if r.get("code_status") in ("ok", "error", "timeout")]
    return {
        "questions": len(rows),
        "answerable": len(ans),
        "traps": len(traps),
        "answer_accuracy": rate(r["correct"] for r in ans),
        "trap_accuracy": rate(r["correct"] for r in traps),
        "overall_accuracy": rate(r["correct"] for r in rows),
        "false_refusal_rate": rate(r["refused"] for r in ans),
        "retrieval_hit_rate": rate(r["rank"] is not None for r in with_rank),
        "mrr": round(mean((1 / r["rank"]) if r["rank"] else 0.0 for r in with_rank), 3) if with_rank else None,
        "made_up_api_rate": rate(r["made_up_apis"] > 0 for r in answered),
        "draft_made_up_rate": rate(r["draft_made_up"] > 0 for r in answered) if any(r["checker_on"] for r in rows) else None,
        "citation_rate": rate(r["cited"] for r in answered if r["retrieval_ran"]),
        "code_runs": len(ran),
        "code_ok_rate": rate(r["code_status"] == "ok" for r in ran),
        "code_fixed": sum(1 for r in rows if r.get("draft_code_error") and r.get("code_status") == "ok"),
        "suggested_threshold": thr,
        "gate_accuracy": gate_acc,
        "avg_latency_ms": round(mean(r["latency_ms"] for r in rows)) if rows else None,
    }


def accuracy_by_type(rows: list[dict]) -> dict[str, tuple[int, Optional[float]]]:
    groups: dict[str, list] = {}
    for r in rows:
        groups.setdefault(r["type"], []).append(r["correct"])
    return {t: (len(v), rate(v)) for t, v in sorted(groups.items())}
