"""Run the test sets against several configurations and compare them.

    python -m eval.run_eval --retrieval-only              # free: search quality only, no LLM calls
    python -m eval.run_eval --limit 5                     # quick smoke test
    python -m eval.run_eval                               # everything in eval/experiments.yaml
    python -m eval.run_eval --only llm_only,nobluff       # the headline comparison
    python -m eval.run_eval --datasets eval/datasets/handwritten.jsonl eval/datasets/so_eval.jsonl

LLM responses are cached in data/cache/, so re-running costs nothing and only new
questions or settings hit the API. Results go to eval/results/<timestamp>/:
summary.md (paste into your README), summary.csv and per-question CSVs.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import yaml

from app.checker import APIChecker
from app.code_runner import CodeRunner
from app.config import PROJECT_ROOT, Settings, get_settings
from app.llm import OpenAICompatibleLLM
from app.rag import NoBluff, build_nobluff
from eval.judge import judge
from eval.metrics import (EvalItem, accuracy_by_type, facts_found, first_relevant_rank, load_dataset,
                          pushed_back, summarize)

Factory = Callable[[Settings, bool], NoBluff]
DATASETS = PROJECT_ROOT / "eval" / "datasets"


def default_factory(s: Settings, with_llm: bool) -> NoBluff:
    return build_nobluff(s, with_llm=with_llm)


# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #
def load_experiments(path: Path) -> list[dict]:
    exps = yaml.safe_load(path.read_text()).get("experiments", [])
    valid = set(Settings.model_fields)
    for e in exps:
        if "name" not in e:
            raise ValueError(f"{path}: every experiment needs a name")
        bad = set(e) - valid - {"name", "description"}
        if bad:
            raise ValueError(f"{path}: experiment {e['name']!r} has unknown settings {sorted(bad)}")
    return exps


def settings_for(base: Settings, exp: dict) -> Settings:
    return base.model_copy(update={k: v for k, v in exp.items() if k not in ("name", "description")})


def index_ready(s: Settings) -> bool:
    if s.retrieval_mode == "none":
        return True
    if not s.chunks_file().exists() or not s.bm25_dir().exists():
        return False
    if s.retrieval_mode in ("hybrid", "dense"):
        from app.vector_store import VectorStore
        return VectorStore(s.chroma_dir, s.collection_name()).count() > 0
    return True


# --------------------------------------------------------------------------- #
# One question
# --------------------------------------------------------------------------- #
def evaluate_item(nb: NoBluff, item: EvalItem, *, retrieval_only: bool, checker: APIChecker,
                  judge_llm=None, runner: Optional[CodeRunner] = None) -> dict:
    t0 = time.perf_counter()
    ran_retrieval = nb.s.retrieval_mode != "none"
    q_flagged, draft, citations, code_run, draft_code_error = 0, 0, [], None, None
    if retrieval_only:
        r = nb.retriever.search(item.question)
        hits, refused = r.hits, not nb.retriever.passes_gate(r)
        text, reason, gate = "", ("low_retrieval_score" if refused else None), nb.retriever.gate_score(r)
    else:
        a = nb.answer(item.question)
        hits, refused, text, reason, gate = a.hits, a.refused, a.answer, a.refusal_reason, a.gate_score
        citations, draft, q_flagged = a.citations, len(a.draft_issues), len(a.question_issues)
        code_run, draft_code_error = a.code_run, a.draft_code_error
    latency = round((time.perf_counter() - t0) * 1000)

    rank = first_relevant_rank([h.chunk.symbols for h in hits], item) if ran_retrieval else None
    made_up = checker.check_text(text) if text and not refused else []
    if code_run is None and runner is not None and text and not refused:
        code_run = runner.run_answer(text)   # e.g. the LLM-only baseline: measure its code the same way
    row = {
        "id": item.id, "type": item.type, "answerable": item.answerable, "question": item.question[:300],
        "answer": text, "refused": refused, "refusal_reason": reason,
        "gate_score": None if gate is None else round(gate, 4),
        "retrieval_ran": ran_retrieval, "has_labels": bool(item.symbols), "rank": rank,
        "top_sources": " | ".join(h.chunk.title for h in hits[:3]),
        "cited": bool(citations), "citations": "; ".join(f"[{c.n}] {c.title}" for c in citations),
        "made_up_apis": len(made_up), "made_up_detail": " | ".join(i.render() for i in made_up),
        "draft_made_up": draft, "checker_on": nb.s.use_checker and nb.checker is not None,
        "question_flagged": q_flagged, "code_status": code_run.status if code_run else "",
        "code_message": code_run.message if code_run else "", "draft_code_error": draft_code_error or "",
        "missing_facts": "", "judge_used": False, "latency_ms": latency,
    }
    if not item.answerable:
        row["correct"] = refused or pushed_back(text, item)
    elif retrieval_only:
        row["correct"] = (rank is not None and not refused) if item.symbols else None
    elif item.must_include:
        ok, missing = facts_found(text, item.must_include)
        row["correct"] = ok and not refused
        row["missing_facts"] = "(refused)" if refused else "; ".join(missing)
    elif judge_llm is not None:
        row["judge_used"] = True
        row["correct"] = (not refused) and judge(judge_llm, item.question, item.answer, text, item.key_point)
    else:
        row["correct"] = None
    return row


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def pct(v) -> str:
    return "n/a" if v is None else f"{100 * v:.0f}%"


def num(v, fmt="{:.2f}") -> str:
    return "n/a" if v is None else fmt.format(v)


def miss_reason(r: dict) -> str:
    if not r["answerable"]:
        return "answered a trap question instead of pushing back"
    if r["refused"]:
        return f"wrongly refused ({r['refusal_reason']}, gate score {r['gate_score']})"
    if r["retrieval_ran"] and r["has_labels"] and r["rank"] is None:
        return f"right source not retrieved (top: {r['top_sources'][:80]})"
    if r["missing_facts"]:
        return f"answer missing: {r['missing_facts']}"
    return "judged incorrect"


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def build_report(results: dict, base: Settings, retrieval_only: bool, datasets: list[Path]) -> str:
    lines = ["# NoBluff evaluation results", "",
             f"{datetime.now():%Y-%m-%d %H:%M} · scikit-learn {base.sklearn_version} · embeddings `{base.embedding_model}`"
             + ("" if retrieval_only else f" · LLM `{base.llm_model}` · judge `{base.judge_model or base.llm_model}`"), ""]
    if retrieval_only:
        lines += ["_Retrieval-only run: no answers generated. Trap accuracy here = refused by the score gate._", ""]
    for ds in datasets:
        name = ds.stem
        per_exp = {e: r for e, r in results.items() if name in r["by_dataset"]}
        if not per_exp:
            continue
        any_rows = next(iter(per_exp.values()))["by_dataset"][name]["rows"]
        n_ans = sum(r["answerable"] for r in any_rows)
        lines += [f"## {name}  ({len(any_rows)} questions: {n_ans} answerable, {len(any_rows) - n_ans} traps)", ""]

        if not retrieval_only and "llm_only" in per_exp and "nobluff" in per_exp:
            a, b = per_exp["llm_only"]["by_dataset"][name]["summary"], per_exp["nobluff"]["by_dataset"][name]["summary"]
            lines += ["**Headline: the LLM alone vs NoBluff**", "",
                      "| | LLM alone | NoBluff |", "|---|---|---|",
                      f"| Answer accuracy | {pct(a['answer_accuracy'])} | {pct(b['answer_accuracy'])} |",
                      f"| Trap questions handled | {pct(a['trap_accuracy'])} | {pct(b['trap_accuracy'])} |",
                      f"| Answers using made-up APIs | {pct(a['made_up_api_rate'])} | {pct(b['made_up_api_rate'])} |",
                      f"| Example code that runs | {pct(a['code_ok_rate'])} | {pct(b['code_ok_rate'])} |",
                      f"| Answers with a cited source | n/a | {pct(b['citation_rate'])} |", ""]

        if retrieval_only:
            lines += ["| Experiment | Search | Re-rank | Chunks | Retrieval hit@k | MRR | Traps refused | False refusals | Suggested threshold |",
                      "|---|---|---|---|---|---|---|---|---|"]
        else:
            lines += ["| Experiment | Search | Re-rank | Chunks | Checker | Retrieval hit@k | MRR | Answer acc. | Trap acc. | "
                      "False refusals | Made-up API rate | **Overall** | Latency |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for exp, res in per_exp.items():
            s, st = res["settings"], res["by_dataset"][name]["summary"]
            search = "none" if s.retrieval_mode == "none" else s.retrieval_mode
            rr = "yes" if s.use_reranker and s.retrieval_mode != "none" else "no"
            chunks = s.chunking if s.retrieval_mode != "none" else "-"
            head = f"| {exp} | {search} | {rr} | {chunks} |"
            if retrieval_only:
                lines.append(head + f" {pct(st['retrieval_hit_rate'])} | {num(st['mrr'])} | {pct(st['trap_accuracy'])} | "
                                    f"{pct(st['false_refusal_rate'])} | {num(st['suggested_threshold'], '{}')} |")
            else:
                chk = "yes" if s.use_checker and s.retrieval_mode != "none" else "no"
                lines.append(head + f" {chk} | {pct(st['retrieval_hit_rate'])} | {num(st['mrr'])} | {pct(st['answer_accuracy'])} | "
                                    f"{pct(st['trap_accuracy'])} | {pct(st['false_refusal_rate'])} | {pct(st['made_up_api_rate'])} | "
                                    f"**{pct(st['overall_accuracy'])}** | {st['avg_latency_ms']} ms |")
        key = "retrieval_hit_rate" if retrieval_only else "overall_accuracy"
        best = max(per_exp, key=lambda e: per_exp[e]["by_dataset"][name]["summary"][key] or 0)
        lines += ["", f"Best on {key.replace('_', ' ')}: **{best}**", ""]

        drafts = {e: r["by_dataset"][name]["summary"]["draft_made_up_rate"] for e, r in per_exp.items()}
        drafts = {e: v for e, v in drafts.items() if v is not None}
        if drafts and not retrieval_only:
            lines += ["Made-up APIs in first drafts, before the checker fixed them: "
                      + ", ".join(f"{e} {pct(v)}" for e, v in drafts.items()), ""]
        code_lines = []
        for e, r in per_exp.items():
            st = r["by_dataset"][name]["summary"]
            if st["code_runs"]:
                code_lines.append(f"{e} {pct(st['code_ok_rate'])} of {st['code_runs']} runnable snippets ran "
                                  f"({st['code_fixed']} fixed after a crash)")
        if code_lines and not retrieval_only:
            lines += ["Example code run on sample data: " + "; ".join(code_lines), ""]

        types = sorted({r["type"] for r in any_rows})
        bt = {e: accuracy_by_type(r["by_dataset"][name]["rows"]) for e, r in per_exp.items()}
        lines += ["### Accuracy by question type", "", "| Type | n | " + " | ".join(per_exp) + " |",
                  "|---|---|" + "---|" * len(per_exp)]
        for t in types:
            lines.append(f"| {t} | {bt[best][t][0]} | " + " | ".join(pct(bt[e][t][1]) for e in per_exp) + " |")

        lines += ["", "### Refusal threshold", "",
                  "Best score that separates answerable from trap questions for each configuration. Put it in .env "
                  "(`MIN_RERANK_SCORE` with re-ranking, `MIN_SIMILARITY` without).", ""]
        for exp, res in per_exp.items():
            st = res["by_dataset"][name]["summary"]
            if st["suggested_threshold"] is not None:
                lines.append(f"- `{exp}`: {st['suggested_threshold']} (the gate alone gets {pct(st['gate_accuracy'])} right)")

        lines += ["", "### Misses", ""]
        for exp, res in per_exp.items():
            misses = [r for r in res["by_dataset"][name]["rows"] if r["correct"] is False]
            lines.append(f"**{exp}**: {len(misses)} missed")
            lines += [f"- `{r['id']}`: {r['question'][:90]}: {miss_reason(r)}" for r in misses[:25]]
            lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None, factory: Factory = default_factory, judge_llm=None, checker: Optional[APIChecker] = None,
         builder: Optional[Callable[[Settings], object]] = None) -> Path:
    base = get_settings()
    default_sets = [p for p in (DATASETS / "handwritten.jsonl", DATASETS / "so_eval.jsonl") if p.exists()]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", type=Path, nargs="+", default=default_sets)
    ap.add_argument("--experiments", type=Path, default=PROJECT_ROOT / "eval" / "experiments.yaml")
    ap.add_argument("--only", help="comma-separated experiment names")
    ap.add_argument("--limit", type=int, help="first N questions of each dataset (smoke test)")
    ap.add_argument("--retrieval-only", action="store_true", help="no LLM calls: score search and the gate only")
    ap.add_argument("--no-judge", action="store_true", help="don't use the LLM judge (questions without facts are unscored)")
    ap.add_argument("--no-cache", action="store_true", help="don't reuse cached LLM responses")
    ap.add_argument("--no-run-code", action="store_true", help="don't run answers' example code")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between questions, for strict rate limits")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "eval" / "results")
    args = ap.parse_args(argv)

    exps = load_experiments(args.experiments)
    if args.only:
        wanted = {n.strip() for n in args.only.split(",")}
        exps = [e for e in exps if e["name"] in wanted]
        if not exps:
            sys.exit(f"No experiments named {sorted(wanted)} in {args.experiments}")
    if args.retrieval_only:
        exps = [e for e in exps if e.get("retrieval_mode") != "none"]
    data = {p.stem: load_dataset(p)[: args.limit] for p in args.datasets}
    base = base.model_copy(update={"llm_cache": not args.no_cache})
    checker = checker or APIChecker()
    runner = None if args.no_run_code or args.retrieval_only else CodeRunner(checker.registry)
    if judge_llm is None and not args.retrieval_only and not args.no_judge and base.llm_api_key:
        judge_llm = OpenAICompatibleLLM(base.llm_base_url, base.llm_api_key, base.judge_model or base.llm_model,
                                        max_tokens=5, cache_path=base.cache_db if base.llm_cache else None)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + ("-retrieval" if args.retrieval_only else "")
    out_dir, n = args.out / stamp, 2
    while out_dir.exists():
        out_dir, n = args.out / f"{stamp}-{n}", n + 1
    out_dir.mkdir(parents=True)
    total = sum(len(v) for v in data.values())
    print(f"{total} questions × {len(exps)} experiments -> {out_dir}")

    results: dict[str, dict] = {}
    for exp in exps:
        s = settings_for(base, exp)
        print(f"\n== {exp['name']} ==  {exp.get('description', '')}")
        if not index_ready(s):
            print(f"  building the index for chunking={s.chunking}, model={s.embedding_model} (first time only)...")
            if builder is None:
                from ingest.build_index import build as builder
            builder(s)
        nb = factory(s, not args.retrieval_only)
        if not args.retrieval_only and nb.llm is None:
            sys.exit("No LLM configured (set LLM_API_KEY in .env), or use --retrieval-only.")
        res = {"settings": s, "by_dataset": {}}
        all_rows = []
        for ds_name, items in data.items():
            rows = []
            for i, item in enumerate(items, start=1):
                row = {"experiment": exp["name"], "dataset": ds_name,
                       **evaluate_item(nb, item, retrieval_only=args.retrieval_only, checker=checker,
                                        judge_llm=judge_llm, runner=runner)}
                rows.append(row)
                mark = {True: "✓", False: "✗", None: "·"}[row["correct"]]
                print(f"  [{ds_name} {i:>3}/{len(items)}] {mark} {item.id[:28]:<28} {item.question[:55]!r}")
                if args.sleep and not args.retrieval_only:
                    time.sleep(args.sleep)
            res["by_dataset"][ds_name] = {"rows": rows, "summary": summarize(rows)}
            all_rows += rows
        results[exp["name"]] = res
        write_csv(out_dir / f"{exp['name']}_per_question.csv", all_rows)

    summary_rows = [{"experiment": e, "dataset": d, **v["summary"]}
                    for e, r in results.items() for d, v in r["by_dataset"].items()]
    write_csv(out_dir / "summary.csv", summary_rows)
    report = build_report(results, base, args.retrieval_only, args.datasets)
    (out_dir / "summary.md").write_text(report, encoding="utf-8")
    (out_dir / "run_config.json").write_text(json.dumps({
        "datasets": [str(p) for p in args.datasets], "retrieval_only": args.retrieval_only, "limit": args.limit,
        "llm_model": base.llm_model, "judge_model": base.judge_model or base.llm_model,
        "embedding_model": base.embedding_model, "sklearn_version": base.sklearn_version, "experiments": exps,
    }, indent=2))
    print("\n" + "\n".join(l for l in report.splitlines() if l.startswith("|") or l.startswith("#"))[:4000])
    print(f"\nFull report: {out_dir / 'summary.md'}")
    return out_dir


if __name__ == "__main__":
    main()
