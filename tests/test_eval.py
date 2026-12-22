import json

import httpx

from app.config import PROJECT_ROOT
from eval import run_eval
from eval.metrics import EvalItem, best_gate_threshold, contains_fact, first_relevant_rank, load_dataset, pushed_back
from eval.stackoverflow import fetch_candidates, html_to_text, review
from eval.validate_dataset import validate
from tests.conftest import make_nobluff
from tests.fakes import FakeLLM

HANDWRITTEN = PROJECT_ROOT / "eval" / "datasets" / "handwritten.jsonl"


def test_fact_matching():
    assert contains_fact("The default is **100** trees", "100")
    assert not contains_fact("1000 trees", "100")
    assert contains_fact("shuffle defaults to `False`", "False|does not shuffle")
    assert not contains_fact("0.25 or 0.5", "5")
    assert contains_fact("eps=0.5 and min_samples=5", "5")


def test_trap_pushback_and_retrieval_rank():
    item = EvalItem(id="t", question="q", answerable=False)
    assert pushed_back("RandomForestClassifier has no parameter `learning_rate`.", item)
    assert not pushed_back("Set learning_rate=0.1 to slow down learning.", item)
    labelled = EvalItem(id="a", question="q", symbols=["sklearn.model_selection.KFold"])
    assert first_relevant_rank([["SVC"], ["KFold", "sklearn.model_selection.KFold"]], labelled) == 2


def test_gate_threshold_separates_scores():
    rows = [{"gate_score": s, "answerable": a} for s, a in [(3, True), (2, True), (1, True), (-2, False), (-4, False)]]
    thr, acc = best_gate_threshold(rows)
    assert -2 < thr < 1 and acc == 1.0


def test_handwritten_set_is_valid_against_real_sklearn(checker):
    items = load_dataset(HANDWRITTEN)
    assert len(items) >= 30 and sum(not i.answerable for i in items) >= 8
    problems = validate(HANDWRITTEN, None, checker)
    assert [p for p in problems if not p.startswith("(")] == []


def test_html_to_text_keeps_code():
    html = "<p>Use <code>stratify=y</code>:</p><pre><code>train_test_split(X, y)\n</code></pre><ul><li>one</li></ul>"
    text = html_to_text(html)
    assert "`stratify=y`" in text and "```\ntrain_test_split(X, y)" in text and "- one" in text


def test_stackoverflow_fetch_with_mocked_api():
    def handler(request: httpx.Request):
        if "/search/advanced" in request.url.path:
            return httpx.Response(200, json={"has_more": False, "items": [
                {"question_id": 1, "accepted_answer_id": 11, "title": "KFold shuffle?", "body": "<p>Does <code>KFold</code> shuffle?</p>",
                 "link": "https://stackoverflow.com/q/1", "score": 10, "creation_date": 1700000000, "owner": {"display_name": "asker"}}]})
        return httpx.Response(200, json={"items": [{"answer_id": 11, "body": "<p>No, set <code>shuffle=True</code>.</p>",
                                                    "owner": {"display_name": "expert"}}], "quota_remaining": 9000})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    cands = fetch_candidates(5, "2021-01-01", short_names={"KFold"}, client=client)
    assert cands[0]["id"] == "so-1" and cands[0]["symbols"] == ["KFold"] and "shuffle=True" in cands[0]["answer_text"]


def test_review_writes_kept_items(tmp_path):
    cands = tmp_path / "c.jsonl"
    cands.write_text(json.dumps({"id": "so-1", "title": "T", "question_text": "Q body", "answer_text": "A body",
                                 "link": "L", "score": 1, "created": "2024-01-01", "symbols": ["KFold"]}) + "\n")
    answers = iter(["k", "No shuffling by default", ""])
    out = tmp_path / "so_eval.jsonl"
    assert review(cands, out, input_fn=lambda _: next(answers)) == 1
    item = json.loads(out.read_text())
    assert item["key_point"] == "No shuffling by default" and item["symbols"] == ["KFold"]


def test_run_eval_end_to_end(built, checker, tmp_path):
    ds = tmp_path / "mini.jsonl"
    ds.write_text("\n".join(json.dumps(x) for x in [
        {"id": "kf", "question": "Does KFold shuffle the data before splitting?", "must_include": ["shuffle"], "symbols": ["KFold"]},
        {"id": "so", "question": "How do I keep class proportions with train_test_split stratify?", "answer": "use stratify",
         "symbols": ["train_test_split"], "source": "stackoverflow"},
        {"id": "trap", "question": "How do I use sklearn.auto_tune()?", "answerable": False},
    ]) + "\n")
    run_eval.get_settings = lambda: built

    def factory(s, with_llm):
        return make_nobluff(s, checker, llm=FakeLLM() if with_llm else None)

    from ingest.build_index import build
    from tests.fakes import HashingEmbedder

    def builder(s):
        build(s, embedder=HashingEmbedder())

    out = run_eval.main(["--datasets", str(ds), "--out", str(tmp_path / "res"), "--only", "llm_only,bm25,nobluff"],
                        factory=factory, judge_llm=FakeLLM(), checker=checker, builder=builder)
    md = (out / "summary.md").read_text()
    assert "Headline: the LLM alone vs NoBluff" in md and "| nobluff |" in md and "### Misses" in md
    assert (out / "nobluff_per_question.csv").exists() and (out / "summary.csv").exists()

    out2 = run_eval.main(["--datasets", str(ds), "--out", str(tmp_path / "res"), "--retrieval-only"],
                         factory=factory, checker=checker, builder=builder)
    assert "Retrieval-only run" in (out2 / "summary.md").read_text()


def test_export_feedback_turns_thumbs_down_into_review_items(tmp_path):
    from app.history import ChatHistory
    from eval.export_feedback import export
    db = tmp_path / "h.db"
    h = ChatHistory(db)
    sid = h.create_session()
    h.add_message(sid, "user", "Does KFold shuffle?")
    bad = h.add_message(sid, "assistant", "Yes it does [1].", extra={"citations": [{"title": "KFold", "url": "u"}]})
    h.add_message(sid, "user", "And GroupKFold?")
    good = h.add_message(sid, "assistant", "No [1].")
    h.rate(bad, 0)
    h.rate(good, 1)
    out = tmp_path / "review.jsonl"
    assert export(db, out) == 1
    item = json.loads(out.read_text())
    assert item["question"] == "Does KFold shuffle?" and item["nobluff_answer"].startswith("Yes")
    assert item["cited"] == ["KFold - u"]
    assert export(db, out) == 0   # running again doesn't duplicate
