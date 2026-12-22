from app.keyword_index import KeywordIndex, tokenize
from app.rag import NOT_FOUND, is_not_found, parse_citations
from app.retriever import reciprocal_rank_fusion
from tests.conftest import make_nobluff
from tests.fakes import FakeLLM

BAD_CODE = "from sklearn.ensemble import RandomForestClassifier\nRandomForestClassifier(learning_rate=0.1)"


def test_tokenizer_splits_identifiers_both_ways():
    toks = tokenize("StratifiedKFold and train_test_split")
    assert {"stratifiedkfold", "stratified", "fold", "train_test_split", "train", "test", "split"} <= set(toks)
    assert "and" not in toks


def test_keyword_index_matches_snake_case_from_plain_words(tmp_path):
    ki = KeywordIndex.build(["a", "b"], ["train_test_split helper", "KMeans clustering"])
    ki.save(tmp_path / "bm25")
    ki = KeywordIndex.load(tmp_path / "bm25")
    assert ki.search("train test split", 2)[0][0] == "a"
    assert ki.search("qqq zzz", 2) == []


def test_rrf_rewards_agreement_between_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert set(fused) == {"a", "b", "c", "d"}
    assert fused["a"] == fused["b"] > fused["c"] == fused["d"]


def test_hybrid_rerank_finds_the_parameters_chunk(nobluff):
    r = nobluff.retriever.search("Does KFold shuffle the data by default?")
    assert r.hits and all(h.rerank is not None for h in r.hits)
    assert any("KFold" in h.chunk.symbols for h in r.hits[:2])
    assert [h.rerank for h in r.hits] == sorted((h.rerank for h in r.hits), reverse=True)


def test_each_search_mode_works(built, checker):
    for mode in ("dense", "bm25", "hybrid"):
        nb = make_nobluff(built, checker, retrieval_mode=mode, use_reranker=False)
        assert nb.retriever.search("KFold shuffle").hits, mode


def test_answer_cites_sources(nobluff):
    a = nobluff.answer("Does KFold shuffle the data before splitting?")
    assert not a.refused and a.citations
    assert a.citations[0].url.startswith("https://")
    assert a.timings_ms["total"] >= 0


def test_off_topic_question_is_refused_without_calling_the_llm(nobluff):
    before = len(nobluff.llm.calls)
    a = nobluff.answer("What is the best pizza topping in Naples?")
    assert a.refused and a.refusal_reason == "low_retrieval_score"
    assert len(nobluff.llm.calls) == before


def test_checker_fixes_made_up_code_in_the_draft(built, checker):
    nb = make_nobluff(built, checker, llm=FakeLLM(bad_code=BAD_CODE))
    a = nb.answer("Does KFold shuffle the data before splitting?")
    assert a.draft_issues and not a.api_issues
    assert "learning_rate" not in a.answer


def test_checker_and_runner_off_leave_made_up_code(built, checker):
    nb = make_nobluff(built, checker, llm=FakeLLM(bad_code=BAD_CODE), use_checker=False, run_code=False)
    a = nb.answer("Does KFold shuffle the data before splitting?")
    assert not a.draft_issues and "learning_rate" in a.answer


def test_code_runner_alone_catches_crashing_code_and_fixes_it(built, checker):
    nb = make_nobluff(built, checker, llm=FakeLLM(bad_code=BAD_CODE), use_checker=False, run_code=True)
    a = nb.answer("Does KFold shuffle the data before splitting?")
    assert a.draft_code_error and "learning_rate" in a.draft_code_error
    assert "learning_rate" not in a.answer


def test_working_code_is_run_and_reported(built, checker):
    good = "from sklearn.model_selection import KFold\nprint(KFold(n_splits=3).get_n_splits(X))"
    nb = make_nobluff(built, checker, llm=FakeLLM(bad_code=good), run_code=True)
    a = nb.answer("Does KFold shuffle the data before splitting?")
    assert a.code_run is not None and a.code_run.status == "ok" and a.code_run.output == "3"
    assert a.draft_code_error is None


def test_query_expansion_widens_search_but_reranks_on_the_question(built, checker):
    nb = make_nobluff(built, checker, query_expansion=True)
    a = nb.answer("how do I make my folds keep class ratios?")
    assert a.search_query.startswith("how do I make my folds") and "StratifiedKFold" in a.search_query


def test_question_with_made_up_api_is_flagged(nobluff):
    a = nobluff.answer("How do I use sklearn.auto_tune() for KFold?")
    assert a.question_issues and "auto_tune" in a.question_issues[0].render()
    sources_prompt = nobluff.llm.calls[-1][1]["content"] if not a.refused else ""
    assert a.refused or "NoBluff checked the question" in sources_prompt


def test_baseline_mode_skips_retrieval(built, checker):
    nb = make_nobluff(built, checker, retrieval_mode="none")
    a = nb.answer("What is the default n_splits of KFold?")
    assert not a.hits and not a.citations and "learning_rate" in a.answer


def test_followup_is_rewritten_with_history(nobluff):
    history = [{"role": "user", "content": "How does KFold split data?"}, {"role": "assistant", "content": "Into folds [1]."}]
    nobluff.answer("does it shuffle?", history=history)
    assert "How does KFold split data?" in nobluff.llm.calls[0][-1]["content"]


def test_refusal_and_citation_parsing(nobluff):
    assert is_not_found(NOT_FOUND) and is_not_found("The sources do not mention this.")
    assert not is_not_found("KFold does not shuffle by default [1].")
    hits = nobluff.retriever.search("KFold shuffle").hits
    cites = parse_citations("A [2]. B [1, 2]. C [99].", hits)
    assert [c.n for c in cites] == [1, 2]
