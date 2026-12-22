# Your roadmap: from this code to a finished project

The code is built and tested. What's left is what only you can do, and it's what makes the project yours: running it, building the real test sets, measuring, deploying, and understanding every part. Delete this file before you publish.

## Week 1: run it and understand it
- [ ] Follow [SETUP.md](SETUP.md) to the end of step 6. Ask NoBluff 20 questions, including tricky ones.
- [ ] Read [HOW_IT_WORKS.md](HOW_IT_WORKS.md), then read the code in this order: `app/rag.py` → `app/retriever.py` → `ingest/code_parser.py` → `app/checker.py`. You should be able to explain every function.
- [ ] Open `notebooks/explore.ipynb` and compare BM25, embeddings and hybrid search on your own questions.
- [ ] Commit: "Run NoBluff locally".

## Week 2: make it yours
- [ ] Use `python scripts/cli.py search "..."` on questions that go wrong. Is it a search problem or an answer problem?
- [ ] Fetch GitHub issues if you skipped them, and rebuild the index.
- [ ] Try the new features: the ▶️ code-run result under answers, and the "Check your own code" panel.
- [ ] Rate answers with 👍/👎 as you go; later, `python -m eval.export_feedback` turns 👎 answers into test questions.
- [ ] Add one improvement of your own, for example:
  - show the GitHub source link (`meta.github_url`) next to doc links in the UI
  - stream answers word by word
  - a version picker (index two releases, filter by version)
- [ ] Commit after each change.

## Week 3: the evaluation (the part that gets you hired)
- [ ] **Hand-written set:** extend `eval/datasets/handwritten.jsonl` from 32 to about 50 questions (40 answerable + 10 traps). Phrase questions the way people really ask, and include some that don't name the API ("how do I keep class ratios when splitting?").
- [ ] `python -m eval.validate_dataset` until it reports no problems.
- [ ] **Real set:** `python -m eval.stackoverflow fetch --n 500`, then `python -m eval.stackoverflow review` and keep about 150-200 good ones.
- [ ] `python -m eval.run_eval --retrieval-only` (free), then `python -m eval.run_eval`.
- [ ] `python -m eval.judge_agreement eval/results/<run>/nobluff_per_question.csv` and grade 30 answers yourself.
- [ ] Run `python -m eval.run_eval --only nobluff,nobluff_expand` to see whether query expansion helps.
- [ ] Read the **Misses** section. Fix one thing (threshold, top_k, a parser bug, the prompt), re-run, and write down before → after. That's your best interview story.
- [ ] Put the suggested threshold and best settings in `.env`.

## Week 4: ship it
- [ ] Deploy to Hugging Face Spaces ([DEPLOY.md](DEPLOY.md)).
- [ ] Add a screenshot or GIF to the README: a cited answer, a refusal, and a caught made-up API.
- [ ] Replace every `[bracket]` and `_x%_` in the README with your measured numbers.
- [ ] Fill in the `LICENSE` with your name.
- [ ] Share the live link where people learning ML ask scikit-learn questions; let the 👍/👎 stats build up (`/stats`).
- [ ] Push to GitHub. In the README badge line, replace `<your-username>`; the tests run automatically on every push (Actions tab).
- [ ] Add the resume bullets below.

## Resume bullets (only with your real numbers)

**NoBluff: grounded Q&A assistant for scikit-learn (RAG)**
*Python, sentence-transformers, ChromaDB, BM25, FastAPI, Streamlit, Docker*
- Built a RAG assistant that answers scikit-learn questions only from its docs, source code and [N] GitHub issues, citing the exact doc section or source lines for every fact.
- Designed structure-aware chunking with Python's AST and hybrid BM25 + embedding search with re-ranking, raising retrieval hit@5 from [A%] to [B%] on [N] real Stack Overflow questions.
- Built a checker that verifies every function and parameter in generated code against the installed library, plus a sandboxed runner that executes the code on sample data, cutting answers with made-up APIs from [C%] (LLM alone) to [D%] and raising example code that runs from [E%] to [F%].
- Deployed with Docker on Hugging Face Spaces; [N] users asked [M] questions with [P%] positive feedback.
