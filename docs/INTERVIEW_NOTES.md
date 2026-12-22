# Interview notes

Answers to the questions you'll most likely get, built around this codebase. Replace every `[bracket]` with your own measured numbers. Interviewers ask follow-ups, so make sure you can explain every line you say.

### "Walk me through it."
> NoBluff answers scikit-learn questions only from its docs, source code and GitHub issues for one pinned version. I parse the source with Python's `ast` module into one chunk per class, function and docstring section, and the docs into one chunk per section. Each question goes through BM25 and embedding search, the two rankings are merged with reciprocal rank fusion, a cross-encoder re-ranks the top 30, and the best 5 go to the LLM, which must cite them. If the best source scores too low, it refuses without calling the LLM. Finally, a checker verifies every scikit-learn API in the answer's code against the installed library, and regenerates if something's made up.

### "Why not just use ChatGPT?"
> I measured it. The same LLM answering from memory got [x%] of my test questions right and used made-up APIs in [y%] of answers; NoBluff got [x%] with [y%]. The gap is biggest on version changes: in 1.10, `LogisticRegression` deprecated `C` for `alpha` and dropped `penalty`, which a model trained on older data gets wrong. NoBluff also cites a source for every fact, so users can verify it.

### "Why did you chunk code that way?"
- Fixed-size chunks cut code mid-function and separate a parameter from its explanation.
- With `ast` I get exact boundaries, the signature with default values, and line numbers for GitHub links. Docstrings are split by numpydoc section, and long Parameters sections are split *between* parameters, never inside one.
- I measured it: fixed 300-word chunks gave [x%] retrieval hit@5 vs [y%] for structure-aware chunks.

### "Why hybrid search?"
- Embeddings capture meaning ("keep class ratios" → `stratify`) but blur near-identical identifiers (`StratifiedKFold` vs `GroupKFold`).
- BM25 matches exact words. My tokenizer keeps `train_test_split` whole *and* splits it into `train`, `test`, `split`, and splits CamelCase, so both "train_test_split" and "train test split" match.
- Reciprocal rank fusion merges *ranks* (Σ 1/(60 + rank)), because cosine similarity and BM25 scores aren't on the same scale.
- Results: BM25 [x%], embeddings [y%], hybrid [z%] hit@5.

### "What does the re-ranker add?"
A bi-encoder embeds question and chunk separately, so chunk vectors are computed once: fast, but less precise. A cross-encoder reads both together: much more accurate, but it must run per pair, so I only use it on the top 30. It moved hit@5 from [x%] to [y%], at a cost of [z] ms per question.

### "How do you stop hallucination?"
1. **Gate:** no LLM call if the best source scores below a threshold, which I tuned on my test set (the report suggests the score that best separates answerable from trap questions).
2. **Prompt contract:** only the numbered sources, cite each fact, reply `NOT_FOUND` otherwise; the code detects the sentinel.
3. **Code checker:** the one part that can be verified mechanically. It parses code with `ast`, resolves names with `importlib`, and checks parameters with `inspect.signature`; anything made up triggers one regeneration with the problems listed.

### "You run code the LLM wrote? Isn't that dangerous?"
> Yes, so it's layered. First a static check on the parsed code: imports only from an allowlist (scikit-learn, NumPy, SciPy, pandas, matplotlib, a few standard modules), and no file, network or OS access, no `exec`/`eval`/`getattr`, no dunder attributes. A test caught one gap: `from sklearn.datasets import fetch_openml` followed by a bare `fetch_openml()` call, so imported names are checked too. Only then does it run, in a separate isolated Python process in an empty temp folder, with a timeout, API keys stripped from the environment, and CPU, memory and file-size limits on Linux. It's defence in depth, not a perfect sandbox; for a large public service I'd move execution into a container or gVisor sandbox with no network.

### "Why run the code if you already check the names?"
> Names can all exist and the code can still fail: a wrong value (`KMeans(n_clusters=0)`), an argument removed in this version (`LogisticRegression(penalty='l1')` raises a TypeError in 1.10), or a shape mismatch. Running it catches those, and the error goes back to the LLM for one fix. Code that needs the user's own data (`df`) is reported as "needs your data", not as a failure. Example code that runs went from [x%] for the LLM alone to [y%].

### "Did query expansion help?"
> [Your result. The idea: for vague questions ("keep class ratios when splitting"), the LLM suggests likely API names (`StratifiedKFold`, `stratify`) that are added to the search, while the re-ranker still compares candidates with the original question so a bad guess can't push out a good source. It costs one extra LLM call per question.]

### "How does the checker avoid false alarms?"
It only checks names that resolve to scikit-learn: through imports, or known public names used without an import. The user's own variables and other libraries are ignored. Fitted attributes like `coef_` only exist after `fit`, so they're checked against the class's documented attributes. Functions that accept `**kwargs` aren't checked for extra parameters. It's covered by tests on valid code that must produce no warnings.

### "How did you evaluate?"
- **Two test sets:** [N] Stack Overflow questions with accepted answers, hand-filtered for ones still correct in 1.10, and [50] hand-written questions including [10] traps about APIs that don't exist.
- **Retrieval scored separately from answers:** each question lists the API names it's about; a hit means a chunk about one of them was in the top 5. If retrieval fails, no prompt can fix the answer.
- **Answer scoring:** exact key facts for hand-written questions; an LLM judge for Stack Overflow questions, which I validated by grading 30 myself ([x/30] agreement).
- **Honesty checks:** Stack Overflow content is never indexed (no test leakage), and a validator confirms every expected fact appears in the indexed sources.

### "What went wrong, and what did you fix?"
[Take this from your Misses list. A real example beats anything generic, e.g. "Questions that didn't name the API failed retrieval with BM25 only; hybrid search fixed 8 of 11."]

### "How would you scale it?"
More libraries and versions: tag chunks with library and version and filter at search time, and re-index automatically from a GitHub Action on each release. Bigger corpus: pgvector instead of Chroma (only `vector_store.py` changes), and cache frequent questions. Serving: models on a GPU or an embedding API, several API workers.

### "What would you do differently?"
[Your honest answer, e.g. evaluate earlier, start with fewer features, or add OCR for docs with tables.]
