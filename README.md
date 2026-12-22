# 🛡️ NoBluff

![tests](https://github.com/vanyarastogiii/nobluff/actions/workflows/tests.yml/badge.svg) <!-- replace <your-username> -->

**A scikit-learn assistant that cites every answer, catches made-up APIs and runs its own example code.**

> **Live demo:** _add your Hugging Face Spaces link_
>
> ![NoBluff answering with sources](docs/screenshot.png) <!-- add a screenshot or GIF -->

AI assistants answer coding questions from memory, and they bluff. They invent parameters (`RandomForestClassifier(learning_rate=0.1)`), functions (`sklearn.auto_tune()`) and old import paths, and they miss version changes. In scikit-learn 1.10, for example, `LogisticRegression` deprecated `C` in favour of `alpha` and no longer has a `penalty` parameter.

NoBluff answers **only** from scikit-learn's own docs, source code and GitHub issues for one pinned version, **links every fact to its source**, says **"I don't know"** when the sources don't cover a question, **checks every function, parameter and method in its code against the real installed library**, and **runs the example code on sample data** before you see it. If the code crashes, NoBluff fixes it first.

```
Q: Is KMeans(n_cluster=3) correct?

⚠ Checked your question: `KMeans` has no parameter `n_cluster` in scikit-learn 1.10.0. Did you mean `n_clusters`?

A: No. The parameter is n_clusters, the number of clusters to form (default 8) [1].

   from sklearn.cluster import KMeans
   km = KMeans(n_clusters=3, random_state=0).fit(X)

▶️ Ran the example code on sample data: no errors.
   [1] 💻 Code · KMeans · Parameters  →  scikit-learn.org/1.10/modules/generated/sklearn.cluster.KMeans.html
```

---

## Results

<!-- Replace with your numbers from eval/results/<run>/summary.md. Never publish numbers you didn't measure. -->

Evaluated on **[N] real Stack Overflow questions** and **[50] hand-written questions** ([40] answerable, [10] traps about functions and parameters that don't exist).

| | LLM alone (`[model]`) | NoBluff |
|---|---|---|
| Answer accuracy | _x%_ | _y%_ |
| Trap questions handled ("that doesn't exist") | _x%_ | _y%_ |
| Answers using made-up APIs | _x%_ | _y%_ |
| Example code that runs without errors | _x%_ | _y%_ |
| Answers with a cited source | n/a | _y%_ |

| Experiment | Retrieval hit@5 | Answer accuracy | What it shows |
|---|---|---|---|
| BM25 only | _x%_ | _x%_ | keywords alone |
| Embeddings only | _x%_ | _x%_ | meaning alone |
| Hybrid (BM25 + embeddings) | _x%_ | _x%_ | the two together |
| Hybrid + re-ranking | _x%_ | _x%_ | |
| + query expansion | _x%_ | _x%_ | does letting the LLM suggest API names help search? |
| Fixed 300-word chunks | _x%_ | _x%_ | what structure-aware chunking is worth |

_The LLM judge used for Stack Overflow answers agreed with my own grading on [x/30] sampled answers._

---

## How it works

```mermaid
flowchart LR
    subgraph Index["Indexing (once)"]
        SRC["scikit-learn source<br/>at a pinned release"] --> CODE["Code parser (ast):<br/>one chunk per class, function,<br/>method and docstring section"]
        SRC --> DOCS["Docs parser (.rst):<br/>one chunk per section"]
        GH["Closed GitHub issues"] --> ISS["Issue + maintainer replies"]
        CODE --> BM["BM25 keyword index"]
        DOCS --> BM
        ISS --> BM
        CODE --> EMB["bge-small embeddings<br/>in ChromaDB"]
        DOCS --> EMB
        ISS --> EMB
    end
    subgraph Ask["Answering (per question)"]
        Q[Question] --> QC["Check question for<br/>made-up APIs"]
        QC --> H["Hybrid search: BM25 top 30<br/>+ embeddings top 30"]
        H --> RRF["Reciprocal rank fusion"]
        RRF --> RR["Cross-encoder re-ranks,<br/>keeps top 5"]
        RR --> G{"Best score<br/>above threshold?"}
        G -- no --> IDK["I don't know"]
        G -- yes --> LLM["LLM answers only from the<br/>5 sources, cites them as [n]"]
        LLM --> CHK["Check every API in the code<br/>against installed scikit-learn"]
        CHK --> RUN["Run the example code on<br/>sample data (sandboxed)"]
        RUN -- "made-up API or crash" --> FIX["Regenerate once<br/>with the problems listed"]
        RUN -- ok --> OUT["Answer + linked sources<br/>+ run result"]
        FIX --> OUT
    end
    BM --> H
    EMB --> H
```

1. **Structure-aware chunking.** Python's `ast` module splits the source into one chunk per class, function and method, and splits each numpydoc docstring into sections (Parameters, Attributes, Examples...). A parameter always stays next to its explanation, and signatures keep their default values. The `.rst` docs are split at section headings. Every chunk links to its doc page or exact GitHub lines.
2. **Hybrid search.** Embeddings find meaning ("keep class ratios" finds `stratify`) but blur exact names (`StratifiedKFold` vs `GroupKFold`). BM25 matches exact words, with a tokenizer that splits `train_test_split` and `StratifiedKFold` into their parts too. Their rankings are merged with **reciprocal rank fusion**.
3. **Re-ranking.** A cross-encoder reads the question and each of the top 30 candidates together and keeps the best 5.
4. **Refusal gate.** If even the best source scores below a threshold (tuned on the test set), NoBluff says it doesn't know without calling the LLM.
5. **Grounded generation.** The LLM may only use the numbered sources, must cite them, and replies `NOT_FOUND` otherwise.
6. **Made-up API checker.** See [below](#the-made-up-api-checker).
7. **Code runner.** The answer's example code is actually run on a small sample dataset; a crash (wrong parameter value, removed argument, shape mismatch) triggers one fix. See [below](#running-the-example-code).

New to RAG? [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) explains all of this in plain language.

---

## Quick start

Full step-by-step guide for VS Code (Windows and Mac): **[docs/SETUP.md](docs/SETUP.md)**.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                   # Windows: copy .env.example .env  -- then add your keys

python -m ingest.fetch_sklearn         # download scikit-learn 1.10.0 source + docs (~40 MB)
python -m ingest.issues                # optional: closed GitHub issues (needs GITHUB_TOKEN)
python -m ingest.build_index           # parse, embed and index (10-30 min on a laptop CPU, once)

python run.py                          # starts the backend + chat UI -> http://localhost:8501
```

In VS Code, open **Run and Debug** (`Ctrl+Shift+D`), pick **▶ Run NoBluff (backend + UI)** and press F5.

```bash
python scripts/cli.py ask "Does KFold shuffle by default?"
python scripts/cli.py search "Does KFold shuffle by default?"     # just the retrieved sources and scores
python scripts/cli.py check "from sklearn.cross_validation import train_test_split"
python -m eval.export_feedback                                   # turn 👎 answers into new test questions
pytest                                                           # 77 tests, offline, under a minute
```

---

## Evaluation

Every claim about NoBluff is measured, against **the same LLM answering from memory** as the baseline.

**Two test sets** in `eval/datasets/`:
- **Real questions:** Stack Overflow questions tagged `scikit-learn` with accepted answers, fetched with `python -m eval.stackoverflow fetch` and hand-filtered with `python -m eval.stackoverflow review` (kept only if the accepted answer still holds for 1.10). Scored by an LLM judge against the accepted answer; `python -m eval.judge_agreement` measures how often the judge agrees with my own grading. **Stack Overflow content is never indexed**, only used for testing.
- **Hand-written:** questions with exact key facts (defaults, behaviour, 1.10 version changes), plus **trap questions** about functions and parameters that don't exist, where the right answer is "that doesn't exist". `python -m eval.validate_dataset` checks every fact really appears in the indexed sources.

**Metrics:** retrieval hit@5 and MRR (was a source about the right API retrieved?), answer accuracy, trap accuracy, false refusals, **made-up API rate** (share of answers whose code uses APIs that don't exist, measured with the checker), **example code that runs** (share of runnable snippets that run without errors on sample data, measured the same way for the LLM-only baseline), citation rate, latency, and a suggested refusal threshold.

**Learning from users:** every 👎 in the UI is saved. `python -m eval.export_feedback` turns those answers into draft test questions; once you've written the correct answer, the failure becomes a permanent test.

```bash
python -m eval.run_eval --retrieval-only            # free: search quality only
python -m eval.run_eval --only llm_only,nobluff     # the headline comparison
python -m eval.run_eval                             # all experiments in eval/experiments.yaml
```

LLM responses are cached, so re-runs are free. Each run writes `eval/results/<timestamp>/summary.md` with the tables above, accuracy by question type and every miss with its cause.

---

## The made-up API checker

`app/checker.py` parses every code block and inline code in an answer (and in the question) with `ast`, works out which names refer to scikit-learn (from imports, or known names used without an import), and checks them against the installed library:

| Catches | Example | How |
|---|---|---|
| Functions/classes that don't exist | `sklearn.auto_tune()` | `importlib` + `getattr` |
| Old or wrong import paths | `from sklearn.cross_validation import ...` | suggests the right module |
| Parameters that don't exist | `RandomForestClassifier(learning_rate=0.1)` | `inspect.signature` |
| Typos | `KMeans(n_cluster=3)`, `fit_transfrom` | `difflib` suggestions |
| Methods and fitted attributes | `model.weights_` | `dir()` + the class's documented attributes |

Your own variables and other libraries are ignored, so valid code produces no false alarms. If a draft answer uses a made-up API, NoBluff regenerates it once with the problems listed; anything still wrong is flagged to the user. The UI also has a **"Check your own code"** panel: paste code from any AI assistant and see what doesn't exist.

## Running the example code

Names can all exist and the code can still fail: a wrong parameter *value*, a removed argument, a shape mismatch. `app/code_runner.py` runs each answer's Python code on a small sample dataset (`X`, `y`, `X_train`, ...) and reports **ran OK** (with its output), **crashed** (the error is sent back for one fix), **needs your data** (it uses your own `df`, so it isn't counted as a failure) or **not run** (with the reason).

Running model-written code is risky, so it's done defensively:
- **Static checks first:** imports only from an allowlist (scikit-learn, NumPy, SciPy, pandas, matplotlib, a few standard modules); no file, network or OS access (`open`, `read_csv`, `to_csv`, `np.save`, `fetch_*`...); no `exec`/`eval`/`getattr`; no dunder tricks.
- **Then a separate process:** isolated Python (`-I`) in an empty temp folder, with a timeout, API keys removed from its environment, and CPU/memory/file-size limits on Linux and macOS.

This is defence in depth rather than a perfect sandbox. On a public deployment, keep the checks on or set `RUN_CODE=false`.

---

## Project structure

```
ingest/
  fetch_sklearn.py   download scikit-learn at the pinned tag
  symbols.py         public API map (private module -> public path), API names in text
  code_parser.py     source -> class/function/method/docstring-section chunks
  docs_parser.py     .rst docs -> section chunks with anchor links
  issues.py          GitHub issues -> chunks with maintainer replies
  fixed_chunks.py    naive 300-word chunks (experiment baseline)
  build_index.py     chunks -> BM25 index + embeddings in ChromaDB
app/
  config.py          all settings (every experiment knob)
  keyword_index.py   BM25 with a code-aware tokenizer
  vector_store.py    ChromaDB wrapper
  models.py          embedding model and cross-encoder
  retriever.py       hybrid search, reciprocal rank fusion, re-ranking, refusal gate
  checker.py         the made-up API checker
  code_runner.py     runs answers' example code safely on sample data
  rag.py             the pipeline; retrieval_mode="none" is the LLM-only baseline
  llm.py             OpenAI-compatible client with retry and disk cache
  history.py         chat history and feedback (SQLite)
  api.py             FastAPI: /ask /check /feedback /stats /sessions /health
ui/streamlit_app.py  chat UI: source links, checker warnings, 👍/👎
eval/                test sets, Stack Overflow fetcher and review tool, judge, metrics, experiment runner,
                     export of 👎 answers into new test questions
tests/               77 tests with lightweight stand-in models (run on every push by GitHub Actions)
run.py               starts the backend and the chat UI with one command
notebooks/           explore chunks, search modes and the checker interactively
```

## Design decisions

- **Pin one version.** Answers, links and the checker all refer to one release, so "what's the default?" has one right answer.
- **Public paths, not private ones.** `train_test_split` lives in `sklearn/model_selection/_split.py` but is cited as `sklearn.model_selection.train_test_split`, derived from each package's `__init__.py`.
- **Refuse before calling the LLM.** It's cheaper and faster, and the model can't be tempted to answer from memory.
- **Check code, not prose.** Prose can't be verified automatically; code can, against the real library, first by name and then by running it.
- **Query expansion is an experiment, not a default.** The LLM's suggested API names widen the search, but the re-ranker still judges candidates against the original question, so a wrong guess can't push out a good source.
- **Separate retrieval and answer metrics.** If the right source isn't retrieved, no prompt can fix the answer.

## Scaling up

- **More libraries and versions:** tag each chunk with library and version and filter at search time; re-index automatically from a GitHub Action on each release.
- **Bigger corpus:** move from ChromaDB to PostgreSQL + pgvector (only `app/vector_store.py` changes), and cache frequent questions.
- **Serving:** run the models on a GPU or an embedding API, with several API workers.

## Credits

scikit-learn documentation and source code are © the scikit-learn developers (BSD-3-Clause). Test questions come from Stack Overflow (CC BY-SA 4.0); each one keeps a link to the original and none are indexed. Issue content comes from the scikit-learn GitHub repository.
