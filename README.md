<div align="center">

# 🛡️ NoBluff

**A scikit-learn assistant that cites every answer, catches made-up APIs and runs its own example code.**

[![tests](https://github.com/vanyarastogiii/NoBluff/actions/workflows/tests.yml/badge.svg)](https://github.com/vanyarastogiii/NoBluff/actions/workflows/tests.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![scikit-learn 1.10](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

[The problem](#the-problem) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Evaluation](#evaluation) · [Safety](#running-model-written-code-safely)

</div>

<!-- After deploying, put this line here:
**[▶ Try the live demo](https://huggingface.co/spaces/vanyarastogiii/NoBluff)**
-->
<!-- After taking a screenshot (save it as docs/screenshot.png), put this line here:
![NoBluff answering a question with sources](docs/screenshot.png)
-->

## The problem

AI coding assistants answer from memory, and sometimes they bluff:

| The assistant suggests | What actually happens |
|---|---|
| `RandomForestClassifier(learning_rate=0.1)` | `TypeError`: random forests have no `learning_rate` |
| `from sklearn.cross_validation import train_test_split` | `ModuleNotFoundError`: that module was removed years ago |
| `LogisticRegression(penalty='l1')` | `TypeError` in scikit-learn 1.10, where `l1_ratio` replaced `penalty` |

## What NoBluff does differently

- 📚 **Answers only from the source of truth:** scikit-learn 1.10's own docs, source code and GitHub issues.
- 🔗 **Cites every fact:** each claim links to the exact doc section, source lines or issue.
- 🤷 **Says "I don't know"** when the sources don't cover a question, instead of guessing.
- 🛡️ **Checks every API in its code** (functions, parameters, methods and imports) against the real installed library.
- ▶️ **Runs its own example code** on sample data before you see it, and fixes it if it crashes.

### Example

> **Q:** Is `KMeans(n_cluster=3)` correct?
>
> ⚠️ *Checked your question: `KMeans` has no parameter `n_cluster` in scikit-learn 1.10.0. Did you mean `n_clusters`?*
>
> **A:** No. The parameter is `n_clusters`, the number of clusters to form (default 8) [1].
>
> ```python
> from sklearn.cluster import KMeans
> km = KMeans(n_clusters=3, random_state=0).fit(X)
> ```
>
> ✅ *Ran the example code on sample data: no errors.*
>
> **[1]** 💻 Code · [KMeans · Parameters](https://scikit-learn.org/1.10/modules/generated/sklearn.cluster.KMeans.html)

## How it works

```mermaid
flowchart TB
    subgraph Index["Built once"]
        SRC["scikit-learn 1.10 source,<br/>docs and GitHub issues"] --> CH["Structure-aware chunks:<br/>one per class, function,<br/>docstring section, doc section"]
        CH --> BM["BM25 keyword index"]
        CH --> EMB["Embeddings in ChromaDB"]
    end
    subgraph Ask["For every question"]
        Q[Question] --> H["Hybrid search<br/>+ rank fusion"]
        H --> RR["Re-rank, keep best 5"]
        RR --> G{"Good enough<br/>match?"}
        G -- no --> IDK["I don't know"]
        G -- yes --> LLM["LLM answers only from<br/>the 5 sources, with citations"]
        LLM --> CHK["Check APIs against the<br/>installed library"]
        CHK --> RUN["Run the code<br/>on sample data"]
        RUN -- "problem found" --> FIX["Fix once"]
        RUN -- ok --> OUT["Answer + sources<br/>+ run result"]
        FIX --> OUT
    end
    BM --> H
    EMB --> H
```

1. **Structure-aware chunking.** Python's `ast` module splits the source into one chunk per class, function and method, and each docstring into its sections, so a parameter always stays next to its explanation and signatures keep their default values. The `.rst` docs are split at headings.
2. **Hybrid search.** Embeddings (`bge-small`) find meaning ("keep class ratios" → `stratify`); BM25 finds exact names (`StratifiedKFold`), with a tokenizer that splits `train_test_split` and CamelCase into parts. The two rankings are merged with reciprocal rank fusion.
3. **Re-ranking.** A cross-encoder reads the question with each of the top 30 candidates and keeps the best 5.
4. **Refusal gate.** If even the best source is a weak match (threshold tuned on the test set), NoBluff says it doesn't know without calling the LLM.
5. **Grounded answers.** The LLM may only use the numbered sources and must cite them.
6. **API checker.** Every scikit-learn name, parameter and method in the code is checked against the installed library.
7. **Code runner.** The code runs on a small sample dataset; a crash triggers one fix.

New to RAG? [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) explains all of this in plain language.

## Quick start

Requires **Python 3.12+**, Git, and a free [Gemini API key](https://aistudio.google.com/apikey) (OpenRouter and Groq also work).

```bash
git clone https://github.com/vanyarastogiii/NoBluff.git
cd NoBluff
python -m venv .venv
.venv\Scripts\activate                 # Mac/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env                 # Mac/Linux: cp .env.example .env  -- then add your key

python -m ingest.fetch_sklearn         # download scikit-learn 1.10 source + docs
python -m ingest.build_index           # build the search index (10-30 min, once)
python run.py                          # open the chat at http://localhost:8501
```

Step-by-step guide for VS Code, with troubleshooting: **[docs/SETUP.md](docs/SETUP.md)**.

## Evaluation

<!-- RESULTS: after `python -m eval.run_eval --only llm_only,nobluff`, replace this comment with your numbers:

| | LLM alone | NoBluff |
|---|---|---|
| Answer accuracy | x% | y% |
| Trap questions handled ("that doesn't exist") | x% | y% |
| Answers using made-up APIs | x% | y% |
| Example code that runs | x% | y% |
-->

Every claim about NoBluff is measured against a baseline: **the same LLM answering from memory**.

**Two test sets:**
- **Real questions** from Stack Overflow, hand-filtered so the accepted answer still holds in 1.10, and scored by an LLM judge that is checked against human grading. They're never indexed, so there's no test leakage.
- **Hand-written questions** with exact expected facts, plus **trap questions** about functions and parameters that don't exist. A validator confirms every expected fact really appears in the sources.

| Metric | What it measures |
|---|---|
| Retrieval hit@5, MRR | Was a source about the right API retrieved, and how high? |
| Answer / trap accuracy | Correct answers; correct pushback on things that don't exist |
| Made-up API rate | Answers whose code uses APIs that don't exist |
| Code that runs | Example code that runs without errors on sample data |
| False refusals, latency | The cost of being careful |

```bash
python -m eval.run_eval --retrieval-only           # search quality only, no LLM calls
python -m eval.run_eval --only llm_only,nobluff    # the headline comparison
python -m eval.run_eval                            # all experiments (search modes, chunking, query expansion)
```

Each run writes a report with every metric, accuracy by question type, a suggested refusal threshold and every miss with its cause. Answers marked 👎 in the app can be turned into new test questions with `python -m eval.export_feedback`.

## The made-up API checker

| Catches | Example | How |
|---|---|---|
| Functions that don't exist | `sklearn.auto_tune()` | `importlib` + `getattr` |
| Old import paths | `from sklearn.cross_validation import ...` | suggests the right module |
| Parameters that don't exist | `RandomForestClassifier(learning_rate=0.1)` | `inspect.signature` |
| Typos | `KMeans(n_cluster=3)`, `.fit_transfrom()` | `difflib` suggestions |
| Methods and fitted attributes | `model.weights_` | `dir()` + documented attributes |

Only names that resolve to scikit-learn are checked; your own variables and other libraries are ignored. The chat UI also has a **"Check your own code"** panel for code from any AI assistant.

## Running model-written code safely

Running code an LLM wrote is risky, so the runner works in layers:
- **Static checks first:** imports only from an allowlist (scikit-learn, NumPy, SciPy, pandas, matplotlib); no file, network or OS access; no `exec`, `eval`, `getattr` or dunder tricks.
- **Then an isolated process:** a separate Python (`-I`) in an empty temp folder, with a timeout, API keys removed from its environment, and CPU/memory/file-size limits on Linux and macOS.

Code that needs your own data (like `df`) is reported as "needs your data", not counted as a failure.

## Project structure

```
ingest/     fetch scikit-learn, parse code (ast) and docs (.rst), fetch issues, build indexes
app/        retriever, RAG pipeline, API checker, code runner, LLM client, FastAPI backend
ui/         Streamlit chat with sources, run results, 👍/👎 and the code checker
eval/       test sets, Stack Overflow fetcher, LLM judge, metrics, experiment runner
tests/      77 tests with lightweight stand-in models, run on every push
run.py      starts the backend and the chat UI with one command
```

## Design decisions

- **Pin one version.** Answers, links and the checker all refer to scikit-learn 1.10, so "what's the default?" has one right answer.
- **Cite public paths.** `train_test_split` lives in `sklearn/model_selection/_split.py` but is cited as `sklearn.model_selection.train_test_split`.
- **Refuse before calling the LLM.** Cheaper and faster, and the model can't answer from memory.
- **Verify code, not prose.** Prose can't be checked automatically; code can, first by name and then by running it.
- **Score retrieval separately from answers.** If the right source isn't found, no prompt can fix the answer.

## Credits

scikit-learn documentation and source code © the scikit-learn developers (BSD-3-Clause). Test questions from Stack Overflow (CC BY-SA 4.0); each keeps a link to the original, and none are indexed.
