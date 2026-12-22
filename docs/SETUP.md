# Setting up NoBluff in VS Code

Follow these steps in order. Each one says how to check that it worked. If something fails, the [troubleshooting](#troubleshooting) section covers the common problems.

## 0. Install the tools (once)

- **VS Code**, with these extensions (`Ctrl+Shift+X`): **Python**, **Python Debugger**, **Jupyter**. When you open the project, VS Code offers to install them for you.
- **Python 3.12 or newer** (scikit-learn 1.10 doesn't support 3.11). On Windows, tick **"Add python.exe to PATH"** in the installer.
- **Git.**

Check in a terminal: `python --version` and `git --version` should both print a version.

## 1. Open the project

Unzip the project somewhere easy (for example `Documents/nobluff`), then in VS Code: **File → Open Folder** → choose the `nobluff` folder.

## 2. Create a virtual environment

Open the terminal in VS Code (`` Ctrl+` ``) and run:

```bash
python -m venv .venv
```

Activate it:
- **Windows (PowerShell):** `.venv\Scripts\activate`
  - If it says running scripts is disabled: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then try again.
- **Mac/Linux:** `source .venv/bin/activate`

You should see `(.venv)` at the start of the prompt. Then press `Ctrl+Shift+P` → **Python: Select Interpreter** → pick the one inside `.venv`.

## 3. Install the packages

```bash
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

The first time takes several minutes (PyTorch is big). On Linux without a GPU, run `pip install torch --index-url https://download.pytorch.org/whl/cpu` first to skip ~2 GB of GPU libraries.

Check: `pytest` should end with `77 passed`.

## 4. Add your keys

```bash
copy .env.example .env      # Windows
cp .env.example .env        # Mac/Linux
```

Open `.env` and fill in:

| Key | Where to get it | Needed for |
|---|---|---|
| `LLM_API_KEY` | https://aistudio.google.com/apikey (Gemini, free tier). OpenRouter and Groq also work; see `.env.example` | answering |
| `GITHUB_TOKEN` | github.com → Settings → Developer settings → Fine-grained tokens (public repos, read-only) | fetching issues (optional) |
| `STACKEXCHANGE_KEY` | register a free app at https://stackapps.com/apps/oauth/register | the Stack Overflow test set |

Check: `python scripts/check_llm.py` should end with "Your LLM setup works."

## 5. Build the knowledge base (once)

Run these in the terminal, or from **Run and Debug** (`Ctrl+Shift+D`) using the numbered configurations:

```bash
python -m ingest.fetch_sklearn     # 1. downloads scikit-learn 1.10.0 source + docs (~40 MB)
python -m ingest.issues            # 2. optional: ~1,500 closed GitHub issues (about 30 min, resumable)
python -m ingest.build_index       # 3. parse + embed: 10-30 min on a laptop CPU
```

Check: step 3 prints something like `Parsed 7,000+ chunks (code: ..., docs: ..., issue: ...)` and `Vector index: ... chunks`.

You can skip step 2 at first and come back to it; just re-run step 3 afterwards.

## 6. Run NoBluff

**Easiest:** in one terminal (with `.venv` active) run `python run.py`. It starts the backend, waits until it's ready and opens the chat UI in your browser. `Ctrl+C` stops everything.

**Or** in two terminals (activate `.venv` in both):

```bash
uvicorn app.api:app --reload          # backend: http://localhost:8000/docs
streamlit run ui/streamlit_app.py     # UI: http://localhost:8501
```

The first question takes a little longer while models load.

## 7. Evaluate

```bash
python -m eval.validate_dataset eval/datasets/handwritten.jsonl   # check the test set
python -m eval.run_eval --retrieval-only                          # free: search quality
python -m eval.run_eval --limit 5 --only llm_only,nobluff         # quick check with the LLM
python -m eval.run_eval                                           # everything
```

Results: `eval/results/<timestamp>/summary.md`. Building the real test sets is in [ROADMAP.md](ROADMAP.md).

## 8. Push to GitHub (whenever you're ready)

Commit as you go: a steady history looks much better than one big upload.

```bash
git init
git add .
git commit -m "NoBluff: initial project"
```

Create an empty repo on github.com named `nobluff` (no README), then:

```bash
git remote add origin https://github.com/<your-username>/nobluff.git
git branch -M main
git push -u origin main
```

`.gitignore` already keeps out your `.env` (API keys), the downloaded source and the index. Before pushing, check `git status` doesn't list `.env`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found | Mac: use `python3` (and `pip3`) for step 2; inside the activated `.venv`, `python` works. Windows: reinstall Python with "Add to PATH" ticked, or use `py`. |
| `No module named app` | Run commands from the project folder (the one containing `app/`), with `.venv` active. |
| `No index found ...` | Run step 5. |
| Installed scikit-learn version warning | `pip install scikit-learn==1.10.0` (must match `SKLEARN_VERSION`). |
| `LLM_API_KEY is empty` | Fill in `.env`, then restart the backend. |
| Rate-limit errors (429) during evaluation | Add `--sleep 2`. Re-runs reuse cached answers, so nothing is lost. |
| `check_llm.py` says 503 or 429 | The model is busy. Wait a minute, or pick another with `python scripts\check_llm.py --list --filter flash`. |
| `check_llm.py` says 404 / model not found | Use a name exactly as `--list` shows it (no `models/` prefix). Older models get retired. |
| Answers are slow | Free models queue requests. Gemini is usually fastest; `LLM_REASONING_EFFORT=low` helps with thinking models. |
| The chat page says it can't reach the backend | Start NoBluff with `python run.py`, which starts both parts and waits for the backend. |
| `WinError 1314` in tests | You have an old copy of `tests/conftest.py`; update it (it now copies a folder instead of making a symlink). |
| Embedding is very slow | Normal on CPU; it happens once. `--skip-embeddings` builds only the keyword index for quick tests (then use `RETRIEVAL_MODE=bm25`). |
| Can't reach the backend from the UI | Start the backend first and check http://localhost:8000/health. |
