# Deploying NoBluff to Hugging Face Spaces (free)

Building the index on a free server is slow, so you build it once on your laptop, upload it to a Hugging Face **dataset**, and the server downloads it at startup.

## 1. Upload your index

```bash
pip install -U huggingface_hub
huggingface-cli login                                  # paste a token with write access
python scripts/publish_index.py <your-username>/nobluff-index
```

## 2. Create the Space

1. Go to https://huggingface.co/new-space → choose **Docker** → **Blank** → free CPU hardware.
2. In the Space's **Settings → Variables and secrets** add:
   - Secret `LLM_API_KEY` (your Groq or OpenRouter key)
   - Variable `INDEX_REPO` = `<your-username>/nobluff-index`
   - Variables `LLM_BASE_URL` and `LLM_MODEL` if they differ from the defaults, plus any tuned settings (for example `MIN_RERANK_SCORE`, `LLM_REASONING_EFFORT=low`)
   - Running example code on a public server: the runner's safety checks stay on, but if you'd rather not run model-written code for strangers, add `RUN_CODE=false`

## 3. Push the code

A Space is a git repo whose README must start with a config header:

```bash
git clone https://huggingface.co/spaces/<your-username>/<space-name> hf-space
# copy the project into hf-space/ (everything except .venv, data/ and .git)
```

Add this at the very top of `hf-space/README.md`:

```yaml
---
title: NoBluff
emoji: 🛡️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---
```

```bash
cd hf-space
git add . && git commit -m "Deploy NoBluff" && git push
```

The first build takes a while (PyTorch and models are installed into the image). Watch the **Logs** tab; when you see `API is up`, the app is live at `https://huggingface.co/spaces/<your-username>/<space-name>`.

## Notes
- Free Spaces sleep when unused and take about a minute to wake. Say so next to the link.
- Chat history and feedback live in SQLite on the Space's disk and reset on restart. Copy the stats you want to report before restarting.
- Test the image locally first: `docker build -t nobluff . && docker run --rm -p 7860:7860 --env-file .env -v ./data:/app/data nobluff`
