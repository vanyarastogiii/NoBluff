# One container runs the FastAPI backend (port 8000, internal) and the Streamlit UI
# (port $PORT, 7860 by default, which is what Hugging Face Spaces expects).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=7860 \
    API_URL=http://127.0.0.1:8000

# Hugging Face Spaces runs containers as uid 1000
RUN useradd -m -u 1000 user && mkdir -p /app && chown user /app
WORKDIR /app

# CPU-only PyTorch first, so pip doesn't pull ~2 GB of GPU libraries
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

USER user

# Bake the models into the image: faster cold starts
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('${EMBEDDING_MODEL}'); CrossEncoder('${RERANKER_MODEL}')"

# The index comes either from data/index copied below (local builds) or is
# downloaded at startup from the Hugging Face dataset named in INDEX_REPO.
COPY --chown=user . .
RUN chmod +x start.sh

EXPOSE 7860
CMD ["./start.sh"]
