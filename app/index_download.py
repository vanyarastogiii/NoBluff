"""For deployment: fetch a pre-built index from a Hugging Face dataset repo.

Building the index on a free server is slow, so you build it once on your laptop,
upload it with `python scripts/publish_index.py`, and the server downloads it on
startup when INDEX_REPO is set.
"""
from __future__ import annotations

import logging

from app.config import Settings

log = logging.getLogger(__name__)


def ensure_index(s: Settings) -> None:
    if s.chunks_file().exists() or not s.index_repo:
        return
    from huggingface_hub import snapshot_download

    log.info("Index not found locally; downloading %s ...", s.index_repo)
    snapshot_download(repo_id=s.index_repo, repo_type="dataset", local_dir=str(s.index_dir))
    log.info("Index downloaded to %s", s.index_dir)
