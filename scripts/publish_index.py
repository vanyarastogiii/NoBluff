"""Upload your built index to a Hugging Face dataset repo, for deployment.

    huggingface-cli login                                   # once
    python scripts/publish_index.py your-username/nobluff-index

Then set INDEX_REPO=your-username/nobluff-index on the server; it downloads the
index at startup instead of building it.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import HfApi  # noqa: E402

from app.config import get_settings  # noqa: E402


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    repo = sys.argv[1]
    s = get_settings()
    if not s.chunks_file().exists():
        sys.exit("No index to upload. Run python -m ingest.build_index first.")
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", exist_ok=True, private=False)
    keep = [s.chunks_file().name, f"{s.bm25_dir().name}/*", "chroma/*", "chroma/**/*", "api_names.json"]
    api.upload_folder(folder_path=str(s.index_dir), repo_id=repo, repo_type="dataset", allow_patterns=keep)
    print(f"Uploaded {s.index_dir} to https://huggingface.co/datasets/{repo}")


if __name__ == "__main__":
    main()
