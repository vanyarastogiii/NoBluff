"""Download scikit-learn's source code (docs included) at the pinned release.

    python -m ingest.fetch_sklearn

Uses `git clone --depth 1 --branch <version>`, so only that one release is
downloaded (~40 MB), into data/raw/scikit-learn.
"""
from __future__ import annotations

import shutil
import subprocess
import sys

from app.config import get_settings


def installed_sklearn_version() -> str | None:
    try:
        import sklearn
        return sklearn.__version__
    except ImportError:
        return None


def main() -> None:
    s = get_settings()
    dest = s.sklearn_src
    if dest.exists():
        tag = subprocess.run(["git", "-C", str(dest), "describe", "--tags", "--exact-match"],
                             capture_output=True, text=True).stdout.strip()
        if tag == s.sklearn_version:
            print(f"Already downloaded: scikit-learn {tag} in {dest}")
        else:
            print(f"{dest} holds {tag or 'an unknown version'}, but SKLEARN_VERSION is {s.sklearn_version}. Re-downloading.")
            shutil.rmtree(dest)
    if not dest.exists():
        if shutil.which("git") is None:
            sys.exit("git is not installed or not on PATH.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/{s.github_repo}.git"
        print(f"Cloning {url} at {s.sklearn_version} ...")
        subprocess.run(["git", "-c", "advice.detachedHead=false", "clone", "--depth", "1",
                        "--branch", s.sklearn_version, url, str(dest)], check=True)
        print(f"Done: {dest}")

    installed = installed_sklearn_version()
    if installed != s.sklearn_version:
        print(f"\nWARNING: installed scikit-learn is {installed}, but you are indexing {s.sklearn_version}.\n"
              f"The made-up-function checker uses the installed version. Fix with:\n"
              f"    pip install scikit-learn=={s.sklearn_version}")


if __name__ == "__main__":
    main()
