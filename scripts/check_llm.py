"""Check your LLM settings before running anything else.

    python scripts\\check_llm.py            # one test call
    python scripts\\check_llm.py --list     # model names your key can use (paste them into LLM_MODEL as shown)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import openai  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.llm import OpenAICompatibleLLM  # noqa: E402

HINTS = {
    401: "The API key was rejected. Check LLM_API_KEY and that it belongs to this provider (LLM_BASE_URL).",
    403: "The key isn't allowed to use this model. Pick another with --list.",
    404: "This model name doesn't exist (or was retired) at this provider. Pick one from --list.",
    429: "Too many requests: the model is busy or you hit the free limit. Wait a minute, or pick another model.",
    503: "The provider's servers for this model are overloaded right now. Wait a minute, or pick another model.",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--filter", default="")
    args = ap.parse_args()
    s = get_settings()
    print(f"Base URL: {s.llm_base_url}\nModel:    {s.llm_model}\nKey set:  {'yes' if s.llm_api_key else 'NO'}")
    if not s.llm_api_key:
        print("\nAdd LLM_API_KEY to .env first.")
        return 1
    if args.list:
        client = openai.OpenAI(base_url=s.llm_base_url, api_key=s.llm_api_key)
        ids = sorted(m.id.removeprefix("models/") for m in client.models.list() if args.filter.lower() in m.id.lower())
        print(f"\n{len(ids)} models (use the name exactly as shown):\n" + "\n".join(f"  {i}" for i in ids))
        return 0
    llm = OpenAICompatibleLLM(s.llm_base_url, s.llm_api_key, s.llm_model, max_tokens=s.llm_max_tokens,
                              max_retries=0, reasoning_effort=s.llm_reasoning_effort)
    try:
        reply = llm.chat([{"role": "user", "content": "Reply with exactly: OK"}])
        print(f"\nResponse: {reply!r}\nYour LLM setup works.")
        return 0
    except openai.APIStatusError as e:
        print(f"\nCall failed with error {e.status_code}: {HINTS.get(e.status_code, '')}\nDetails: {e.message[:300]}")
    except openai.APIConnectionError:
        print("\nCouldn't connect. Check your internet connection and LLM_BASE_URL.")
    except RuntimeError as e:
        print(f"\n{e}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
