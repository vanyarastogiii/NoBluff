"""FastAPI backend.   uvicorn app.api:app --reload     ->  docs at http://localhost:8000/docs"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

import openai
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import get_settings
from app.history import ChatHistory
from app.index_download import ensure_index
from app.llm import LLMNotConfigured
from app.rag import NoBluff, build_nobluff

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("nobluff")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=4000,
                          examples=["What is the default number of trees in RandomForestClassifier?"])
    session_id: Optional[str] = Field(None, description="Omit to start a new chat.")


class FeedbackRequest(BaseModel):
    message_id: int
    rating: Optional[int] = Field(None, ge=0, le=1, description="1 = 👍, 0 = 👎, null = clear")


class CheckRequest(BaseModel):
    code: str = Field(..., max_length=20000, examples=["RandomForestClassifier(learning_rate=0.1)"])


def create_app(nobluff: Optional[NoBluff] = None, history: Optional[ChatHistory] = None) -> FastAPI:
    state: dict = {"nb": nobluff, "history": history}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        s = get_settings()
        if state["nb"] is None:
            ensure_index(s)
            log.info("Loading models and index (the first run downloads models from Hugging Face)...")
            state["nb"] = build_nobluff(s)
        if state["history"] is None:
            state["history"] = ChatHistory(state["nb"].s.history_db)
        if state["nb"].checker:
            _ = state["nb"].checker.registry   # warm up so the first question isn't slow
        yield

    app = FastAPI(title="NoBluff", version="1.0.0", lifespan=lifespan,
                  description="A scikit-learn assistant that cites every answer and catches made-up APIs.")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    def nb() -> NoBluff:
        return state["nb"]

    def hist() -> ChatHistory:
        return state["history"]

    @app.get("/", include_in_schema=False)
    def home():
        return {"message": "NoBluff backend is running. Open the chat UI at http://localhost:8501 "
                           "(start it with: streamlit run ui/streamlit_app.py). API docs: /docs"}

    @app.get("/health")
    def health():
        n = nb()
        s = n.s
        return {
            "status": "ok",
            "sklearn_version": n.version,
            "chunks": len(n.retriever.chunks),
            "retrieval_mode": s.retrieval_mode,
            "reranker": s.reranker_model if s.use_reranker else None,
            "embedding_model": s.embedding_model,
            "llm_model": s.llm_model,
            "llm_configured": n.llm is not None,
            "checker": n.checker is not None and s.use_checker,
            "run_code": n.runner is not None and s.run_code,
            "query_expansion": s.query_expansion,
        }

    @app.post("/ask")
    def ask(req: AskRequest):
        h = hist()
        sid = req.session_id if req.session_id and h.session_exists(req.session_id) else h.create_session()
        past = h.recent_turns(sid, 2 * nb().s.history_turns)
        try:
            result = nb().answer(req.question, history=past)
        except LLMNotConfigured as e:
            raise HTTPException(503, str(e))
        except (openai.APIError, RuntimeError) as e:
            log.exception("LLM call failed")
            raise HTTPException(502, f"The language model call failed: {e}")
        data = result.to_dict()
        h.add_message(sid, "user", req.question)
        mid = h.add_message(sid, "assistant", result.answer, extra={
            k: data[k] for k in ("citations", "refused", "refusal_reason", "standalone_question", "question_issues",
                                 "draft_issues", "api_issues", "code_run", "draft_code_error", "timings_ms")})
        return {"session_id": sid, "message_id": mid, **data}

    @app.post("/check")
    def check(req: CheckRequest):
        """Run only the made-up-API checker on a piece of code or text."""
        if nb().checker is None:
            raise HTTPException(503, "scikit-learn is not installed, so the checker is unavailable.")
        issues = nb().checker.check_text(req.code if "```" in req.code else f"```\n{req.code}\n```")
        return {"sklearn_version": nb().version, "issues": [i.to_dict() | {"text": i.render()} for i in issues]}

    @app.post("/feedback")
    def feedback(req: FeedbackRequest):
        if not hist().rate(req.message_id, req.rating):
            raise HTTPException(404, "Answer not found")
        return {"ok": True}

    @app.get("/stats")
    def stats():
        return hist().stats()

    @app.get("/sessions")
    def sessions():
        return hist().list_sessions()

    @app.get("/sessions/{sid}/messages")
    def session_messages(sid: str):
        if not hist().session_exists(sid):
            raise HTTPException(404, "Session not found")
        return hist().get_messages(sid)

    @app.delete("/sessions/{sid}")
    def delete_session(sid: str):
        if not hist().delete_session(sid):
            raise HTTPException(404, "Session not found")
        return {"deleted": sid}

    return app


app = create_app()
