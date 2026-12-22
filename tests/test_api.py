import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.history import ChatHistory
from tests.conftest import make_nobluff


@pytest.fixture
def client(nobluff, built):
    app = create_app(nobluff, ChatHistory(built.history_db))
    with TestClient(app) as c:
        yield c


def test_health(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["chunks"] > 0 and h["checker"] is True


def test_ask_feedback_sessions_and_stats(client):
    r = client.post("/ask", json={"question": "Does KFold shuffle the data before splitting?"})
    assert r.status_code == 200
    d = r.json()
    assert d["citations"] and d["message_id"] and not d["refused"]
    sid = d["session_id"]

    r2 = client.post("/ask", json={"question": "What is the best pizza topping in Naples?", "session_id": sid}).json()
    assert r2["session_id"] == sid and r2["refused"]

    assert client.post("/feedback", json={"message_id": d["message_id"], "rating": 1}).json()["ok"]
    assert client.post("/feedback", json={"message_id": 99999, "rating": 1}).status_code == 404
    msgs = client.get(f"/sessions/{sid}/messages").json()
    assert [m["role"] for m in msgs] == ["user", "assistant"] * 2 and msgs[1]["rating"] == 1
    stats = client.get("/stats").json()
    assert stats["questions"] == 2 and stats["positive_rate"] == 1.0 and stats["refused"] == 1

    assert client.delete(f"/sessions/{sid}").status_code == 200
    assert client.get(f"/sessions/{sid}/messages").status_code == 404


def test_check_endpoint(client):
    issues = client.post("/check", json={"code": "KMeans(n_cluster=3)"}).json()["issues"]
    assert issues and "n_clusters" in issues[0]["text"]


def test_missing_llm_gives_503(built, checker):
    nb = make_nobluff(built, checker)
    nb.llm = None
    with TestClient(create_app(nb, ChatHistory(built.history_db))) as c:
        r = c.post("/ask", json={"question": "Does KFold shuffle the data before splitting?"})
        assert r.status_code == 503 and "LLM_API_KEY" in r.json()["detail"]
