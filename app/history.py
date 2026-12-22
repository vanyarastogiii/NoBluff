"""Chat history and 👍/👎 feedback in SQLite (a single file; fine for one server)."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    extra       TEXT,                 -- JSON: citations, refusal, checker results, timings
    rating      INTEGER,              -- 1 = 👍, 0 = 👎, NULL = no feedback
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ChatHistory:
    def __init__(self, db_path: Path | str):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---- sessions ----
    def create_session(self, title: str = "New chat") -> str:
        sid = uuid.uuid4().hex[:12]
        with self._conn() as c:
            c.execute("INSERT INTO sessions VALUES (?, ?, ?)", (sid, title[:80], _now()))
        return sid

    def session_exists(self, sid: str) -> bool:
        with self._conn() as c:
            return c.execute("SELECT 1 FROM sessions WHERE id = ?", (sid,)).fetchone() is not None

    def list_sessions(self, limit: int = 30) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("""SELECT s.id, s.title, s.created_at, COUNT(m.id) AS messages
                                FROM sessions s LEFT JOIN messages m ON m.session_id = s.id
                                GROUP BY s.id ORDER BY s.created_at DESC, s.rowid DESC LIMIT ?""", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def delete_session(self, sid: str) -> bool:
        with self._conn() as c:
            return c.execute("DELETE FROM sessions WHERE id = ?", (sid,)).rowcount > 0

    # ---- messages ----
    def add_message(self, sid: str, role: str, content: str, extra: dict | None = None) -> int:
        with self._conn() as c:
            cur = c.execute("INSERT INTO messages (session_id, role, content, extra, created_at) VALUES (?, ?, ?, ?, ?)",
                            (sid, role, content, json.dumps(extra) if extra else None, _now()))
            if role == "user":   # name the chat after its first question
                c.execute("UPDATE sessions SET title = ? WHERE id = ? AND title = 'New chat'", (content[:60], sid))
            return cur.lastrowid

    def get_messages(self, sid: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT id, role, content, extra, rating, created_at FROM messages "
                             "WHERE session_id = ? ORDER BY id", (sid,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["extra"] = json.loads(d["extra"]) if d["extra"] else None
            out.append(d)
        return out

    def recent_turns(self, sid: str, n_messages: int) -> list[dict]:
        msgs = self.get_messages(sid)[-n_messages:] if n_messages > 0 else []
        return [{"role": m["role"], "content": m["content"]} for m in msgs]

    def rated_answers(self, rating: int) -> list[dict]:
        """Answers with a given rating (0 = 👎), each with the question that came before it."""
        with self._conn() as c:
            rows = c.execute(
                """SELECT a.id, a.session_id, a.content AS answer, a.extra, a.created_at,
                          (SELECT q.content FROM messages q WHERE q.session_id = a.session_id AND q.id < a.id
                           AND q.role = 'user' ORDER BY q.id DESC LIMIT 1) AS question
                   FROM messages a WHERE a.role = 'assistant' AND a.rating = ? ORDER BY a.id""", (rating,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["extra"] = json.loads(d["extra"]) if d["extra"] else {}
            out.append(d)
        return out

    # ---- feedback and stats ----
    def rate(self, message_id: int, rating: int | None) -> bool:
        with self._conn() as c:
            return c.execute("UPDATE messages SET rating = ? WHERE id = ? AND role = 'assistant'",
                             (rating, message_id)).rowcount > 0

    def stats(self) -> dict:
        with self._conn() as c:
            q = c.execute("SELECT COUNT(*) FROM messages WHERE role = 'user'").fetchone()[0]
            sessions = c.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            up = c.execute("SELECT COUNT(*) FROM messages WHERE rating = 1").fetchone()[0]
            down = c.execute("SELECT COUNT(*) FROM messages WHERE rating = 0").fetchone()[0]
            extras = [json.loads(r[0]) for r in c.execute(
                "SELECT extra FROM messages WHERE role = 'assistant' AND extra IS NOT NULL").fetchall()]
        refused = sum(1 for e in extras if e.get("refused"))
        caught = sum(1 for e in extras if e.get("draft_issues") or e.get("question_issues"))
        return {"questions": q, "chats": sessions, "thumbs_up": up, "thumbs_down": down,
                "positive_rate": round(up / (up + down), 3) if up + down else None,
                "refused": refused, "made_up_apis_caught": caught}
