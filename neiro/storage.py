from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ChatStore:
    """Small SQLite store. Each operation opens its own connection for thread safety."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user','assistant','system')),
                    content TEXT NOT NULL,
                    attachments TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_chat_created
                    ON messages(chat_id, created_at);
                """
            )

    def _connect(self):
        db = sqlite3.connect(self.db_path, timeout=20)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def create_chat(self, title: str = "Новый чат") -> str:
        chat_id = uuid4().hex
        now = _now()
        with self._connect() as db:
            db.execute(
                "INSERT INTO chats(id,title,created_at,updated_at) VALUES(?,?,?,?)",
                (chat_id, title[:80], now, now),
            )
        return chat_id

    def ensure_chat(self) -> str:
        chats = self.list_chats()
        return chats[0]["id"] if chats else self.create_chat()

    def list_chats(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT id,title,created_at,updated_at FROM chats ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def add_message(
        self,
        chat_id: str,
        role: str,
        content: str,
        attachments: list[str] | None = None,
    ) -> str:
        if role not in {"user", "assistant", "system"}:
            raise ValueError("Unsupported message role")
        message_id = uuid4().hex
        now = _now()
        clean_attachments = [str(x) for x in (attachments or [])]
        with self._connect() as db:
            exists = db.execute("SELECT title FROM chats WHERE id=?", (chat_id,)).fetchone()
            if exists is None:
                raise KeyError("Chat does not exist")
            db.execute(
                """INSERT INTO messages(id,chat_id,role,content,attachments,created_at)
                   VALUES(?,?,?,?,?,?)""",
                (message_id, chat_id, role, content, json.dumps(clean_attachments), now),
            )
            if role == "user" and exists["title"] == "Новый чат":
                title = " ".join(content.split())[:48] or "Чат с изображением"
                db.execute(
                    "UPDATE chats SET title=?,updated_at=? WHERE id=?",
                    (title, now, chat_id),
                )
            else:
                db.execute("UPDATE chats SET updated_at=? WHERE id=?", (now, chat_id))
        return message_id

    def get_messages(self, chat_id: str, limit: int = 40) -> list[dict]:
        limit = max(1, min(int(limit), 200))
        with self._connect() as db:
            rows = db.execute(
                """SELECT id,chat_id,role,content,attachments,created_at
                   FROM messages WHERE chat_id=?
                   ORDER BY created_at DESC LIMIT ?""",
                (chat_id, limit),
            ).fetchall()
        result = []
        for row in reversed(rows):
            item = dict(row)
            try:
                item["attachments"] = json.loads(item["attachments"] or "[]")
            except json.JSONDecodeError:
                item["attachments"] = []
            result.append(item)
        return result

    def reset_chat(self, chat_id: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM messages WHERE chat_id=?", (chat_id,))
            db.execute(
                "UPDATE chats SET title='Новый чат',updated_at=? WHERE id=?",
                (_now(), chat_id),
            )

    def delete_chat(self, chat_id: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM chats WHERE id=?", (chat_id,))
