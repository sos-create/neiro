from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import app_data_dir


PROFILE_FIELDS = {
    "character_name",
    "game_class",
    "specialization",
    "level",
    "location",
    "ap",
    "dp",
    "skill_points",
}
INTEGER_LIMITS = {
    "level": (1, 100),
    "ap": (0, 2000),
    "dp": (0, 2000),
    "skill_points": (0, 100000),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ProfileStore:
    """Small SQLite-backed character notebook. All writes are serialized."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            path = app_data_dir() / "profile.sqlite3"
        elif str(db_path) == ":memory:":
            path = ":memory:"
        else:
            path = Path(db_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)

        self.path = path
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(str(path), check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA busy_timeout = 5000")
        if str(path) != ":memory:":
            self._connection.execute("PRAGMA journal_mode = WAL")
        self._create_schema()

    def _create_schema(self) -> None:
        with self._lock, self._connection:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS profile (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    character_name TEXT NOT NULL DEFAULT '',
                    game_class TEXT NOT NULL DEFAULT 'Ниндзя',
                    specialization TEXT NOT NULL DEFAULT '',
                    level INTEGER,
                    location TEXT NOT NULL DEFAULT '',
                    ap INTEGER,
                    dp INTEGER,
                    skill_points INTEGER,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS equipment (
                    slot TEXT PRIMARY KEY,
                    item_name TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS resources (
                    name TEXT PRIMARY KEY COLLATE NOCASE,
                    amount REAL NOT NULL CHECK (amount >= 0),
                    unit TEXT NOT NULL DEFAULT 'шт.',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS quests (
                    name TEXT PRIMARY KEY COLLATE NOCASE,
                    status TEXT NOT NULL,
                    reward TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    field TEXT NOT NULL,
                    old_value TEXT NOT NULL DEFAULT '',
                    new_value TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )
            self._connection.execute(
                """
                INSERT OR IGNORE INTO profile
                    (id, character_name, game_class, specialization, location, updated_at)
                VALUES (1, '', 'Ниндзя', '', '', ?)
                """,
                (utc_now(),),
            )

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def get_profile(self) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM profile WHERE id = 1"
            ).fetchone()
            return dict(row) if row else {}

    def update_profile(self, updates: dict[str, Any], source: str = "manual") -> list[str]:
        invalid = set(updates) - PROFILE_FIELDS
        if invalid:
            raise ValueError("Unsupported profile fields: " + ", ".join(sorted(invalid)))

        normalized: dict[str, Any] = {}
        for field, value in updates.items():
            if value is None and field in INTEGER_LIMITS:
                normalized[field] = None
            elif field in INTEGER_LIMITS:
                try:
                    number = int(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{field} must be an integer") from exc
                lower, upper = INTEGER_LIMITS[field]
                if not lower <= number <= upper:
                    raise ValueError(f"{field} must be between {lower} and {upper}")
                normalized[field] = number
            elif field == "character_name":
                normalized[field] = str(value).strip()[:80]
            elif field == "game_class":
                normalized[field] = str(value).strip()[:40]
            elif field == "specialization":
                normalized[field] = str(value).strip()[:40]
            elif field == "location":
                normalized[field] = str(value).strip()[:120]

        if not normalized:
            return []

        changed: list[str] = []
        now = utc_now()
        with self._lock, self._connection:
            current = self.get_profile()
            for field, value in normalized.items():
                old = current.get(field)
                if old == value:
                    continue
                self._connection.execute(
                    f"UPDATE profile SET {field} = ?, updated_at = ? WHERE id = 1",
                    (value, now),
                )
                self._connection.execute(
                    """
                    INSERT INTO history(category, field, old_value, new_value, created_at)
                    VALUES ('profile', ?, ?, ?, ?)
                    """,
                    (field, "" if old is None else str(old), "" if value is None else str(value), now),
                )
                changed.append(field)
        return changed

    def set_equipment(
        self, slot: str, item_name: str, details: dict[str, Any] | None = None
    ) -> None:
        slot = slot.strip()[:60]
        item_name = item_name.strip()[:160]
        if not slot or not item_name:
            raise ValueError("Equipment slot and item name are required")

        now = utc_now()
        details_json = json.dumps(details or {}, ensure_ascii=False)
        with self._lock, self._connection:
            old_row = self._connection.execute(
                "SELECT item_name FROM equipment WHERE slot = ?", (slot,)
            ).fetchone()
            old = old_row["item_name"] if old_row else ""
            self._connection.execute(
                """
                INSERT INTO equipment(slot, item_name, details_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(slot) DO UPDATE SET
                    item_name = excluded.item_name,
                    details_json = excluded.details_json,
                    updated_at = excluded.updated_at
                """,
                (slot, item_name, details_json, now),
            )
            if old != item_name:
                self._connection.execute(
                    """
                    INSERT INTO history(category, field, old_value, new_value, created_at)
                    VALUES ('equipment', ?, ?, ?, ?)
                    """,
                    (slot, old, item_name, now),
                )

    def get_equipment(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM equipment ORDER BY slot"
            ).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                item["details"] = json.loads(item.pop("details_json"))
                result.append(item)
            return result

    def set_resource(self, name: str, amount: float, unit: str = "шт.") -> None:
        name = name.strip()[:120]
        if not name:
            raise ValueError("Resource name is required")
        amount = float(amount)
        if amount < 0:
            raise ValueError("Resource amount cannot be negative")
        unit = unit.strip()[:20] or "шт."
        now = utc_now()
        with self._lock, self._connection:
            old_row = self._connection.execute(
                "SELECT amount, unit FROM resources WHERE name = ?", (name,)
            ).fetchone()
            old = f"{old_row['amount']} {old_row['unit']}" if old_row else ""
            new = f"{amount:g} {unit}"
            self._connection.execute(
                """
                INSERT INTO resources(name, amount, unit, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    amount = excluded.amount,
                    unit = excluded.unit,
                    updated_at = excluded.updated_at
                """,
                (name, amount, unit, now),
            )
            if old != new:
                self._connection.execute(
                    """
                    INSERT INTO history(category, field, old_value, new_value, created_at)
                    VALUES ('resource', ?, ?, ?, ?)
                    """,
                    (name, old, new, now),
                )

    def get_resources(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM resources ORDER BY name COLLATE NOCASE"
            ).fetchall()
            return [dict(row) for row in rows]

    def set_quest(
        self, name: str, status: str = "active", reward: str = "", notes: str = ""
    ) -> None:
        name = name.strip()[:180]
        status = status.strip().lower()
        if not name:
            raise ValueError("Quest name is required")
        if status not in {"active", "completed", "abandoned", "unknown"}:
            raise ValueError("Unsupported quest status")
        now = utc_now()
        with self._lock, self._connection:
            old_row = self._connection.execute(
                "SELECT status FROM quests WHERE name = ?", (name,)
            ).fetchone()
            old = old_row["status"] if old_row else ""
            self._connection.execute(
                """
                INSERT INTO quests(name, status, reward, notes, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    status = excluded.status,
                    reward = excluded.reward,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (name, status, reward[:300], notes[:1000], now),
            )
            if old != status:
                self._connection.execute(
                    """
                    INSERT INTO history(category, field, old_value, new_value, created_at)
                    VALUES ('quest', ?, ?, ?, ?)
                    """,
                    (name, old, status, now),
                )

    def get_quests(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM quests ORDER BY updated_at DESC"
            ).fetchall()
            return [dict(row) for row in rows]

    def add_note(self, content: str) -> int:
        content = content.strip()
        if not content:
            raise ValueError("Note cannot be empty")
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "INSERT INTO notes(content, created_at) VALUES (?, ?)",
                (content[:4000], utc_now()),
            )
            return int(cursor.lastrowid)

    def get_notes(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM notes ORDER BY id DESC LIMIT ?", (max(1, min(limit, 500)),)
            ).fetchall()
            return [dict(row) for row in rows]

    def get_history(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM history ORDER BY id DESC LIMIT ?",
                (max(1, min(limit, 500)),),
            ).fetchall()
            return [dict(row) for row in rows]

    def snapshot(self) -> dict[str, Any]:
        return {
            "profile": self.get_profile(),
            "equipment": self.get_equipment(),
            "resources": self.get_resources(),
            "quests": self.get_quests(),
        }
