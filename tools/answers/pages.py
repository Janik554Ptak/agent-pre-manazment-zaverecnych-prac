"""The rest of a long list answer, stored for 24 hours under a random id."""
from __future__ import annotations

import json
import secrets
import sqlite3
import threading
import time
from pathlib import Path

LIFETIME = 24 * 3600
_lock = threading.Lock()


def _file() -> Path:
    from tools.answers.context_store import store_file
    return store_file()


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(_file(), timeout=10)
    connection.execute("CREATE TABLE IF NOT EXISTS pages (id TEXT PRIMARY KEY, expires REAL, payload TEXT)")
    return connection


def put(items: list[dict], meta: dict | None = None) -> str | None:
    """Store the remaining items and return their id."""
    if not items:
        return None
    page_id = secrets.token_urlsafe(12)
    payload = json.dumps({"items": items, "meta": meta or {}}, ensure_ascii=False)
    try:
        with _lock, _connect() as connection:
            connection.execute("DELETE FROM pages WHERE expires < ?", (time.time(),))
            connection.execute("INSERT INTO pages VALUES (?, ?, ?)", (page_id, time.time() + LIFETIME, payload))
        return page_id
    except (sqlite3.Error, OSError):
        return None


def get(page_id: str | None) -> dict | None:
    if not isinstance(page_id, str) or not page_id:
        return None
    try:
        with _lock, _connect() as connection:
            row = connection.execute("SELECT payload FROM pages WHERE id = ? AND expires >= ?",
                                     (page_id, time.time())).fetchone()
    except (sqlite3.Error, OSError):
        return None
    return json.loads(row[0]) if row else None
