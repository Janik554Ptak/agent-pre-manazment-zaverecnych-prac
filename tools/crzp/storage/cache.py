"""SQLite cache of CRZP searches and records."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

from tools.rag.common import DATA_DIR

SEARCH_TTL = float(os.getenv("CRZP_SEARCH_TTL_SECONDS", str(7 * 86400)))
DETAIL_TTL = float(os.getenv("CRZP_DETAIL_TTL_SECONDS", str(30 * 86400)))
SCHEMA = 2  # 2: school and workplace split, CRZP work type ids


def default_path() -> Path:
    return Path(os.getenv("CRZP_DB_FILE", str(DATA_DIR / "crzp" / "crzp.sqlite")))


class CrzpStore:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or default_path())
        self._lock = threading.Lock()
        self._ready = False

    def _connect(self) -> sqlite3.Connection:
        if not self._ready:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10)
        if not self._ready:
            with self._lock:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS searches (
                        query TEXT PRIMARY KEY, fetched_at REAL NOT NULL, payload TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS details (
                        sid TEXT PRIMARY KEY, fetched_at REAL NOT NULL, payload TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS relevance (
                        topic TEXT NOT NULL, work TEXT NOT NULL, verdict TEXT NOT NULL, judged_at REAL NOT NULL,
                        PRIMARY KEY (topic, work));
                    CREATE INDEX IF NOT EXISTS searches_fetched_at ON searches (fetched_at);
                    """
                )
                self._ready = True
        return connection

    def _get(self, table: str, key_column: str, key: str, ttl: float) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT fetched_at, payload FROM {table} WHERE {key_column} = ?", (key,)).fetchone()
        if row is None or time.time() - row[0] > ttl:
            return None
        payload = json.loads(row[1])
        if payload.get("schema") != SCHEMA:
            return None
        payload["fetched_at"] = row[0]  # When CRZP was read.
        return payload

    def _put(self, table: str, key: str, payload: dict) -> None:
        with self._connect() as connection:
            connection.execute(f"INSERT OR REPLACE INTO {table} VALUES (?, ?, ?)",
                               (key, time.time(), json.dumps({**payload, "schema": SCHEMA}, ensure_ascii=False)))

    def get_search(self, query: str) -> dict | None:
        return self._get("searches", "query", query, SEARCH_TTL)

    def put_search(self, query: str, payload: dict) -> None:
        self._put("searches", query, payload)

    def get_detail(self, sid: str) -> dict | None:
        return self._get("details", "sid", sid, DETAIL_TTL)

    def put_detail(self, sid: str, payload: dict) -> None:
        self._put("details", sid, payload)

    def cached_rows(self, ttl: float | None = None):
        """Every row of every cached search."""
        if not self.path.exists():
            return
        with self._connect() as connection:
            items = connection.execute("SELECT fetched_at, payload FROM searches").fetchall()
        for fetched_at, payload in items:
            if ttl is not None and time.time() - fetched_at > ttl:
                continue
            value = json.loads(payload)
            if value.get("schema") == SCHEMA:
                yield from value.get("rows", [])

    def recent_rows(self, searches: int):
        """Rows of the newest cached searches, the newest first."""
        if not self.path.exists():
            return
        connection = self._connect()
        try:
            for (payload,) in connection.execute(
                    "SELECT payload FROM searches ORDER BY fetched_at DESC LIMIT ?", (searches,)):
                value = json.loads(payload)
                if value.get("schema") == SCHEMA:
                    yield from value.get("rows", [])
        finally:
            connection.close()

    def stats(self) -> dict:
        if not self.path.exists():
            return {"searches": 0, "details": 0}
        with self._connect() as connection:
            return {t: connection.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("searches", "details")}

    def get_verdicts(self, topic: str, works: list[str]) -> dict[str, str]:
        """Stored topic verdicts."""
        if not works:
            return {}
        found = {}
        with self._connect() as connection:
            for start in range(0, len(works), 500):
                part = works[start:start + 500]
                found.update(connection.execute(
                    f"SELECT work, verdict FROM relevance WHERE topic = ? AND work IN ({','.join('?' * len(part))})",
                    (topic, *part)).fetchall())
        return found

    def put_verdicts(self, topic: str, verdicts: dict[str, str]) -> None:
        now = time.time()
        with self._connect() as connection:
            connection.executemany("INSERT OR REPLACE INTO relevance VALUES (?, ?, ?, ?)",
                                   [(topic, work, verdict, now) for work, verdict in verdicts.items()])
