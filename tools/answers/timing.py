"""Where the time of one answer goes, logged locally without user text."""
from __future__ import annotations

import contextvars
import hashlib
import json
import os
import threading
import time

_current: contextvars.ContextVar[dict | None] = contextvars.ContextVar("answer_timing", default=None)
_write_lock = threading.Lock()


def start(question: str, engine: str) -> contextvars.Token:
    record = {"q": hashlib.sha256(question.encode()).hexdigest()[:12], "engine": engine, "started": time.monotonic(),
              "steps": {}, "model_calls": 0, "model_seconds": 0.0, "_lock": threading.Lock()}
    return _current.set(record)


def step(name: str, seconds: float) -> None:
    record = _current.get()
    if record is not None:
        with record["_lock"]:
            record["steps"][name] = round(record["steps"].get(name, 0.0) + seconds, 2)


def model_call(seconds: float, kind: str = "", prompt_chars: int = 0) -> None:
    record = _current.get()
    if record is not None:
        with record["_lock"]:
            record["model_calls"] += 1
            record["model_seconds"] = round(record["model_seconds"] + seconds, 2)
            record.setdefault("calls", []).append({"s": round(seconds, 2), "kind": kind[:60], "chars": prompt_chars})


def note(name: str, value) -> None:
    """A short machine label, never user text."""
    record = _current.get()
    if record is not None:
        with record["_lock"]:
            record.setdefault("notes", {})[name] = value


def finish(token: contextvars.Token, status: str | None) -> dict | None:
    record = _current.get()
    _current.reset(token)
    if record is None:
        return None
    out = {k: v for k, v in record.items() if not k.startswith("_") and k != "started"}
    out.update(total=round(time.monotonic() - record["started"], 2), status=status,
               at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if os.getenv("ANSWER_TIMING_LOG", "1") != "0":
        try:
            from tools.rag.common import DB_FILE
            path = DB_FILE.parent / "logs" / "answer_timings.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with _write_lock, path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(out, ensure_ascii=False) + "\n")
        except OSError:
            pass
    return out


def trace(question: str, engine: str, follow_up: bool, result: dict, record: dict | None) -> None:
    """Question and answer text of a test session, written only while tracing is enabled."""
    try:
        from tools.rag.common import DB_FILE
        folder = DB_FILE.parent / "logs"
        if not (folder / "answer_trace.enabled").exists():
            return
        row = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "engine": engine, "follow_up": follow_up,
               "question": question, "status": result.get("status"), "reason": result.get("reason"),
               "answer": (result.get("answer") or "")[:8000],
               "total": (record or {}).get("total"), "model_calls": (record or {}).get("model_calls")}
        with _write_lock, (folder / "answer_trace.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:
        pass


def audit(row: dict) -> None:
    """Why an answer was rejected, written only while the audit log is enabled."""
    try:
        from tools.rag.common import DB_FILE
        folder = DB_FILE.parent / "logs"
        if not (folder / "answer_audit.enabled").exists():
            return
        record = _current.get()
        out = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "q": (record or {}).get("q"), **row}
        with _write_lock, (folder / "answer_audit.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(out, ensure_ascii=False, default=str) + "\n")
    except (OSError, TypeError, ValueError):
        pass
