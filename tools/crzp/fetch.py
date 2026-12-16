"""Cached CRZP search and record detail with a shared throttle and a limited number of live reads."""
from __future__ import annotations

import contextlib
import os
import re
import threading
import time

from tools.crzp.source.client import CrzpSession, CrzpUnavailable, PERMALINK
from tools.crzp.source.parse import facet_actions, fold, parse_detail, parse_results, parse_rows, parse_rss
from tools.crzp.storage.cache import CrzpStore

LINKED_ROWS = 200  # the RSS export of CRZP is capped at 200 items
DEEP_ROWS = int(os.getenv("CRZP_DEEP_ROWS", "3000"))  # summaries: read in year ranges, several at once
PARALLEL = int(os.getenv("CRZP_PARALLEL", "3"))  # Year ranges read at the same time.
EXPANDED = ("Rok odovzdania", "Školiteľ")  # facets read in full when a result exceeds one page
MAX_ROWS = LINKED_ROWS
PREPARED_SECONDS = 120
SHARED_WAIT_SECONDS = 90  # The longest wait for the same search read by another question.
_prepared: list = []  # Sessions with the home page already loaded.
_prepared_lock = threading.Lock()
_preparing = {"on": False}  # a background home page load is running
_slots = threading.BoundedSemaphore(max(1, PARALLEL))  # Live CRZP reads at once.
_inflight: dict = {}  # search cache key -> Event set when its live read ends
_inflight_lock = threading.Lock()


@contextlib.contextmanager
def _slot(deadline: float | None = None):
    """One of the PARALLEL live reads, the wait ends at the deadline."""
    began = time.monotonic()
    if not _slots.acquire(timeout=None if deadline is None else max(0.0, deadline - began)):
        raise CrzpUnavailable("deadline")
    try:
        waited = time.monotonic() - began
        if waited >= 0.05:
            from tools.answers import timing
            timing.step("crzp_slot_wait", waited)
        yield
    finally:
        _slots.release()


_store = None
_store_lock = threading.Lock()
_status = {"last_success": None, "last_failure": None, "last_reason": None,
           "canary_ok": None, "canary_at": None, "canary_reason": None}


def record_outcome(error: Exception | None) -> None:
    if error is None:
        _status.update(last_success=time.time())
    else:
        _status.update(last_failure=time.time(), last_reason=str(error))


def record_canary(ok: bool, reason: str | None = None) -> None:
    _status.update(canary_ok=ok, canary_at=time.time(), canary_reason=reason)


def readiness() -> dict:
    """Health of the CRZP tool without contacting CRZP."""
    failed_last = bool(_status["last_failure"]) and (_status["last_success"] or 0) < _status["last_failure"]
    canary_failed = _status["canary_ok"] is False
    reason = _status["canary_reason"] if canary_failed else _status["last_reason"] if failed_last else None
    return {"ready": True, "status": "degraded" if failed_last or canary_failed else "ready", "reason": reason,
            "index_version": None, "cache": store().stats(),
            "structure_check": {"ok": _status["canary_ok"], "checked_at": _status["canary_at"]}}


def store() -> CrzpStore:
    global _store
    with _store_lock:
        if _store is None:
            _store = CrzpStore()
        return _store


def cache_key(text: str, years: tuple[int, int] | None, work_types: list[str] | None) -> str:
    key = " ".join(fold(text).split())
    if years:
        key += f" |years={years[0]}-{years[1]}"
    if work_types:
        key += " |types=" + ",".join(sorted(work_types))
    return key


def _attach_links(rows: list[dict], links: list[dict]) -> None:
    for row, link in zip(rows, links):
        if link["sid"] and fold(link["title"]) == fold(row["title"]):
            row["sid"] = link["sid"]
            row["url"] = PERMALINK.format(sid=link["sid"])


def prepare() -> None:
    """Load the home page in the background for the next search."""
    if os.getenv("CRZP_PREPARE", "1") == "0":
        return
    def run():
        session = None
        try:
            session = CrzpSession()
            session.load_home()
        except Exception:
            if session is not None:
                session.close()
            session = None
        with _prepared_lock:
            _preparing["on"] = False
            if session is not None:
                _prepared.append((time.monotonic(), session))
                while len(_prepared) > 1:
                    _prepared.pop(0)[1].close()
    with _prepared_lock:
        if _preparing["on"] or _prepared and time.monotonic() - _prepared[-1][0] < PREPARED_SECONDS:
            return
        _preparing["on"] = True
    try:
        threading.Thread(target=run, name="crzp-prepare", daemon=True).start()
    except Exception:
        with _prepared_lock:
            _preparing["on"] = False


def _session():
    with _prepared_lock:
        while _prepared:
            created, session = _prepared.pop()
            if time.monotonic() - created < PREPARED_SECONDS:
                return session
            session.close()
    return CrzpSession()


def _enough(hit: dict, links: bool, depth: int) -> bool:
    return ((hit.get("links", True) or not links)
            and (hit["complete"] or len(hit["rows"]) >= min(hit["total"], depth)))


def search(text: str, *, years: tuple[int, int] | None = None, work_types: list[str] | None = None,
           links: bool = True, depth: int = LINKED_ROWS, session_factory=None,
           cache: CrzpStore | None = None) -> dict:
    """Search result with total, facets and rows read to the given depth."""
    cache = cache or store()
    key = cache_key(text, years, work_types)
    hit = cache.get_search(key)
    served = _from_cache(hit, links, depth)
    if served is not None:
        return served
    with _inflight_lock:  # the same search read by another question right now: wait for it
        running = _inflight.get(key)
        owner = running is None
        if owner:
            running = _inflight[key] = threading.Event()
    if not owner:
        running.wait(SHARED_WAIT_SECONDS)
        hit = cache.get_search(key)
        served = _from_cache(hit, links, depth)
        if served is not None:
            return served  # A failed or shallower read of the other question is read here again.
    try:
        try:
            result = _search_live(text, years, work_types, links or bool(hit and hit.get("links")),
                                  session_factory or _session, depth)
        except CrzpUnavailable as error:
            record_outcome(error)
            raise
        record_outcome(None)
        result["fetched_at"] = time.time()
        cache.put_search(key, result)  # stored before the waiting questions are woken
    finally:
        if owner:
            with _inflight_lock:
                _inflight.pop(key, None)
            running.set()
    return {**result, "cached": False}


def _from_cache(hit: dict | None, links: bool, depth: int) -> dict | None:
    """The cached result when it is deep enough."""
    if hit is None or not _enough(hit, links, depth):
        return None
    if len(hit["rows"]) > depth:  # a deeper cached read: the same rows a shallow read would give
        hit = {**hit, "rows": hit["rows"][:depth], "complete": False}
    return {**hit, "cached": True}


def _expanded(session, first: dict, actions: dict) -> dict:
    """All values of the year and supervisor facets."""
    full = {}
    for title in EXPANDED:
        if title in actions and len(first["facets"].get(title, [])) >= 10:  # CRZP shows the top 10 only
            full[title] = session.show_all(actions[title])
        elif title in first["facets"]:
            full[title] = first["facets"][title]
    return full


def _search_live(text, years, work_types, links, session_factory, depth=LINKED_ROWS) -> dict:
    with _slot(), session_factory() as session:
        first = parse_results(session.search(text, years=years, work_types=work_types))
        actions = facet_actions(getattr(session, "content", "") or "")  # ids from the first result page
        rows = first["rows"]
        if first["total"] > len(rows) and depth > len(rows):  # up to 20 results: one page, no paging requests
            rows = parse_rows(session.set_page_size())
            while len(rows) < min(first["total"], depth):
                page = session.next_page()
                if page is None:
                    break
                more = parse_rows(page)
                if not more:
                    break
                rows += more
        rows = rows[:depth]
        if rows and links:
            _attach_links(rows[:LINKED_ROWS], parse_rss(session.rss_links()))
        if first["total"] > len(first["rows"]):  # last: after an expansion CRZP pages no more rows
            first["facets"] = {**first["facets"], **_expanded(session, first, actions)}
    return {"query": text, "years": list(years) if years else None, "work_types": work_types or None,
            "total": first["total"], "facets": first["facets"], "rows": rows, "complete": len(rows) >= first["total"],
            "links": links}


def detail(sid: str, *, session_factory=CrzpSession, cache: CrzpStore | None = None,
           deadline: float | None = None) -> dict:
    """One record by permalink id, read before the deadline."""
    cache = cache or store()
    hit = cache.get_detail(sid)
    if hit is not None:
        return hit
    try:
        with _slot(deadline), session_factory() as session:
            if deadline is not None:
                session.deadline = deadline
            record = parse_detail(session.detail_by_sid(sid))
    except CrzpUnavailable as error:
        if str(error) != "deadline":  # The caller's budget ran out, CRZP itself did not fail.
            record_outcome(error)
        raise
    record_outcome(None)
    record["url"] = PERMALINK.format(sid=record["sid"])
    cache.put_detail(sid, record)
    return record


WORKS_MAX = 20  # Works in one request.
WORKS_SCANNED_SEARCHES = 300  # newest cached searches looked through before a work is read from CRZP
# Time for the live reads of one call, the rest is named and read by a later call.
WORKS_BUDGET_SECONDS = float(os.getenv("CRZP_WORKS_BUDGET_SECONDS", "45"))
SID = re.compile(r"[0-9A-F]{16,64}")


def works(sids: list[str], *, cache: CrzpStore | None = None, session_factory=CrzpSession,
          budget: float | None = None) -> tuple[dict, dict]:
    """Metadata of several works by permalink id, from the cache first and always within the time budget."""
    deadline = time.monotonic() + (WORKS_BUDGET_SECONDS if budget is None else budget)
    cache = cache or store()
    wanted = list(dict.fromkeys(sids))[:WORKS_MAX]
    found, missing = {}, {}
    for sid in wanted:
        if not SID.fullmatch(sid):
            missing[sid] = "invalid_id"
            continue
        hit = cache.get_detail(sid)
        if hit is not None:
            found[sid] = hit
    looked_for = {sid for sid in wanted if sid not in found and sid not in missing}
    if looked_for:
        for row in cache.recent_rows(WORKS_SCANNED_SEARCHES):
            sid = row.get("sid")
            if sid in looked_for:
                found[sid] = row
                looked_for.discard(sid)
                if not looked_for:
                    break
    unread = [sid for sid in wanted if sid in looked_for]
    for position, sid in enumerate(unread):
        if time.monotonic() >= deadline:
            missing.update({rest: "crzp_slow" for rest in unread[position:]})
            break
        try:
            found[sid] = detail(sid, session_factory=session_factory, cache=cache, deadline=deadline)
        except CrzpUnavailable as error:
            reason = "crzp_slow" if str(error) == "deadline" or time.monotonic() >= deadline else "crzp_unavailable"
            missing.update({rest: reason for rest in unread[position:]})
            break
    return found, missing


_chunk_pool = {"pool": None}


def _pool():
    """One shared pool for year-range reads."""
    from concurrent.futures import ThreadPoolExecutor
    with _store_lock:
        if _chunk_pool["pool"] is None:
            _chunk_pool["pool"] = ThreadPoolExecutor(max_workers=max(1, PARALLEL), thread_name_prefix="crzp-range")
        return _chunk_pool["pool"]


def year_counts(result: dict) -> dict[int, int]:
    return {int(f["label"]): f["count"] for f in result["facets"].get("Rok odovzdania", [])
            if str(f["label"]).isdigit()}


def plan(counts: dict[int, int], years, cap: int, limit: int) -> list[tuple[int, int]]:
    """Year ranges, newest first, until enough records are planned."""
    low, high = years or (min(counts), max(counts))
    chunks, current, size, planned = [], [], 0, 0
    for year, count in sorted(((y, n) for y, n in counts.items() if low <= y <= high), reverse=True):
        if planned >= limit:
            break
        if current and size + count > cap:
            chunks.append((min(current), max(current)))
            current, size = [], 0
        current.append(year)
        size += count
        planned += count
    if current:
        chunks.append((min(current), max(current)))
    return chunks


def search_deep(text: str, *, years: tuple[int, int] | None = None, work_types: list[str] | None = None,
                links: bool = False, limit: int = DEEP_ROWS, cache: CrzpStore | None = None) -> dict:
    """Rows of a large result read in year ranges at once."""
    head = search(text, years=years, work_types=work_types, links=links,
                  depth=LINKED_ROWS if links else 20, cache=cache)
    if head["complete"]:
        return head
    counts = year_counts(head)
    if not counts:
        return search(text, years=years, work_types=work_types, links=links, depth=limit, cache=cache)
    wanted = min(head["total"], limit)
    cap = LINKED_ROWS if links else max(LINKED_ROWS, -(-wanted // PARALLEL))
    chunks = plan(counts, years, cap, limit)
    parts = list(_pool().map(lambda c: search(text, years=c, work_types=work_types, links=links,
                                              depth=LINKED_ROWS if links else limit, cache=cache), chunks))
    rows = [r for part in parts for r in part["rows"]][:limit]
    read_total = sum(part["total"] for part in parts)
    read = [t for t in (part.get("fetched_at") for part in [head, *parts]) if t]
    return {**head, "rows": rows, "complete": len(rows) >= head["total"], "chunks": chunks,
            "fetched_at": min(read) if read else None,
            "links": links, "cached": all(part.get("cached") for part in parts),
            "chunks_complete": all(part["complete"] for part in parts) and read_total >= head["total"]}
