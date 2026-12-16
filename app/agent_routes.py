"""Read-only data tools for the host model that return published records with their source URLs."""
from __future__ import annotations

import logging
import re
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field

from app.security import require_search_api_key

logger = logging.getLogger(__name__)
agent_router = APIRouter(prefix="/agent", dependencies=[Depends(require_search_api_key)], include_in_schema=False)

WorkType = Literal["bachelor_thesis", "diploma_thesis", "doctoral_thesis", "bachelor_project", "diploma_project",
                   "team_project", "research_project"]
Operation = Literal["tag_counts", "work_type_counts", "works_by_year", "tag_timeline", "supervisors",
                    "shared_tag_pairs", "similar_students", "isolated_students", "related_tags"]
SEARCH_TEXT_LIMIT = 900


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class StudentsRequest(Strict):
    year: int | None = Field(default=None, ge=1990, le=2100, description="Rok práce (nie začiatku štúdia).")
    start_year: int | None = Field(default=None, ge=1990, le=2100)
    tag: str | None = Field(default=None, min_length=1, max_length=60)
    supervisor: str | None = Field(default=None, min_length=2, max_length=80)
    work_type: WorkType | None = None
    text: str | None = Field(default=None, min_length=2, max_length=120)
    kind: Literal["student", "intern"] | None = "student"


class StudentRequest(Strict):
    name: str = Field(min_length=2, max_length=120)


class GraphToolRequest(Strict):
    operation: Operation
    tag: str | None = Field(default=None, min_length=1, max_length=60)
    student: str | None = Field(default=None, min_length=2, max_length=120)
    year: int | None = Field(default=None, ge=1990, le=2100)
    work_type: WorkType | None = None
    limit: int = Field(default=20, ge=1, le=50)


class PassageRequest(Strict):
    query: str = Field(min_length=1, max_length=300)
    limit: int = Field(default=8, ge=1, le=20)


class CrzpWorksRequest(Strict):
    works: list[str] = Field(min_length=1, max_length=20,
                             description="CRZP permalinks (…detailBiblioForm&sid=…) or their sid values.")


CRZP_SID = re.compile(r"[0-9A-Fa-f]{16,64}")
CRZP_SCOPE = "CRZP – Centrálny register záverečných prác všetkých slovenských škôl"


def _crzp_sid(value: str) -> str | None:
    """"https://opac.crzp.sk/?fn=detailBiblioForm&sid=7337…" or "7337…" -> "7337…"."""
    value = value.strip()
    match = re.search(r"[?&]sid=([0-9A-Fa-f]{16,64})\b", value)
    sid = match.group(1) if match else value if CRZP_SID.fullmatch(value) else None
    return sid.upper() if sid else None


def _heading(paths) -> str | None:
    """The first heading path of a passage, whatever its stored shape."""
    if not isinstance(paths, list) or not paths:
        return None
    first = paths[0]
    if isinstance(first, list):
        return " > ".join(str(part) for part in first if part) or None
    return str(first) if first else None


def _unavailable() -> dict:
    return {"status": "error", "reason": "tool_unavailable",
            "message": "Údaje sa momentálne nepodarilo načítať (napr. práve prebieha synchronizácia). Skús neskôr."}


@agent_router.post("/students")
def agent_students(request: StudentsRequest) -> dict:
    from tools.agent_tools.cards import students
    try:
        return students(**request.model_dump())
    except Exception:
        logger.exception("agent/students zlyhal")
        return _unavailable()


@agent_router.post("/student")
def agent_student(request: StudentRequest) -> dict:
    from tools.agent_tools.cards import student
    try:
        return student(request.name)
    except Exception:
        logger.exception("agent/student zlyhal")
        return _unavailable()


@agent_router.post("/graph")
def agent_graph(request: GraphToolRequest) -> dict:
    from tools.agent_tools.graph import run
    try:
        return run(**request.model_dump())
    except Exception:
        logger.exception("agent/graph zlyhal")
        return _unavailable()


@agent_router.post("/search")
def agent_search(request: PassageRequest) -> dict:
    """Published wiki passages for a query, each with its page URL."""
    from tools.agent_tools.cards import SCOPE, clean
    from tools.rag.common import DB_FILE
    from tools.rag.search_utils import search_database
    try:
        response = search_database(DB_FILE, request.query, request.limit, published_only=True, max_per_document=2)
    except Exception:
        logger.exception("agent/search zlyhal")
        return _unavailable()
    passages = []
    for row in response.get("results") or []:
        if row.get("published") is False:
            continue
        passages.append({
            "title": row.get("title"), "author": row.get("author"), "source_url": row.get("source_url"),
            "heading": _heading(row.get("heading_paths")),
            "tags": row.get("tags") or [], "score": row.get("score"),
            "text": clean(row.get("text") or row.get("snippet") or "", SEARCH_TEXT_LIMIT)})
    return {"status": "ok" if passages else "no_answer", "scope": SCOPE, "query": request.query,
            "count": len(passages), "passages": passages,
            "source_urls": list(dict.fromkeys(p["source_url"] for p in passages if p.get("source_url"))),
            "note": "Úryvky sú doslovné časti stránok ZP Wiki; plán alebo úloha zo stretnutia nie je hotový výsledok."}


@agent_router.post("/crzp/works")
def agent_crzp_works(request: CrzpWorksRequest) -> dict:
    """Metadata of up to 20 CRZP works at once, in the given order."""
    from tools.crzp import fetch
    from tools.crzp.answering.units import unit_label
    from tools.crzp.source.parse import WORK_TYPE_LABELS, display_name
    asked = [(value, _crzp_sid(value)) for value in request.works]
    try:
        found, missing = fetch.works([sid for _, sid in asked if sid])
    except Exception:
        logger.exception("agent/crzp/works zlyhal")
        return _unavailable()

    def people(record, field):
        return [display_name(name) for name in record.get(field) or []]
    works, absent, seen = [], [], set()
    for value, sid in asked:
        if (sid or value) in seen:
            continue
        seen.add(sid or value)
        record = found.get(sid) if sid else None
        if record is None:
            absent.append({"work": value, "reason": missing.get(sid, "not_found") if sid else "invalid_id"})
            continue
        works.append({
            "sid": sid, "url": record.get("url") or fetch.PERMALINK.format(sid=sid), "title": record.get("title"),
            "authors": people(record, "authors"), "year": record.get("year"),
            "work_type": WORK_TYPE_LABELS.get(record.get("work_type"), record.get("work_type")),
            "school": record.get("school"), "school_unit": unit_label(record) or None,
            "supervisors": people(record, "supervisors"), "consultants": people(record, "consultants"),
            "opponents": people(record, "opponents"), "keywords": record.get("keywords") or []})
    note = "Metadáta záznamov CRZP; prázdny zoznam (napr. opponents) znamená, že CRZP ho pri práci neuvádza."
    if any(item["reason"] in ("crzp_slow", "crzp_unavailable") for item in absent):
        # The call ends within its time budget and a later call reads the rest.
        note += (" Práce v missing s dôvodom crzp_slow alebo crzp_unavailable sa teraz nestihli načítať (CRZP odpovedá "
                 "pomaly alebo obmedzil počet požiadaviek); pošli ich v jednom ďalšom volaní, nie v niekoľkých naraz.")
    return {"status": "ok" if works else "no_answer", "scope": CRZP_SCOPE, "count": len(works), "works": works,
            "missing": absent, "source_urls": [w["url"] for w in works], "note": note}
