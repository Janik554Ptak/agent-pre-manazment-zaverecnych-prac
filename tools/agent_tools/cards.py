"""Student cards copied from the published data without a language model."""
from __future__ import annotations

import difflib
import re
import threading
from collections import Counter, defaultdict

from tools.answers.verification.context_policy import normalized

SCOPE = ("ZP Wiki = profily študentov a stážistov KEMT FEI TUKE. Nie sú to práce celého Slovenska; "
         "tie sú v registri CRZP (nástroj zpwiki_crzp).")
START_YEAR = re.compile(r"rok\s+za[čc]iatku\s+[šs]t[úu]dia\s*:?\s*\**\s*((?:19|20)\d{2})", re.I)
TEXT_LIMIT = 400
WORK_TYPES = ("bachelor_thesis", "diploma_thesis", "doctoral_thesis", "bachelor_project", "diploma_project",
              "team_project", "research_project")
DETAIL_LIMITS = {"assignment": 12, "result": 20, "progress": 15, "plan": 10, "meetings": 4, "references": 6}

_cache: dict = {}
_lock = threading.Lock()


def clean(text: str, limit: int = TEXT_LIMIT) -> str:
    """One line of a record: Markdown emphasis and list marks removed, at most `limit` characters."""
    value = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text or "")
    value = re.sub(r"[*_`#]+", "", value)
    value = " ".join(value.replace("\n", " ").split()).lstrip("-+• ").strip()
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def _index() -> dict | None:
    from tools.answers.combined import _index as published_index
    return published_index()


def _payload() -> dict:
    from tools.graphrag.build_graphrag import CHUNKS_FILE, DOCUMENTS_FILE, load_json
    from tools.graphrag.graphrag import build_graph_payload
    return build_graph_payload(load_json(DOCUMENTS_FILE), load_json(CHUNKS_FILE))


def _eligible(unit: dict) -> bool:
    from tools.knowledge.evidence import claim_eligible
    try:
        return claim_eligible(unit)
    except Exception:
        return False


def _published(document: dict | None) -> bool:
    return bool(document) and document.get("published") is not False  # a missing flag counts as published


def _build(payload: dict, index: dict | None) -> dict[str, dict]:
    """Full card of each profile path, every list in document order."""
    from tools.knowledge.sources import advisor_name
    documents = {d["path"]: d for d in payload.get("documents", [])}
    person_docs = defaultdict(list)
    for row in payload.get("person_documents", []):
        if _published(documents.get(row["document_path"])):
            person_docs[row["person_id"]].append(row["document_path"])
    items = {**{t["id"]: t for t in payload.get("theses", [])}, **{w["id"]: w for w in payload.get("works", [])}}
    person_items = defaultdict(list)
    for row in payload.get("person_theses", []):
        person_items[row["person_id"]].append(items.get(row["thesis_id"]))
    for row in payload.get("person_works", []):
        person_items[row["person_id"]].append(items.get(row["work_id"]))
    units = defaultdict(list)
    for unit in (index or {}).get("units", []):
        units[unit.get("source_path")].append(unit)
    cards = {}
    for person in payload.get("people", []):
        profile = documents.get(person.get("source_document"))
        if not _published(profile):
            continue
        paths = list(dict.fromkeys([profile["path"], *person_docs.get(person["id"], [])]))
        tags, categories = set(), set()
        for path in paths:
            tags |= {str(t).strip().lower() for t in documents[path].get("tags") or [] if str(t).strip()}
            categories |= {str(c).strip() for c in documents[path].get("categories") or [] if str(c).strip()}
        works = []
        for item in person_items.get(person["id"], []):
            if not item or (item.get("source_document") and not _published(documents.get(item["source_document"]))):
                continue
            title = item.get("title")
            works.append({"label": item.get("heading") or item.get("name"),
                          "type": item.get("thesis_type") or item.get("work_type"),
                          "type_label": item.get("thesis_type_label") or item.get("work_type_label"),
                          "year": item.get("year"), "title": clean(title, 250) if title else None})
        card = {"name": " ".join(str(person["name"]).split()), "kind": person.get("person_kind") or "student",
                "profile_url": profile.get("source_url"), "profile_path": profile["path"],
                "profile_author": " ".join(str(profile["author"]).split()) if profile.get("author") else None,
                "start_year": person.get("start_year"), "tags": sorted(tags), "categories": sorted(categories),
                "works": sorted(works, key=lambda w: (w["year"] or 0, w["label"] or "")),
                "supervisors": [], "consultants": [], "assignment": [], "result": [], "progress": [], "plan": [],
                "references": [], "status_notes": [], "meetings": []}
        meetings = {}
        rows = sorted((u for path in paths for u in units.get(path, [])),
                      key=lambda u: (u.get("source_path") != profile["path"], u.get("line") or 0))
        for unit in rows:
            text, kind, label = unit.get("text") or "", unit.get("kind"), unit.get("work_label")
            year = START_YEAR.search(text)
            if year and card["start_year"] is None:
                card["start_year"] = int(year.group(1))
            if kind in ("supervisor", "consultant"):
                name = advisor_name(unit, kind)
                target = card["supervisors" if kind == "supervisor" else "consultants"]
                if name and normalized(name) not in {normalized(n) for n in target}:
                    target.append(name)
                continue
            if kind == "lifecycle":
                card["status_notes"].append(clean(text))
                continue
            if kind == "meeting" and unit.get("meeting_id"):
                meetings[unit["meeting_id"]] = {"date": unit.get("date"), "label": clean(text, 80), "work": label,
                                                "notes": []}
                continue
            if not _eligible(unit) or kind in ("work_record", "topic"):
                continue
            entry = {"text": clean(text), "work": label, "date": unit.get("date")}
            phase = unit.get("phase")
            if kind == "reference":
                card["references"].append(entry)
            elif phase in ("assignment", "result", "progress"):
                card[phase].append(entry)
            elif phase == "planned":
                card["plan"].append(entry)
            else:
                continue
            if unit.get("meeting_id") in meetings and phase in ("result", "progress", "planned"):
                meetings[unit["meeting_id"]]["notes"].append(entry["text"])
        card["meetings"] = sorted(meetings.values(), key=lambda m: m["date"] or "")
        if not card["supervisors"] and card["profile_author"] and card["kind"] == "student":
            card["supervisors"] = [card["profile_author"]]
            card["supervisor_basis"] = "autor profilovej stránky (konvencia KEMT)"
        cards[profile["path"]] = card
    # One spelling per advisor, the one with diacritics wins, then the more frequent one.
    spellings = defaultdict(Counter)
    for card in cards.values():
        for name in card["supervisors"] + card["consultants"]:
            spellings[normalized(name)][name] += 1
    best = {key: max(forms, key=lambda f: (sum(ord(ch) > 127 for ch in f), forms[f], f))
            for key, forms in spellings.items()}
    for card in cards.values():
        for role in ("supervisors", "consultants"):
            card[role] = list(dict.fromkeys(best[normalized(name)] for name in card[role]))
    return cards


def all_cards() -> dict[str, dict]:
    """Card of each profile path, rebuilt only when the data change."""
    from tools.graphrag.build_graphrag import CHUNKS_FILE, DOCUMENTS_FILE
    from tools.rag.common import DATA_DIR
    from tools.sync.index_state import index_snapshot

    def stamp(path):
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return None
    with _lock:
        # the publication lock: a running synchronisation never leaves a half-written set of files here
        with index_snapshot(DATA_DIR) as version:
            key = ((version or {}).get("version"), stamp(DOCUMENTS_FILE), stamp(CHUNKS_FILE))
            if _cache.get("key") != key:
                _cache.update(key=key, cards=_build(_payload(), _index()))
        return _cache["cards"]


def student_cards() -> list[dict]:
    return sorted((c for c in all_cards().values() if c["kind"] == "student"), key=lambda c: normalized(c["name"]))


def _counts(card: dict) -> dict:
    dated = [m["date"] for m in card["meetings"] if m.get("date")]
    return {"assignment": len(card["assignment"]), "result": len(card["result"]),
            "progress": len(card["progress"]), "plan": len(card["plan"]), "meetings": len(card["meetings"]),
            "last_meeting": max(dated) if dated else None}


def summary(card: dict) -> dict:
    """The compact card of a list: who, which works, supervisor, tags and how much the wiki records."""
    return {
        "name": card["name"], "kind": card["kind"], "profile_url": card["profile_url"],
        "start_year": card["start_year"], "supervisors": card["supervisors"],
        "works": [{k: w[k] for k in ("label", "type", "year", "title") if w.get(k) is not None} for w in card["works"]],
        "tags": card["tags"], "records": _counts(card),
        **({"status_notes": card["status_notes"]} if card["status_notes"] else {}),
    }


def detail(card: dict) -> dict:
    """Everything a card holds, with long lists cut to their latest entries."""
    def latest(rows, limit):
        return rows[-limit:] if len(rows) > limit else rows
    meetings = [{"date": m["date"], "label": m["label"], "work": m["work"], "notes": m["notes"][:8]}
                for m in latest(card["meetings"], DETAIL_LIMITS["meetings"])]
    return {
        **summary(card),
        "categories": card["categories"], "consultants": card["consultants"],
        **({"supervisor_basis": card["supervisor_basis"]} if card.get("supervisor_basis") else {}),
        "assignment": card["assignment"][: DETAIL_LIMITS["assignment"]],
        "result": latest(card["result"], DETAIL_LIMITS["result"]),
        "progress": latest(card["progress"], DETAIL_LIMITS["progress"]),
        "plan": latest(card["plan"], DETAIL_LIMITS["plan"]),
        "latest_meetings": meetings,
        "references": card["references"][: DETAIL_LIMITS["references"]],
    }


def same_word(asked: str, word: str, *, fuzzy: bool = False) -> bool:
    """One word of an asked name against one word of a known name, allowing inflection and typos."""
    if asked == word:
        return True
    if len(asked) >= 4 and len(word) >= 4 and word.startswith(asked[: max(4, len(asked) - 2)]):
        return True
    return fuzzy and len(asked) >= 4 and difflib.SequenceMatcher(None, asked, word).ratio() >= 0.8


def advisor_matches(asked: str, name: str) -> bool:
    words = normalized(name).split()
    parts = normalized(asked).split()
    return bool(parts) and all(any(same_word(part, w) for w in words) for part in parts)


def _matches(card: dict, *, year, start_year, tag, supervisor, work_type, text, kind) -> bool:
    if kind and card["kind"] != kind:
        return False
    if year is not None and not any(w.get("year") == year for w in card["works"]):
        return False
    if start_year is not None and card["start_year"] != start_year:
        return False
    if tag and normalized(tag) not in {normalized(t) for t in card["tags"]}:
        return False
    if supervisor and not any(advisor_matches(supervisor, name) for name in card["supervisors"]):
        return False
    if work_type and not any(w.get("type") == work_type for w in card["works"]):
        return False
    if text:
        haystack = normalized(" ".join([card["name"], *card["tags"], *[w.get("title") or "" for w in card["works"]],
                                        *[r["text"] for r in card["assignment"] + card["result"] + card["progress"]]]))
        if not all(word in haystack for word in normalized(text).split()):
            return False
    return True


def students(*, year: int | None = None, start_year: int | None = None, tag: str | None = None,
             supervisor: str | None = None, work_type: str | None = None, text: str | None = None,
             kind: str | None = "student") -> dict:
    """Compact cards of the profiles that meet every given condition."""
    if work_type is not None and work_type not in WORK_TYPES:
        return {"status": "error", "reason": "invalid_work_type",
                "message": "Neznámy typ práce. Povolené: " + ", ".join(WORK_TYPES) + "."}
    cards = sorted(all_cards().values(), key=lambda c: normalized(c["name"]))
    chosen = [summary(c) for c in cards if _matches(c, year=year, start_year=start_year, tag=tag,
                                                    supervisor=supervisor, work_type=work_type, text=text, kind=kind)]
    tags = Counter(t for c in chosen for t in c["tags"])
    return {
        "status": "ok" if chosen else "no_answer",
        "scope": SCOPE,
        "filters": {k: v for k, v in {"year": year, "start_year": start_year, "tag": tag, "supervisor": supervisor,
                                       "work_type": work_type, "text": text, "kind": kind}.items() if v is not None},
        "count": len(chosen),
        "students": chosen,
        "top_tags": [{"tag": t, "students": n} for t, n in tags.most_common(15)],
        "note": ("Filter year je rok práce (nie začiatku štúdia). Počty záznamov hovoria, koľko toho wiki o práci "
                 "zapisuje, nie aká dobrá práca je; hodnotenie prác wiki neobsahuje."),
    }


def find_card(name: str) -> dict:
    """{"status": "ok", "card"} for one profile, or the choices / nearest names when it is not one."""
    from tools.answers.planning.question_plan import planning_catalog
    from tools.rag.common import DB_FILE
    from tools.retrieval.person_names import resolve_person_names
    cards = all_cards()
    query = " ".join((name or "").split())
    if not 2 <= len(query) <= 120:
        return {"status": "error", "reason": "invalid_name", "message": "Zadaj meno študenta (2 až 120 znakov)."}
    resolution = resolve_person_names(query, planning_catalog(DB_FILE) or [])
    paths = {m.get("source_document") for m in resolution.get("matches") or [] if m.get("source_document")}
    paths = {p for p in paths if p in cards}
    if resolution.get("status") == "ok" and len(paths) == 1:
        return {"status": "ok", "card": cards[paths.pop()],
                **({"notices": resolution["notices"]} if resolution.get("notices") else {})}
    if resolution.get("status") == "ambiguous":
        options = [c["name"] for c in resolution.get("candidates") or [] if c.get("name")]
        return {"status": "ambiguous", "reason": resolution.get("reason"),
                "message": f"Meno „{query}“ nie je jednoznačné.", "options": options[:10]}
    advisors = {name for c in cards.values() for name in c["supervisors"] + c["consultants"]}
    advisor = next((a for a in sorted(advisors) if advisor_matches(query, a)), None)
    if advisor:
        led = sum(1 for c in cards.values() if advisor in c["supervisors"])
        return {"status": "no_answer", "reason": "supervisor_not_student",
                "message": (f"{advisor} je v ZP Wiki vedúci alebo konzultant (vedie {led} profilov), nie študent "
                            "s vlastným profilom. Jeho študentov vráti zpwiki_students s filtrom supervisor."),
                "options": [advisor]}
    asked = normalized(query).split()
    options = [c["name"] for c in sorted(cards.values(), key=lambda c: normalized(c["name"]))
               if all(any(same_word(part, w, fuzzy=True) for w in normalized(c["name"]).split()) for part in asked)]
    return {"status": "no_answer", "reason": "unknown_person",
            "message": f"Profil „{query}“ som v ZP Wiki nenašiel."
                       + (" Podobné mená: " + ", ".join(options[:8]) + "." if options else ""),
            "options": options[:8]}


def student(name: str) -> dict:
    found = find_card(name)
    if found["status"] != "ok":
        return {**found, "scope": SCOPE}
    card = found["card"]
    return {"status": "ok", "scope": SCOPE, "student": detail(card), "source_urls": [card["profile_url"]],
            **({"notices": found["notices"]} if found.get("notices") else {}),
            "note": "Plán alebo zadanie nie je výsledok. Záznamy sú poznámky zo stretnutí, nie hodnotenie práce."}


def overview_text(cards: list[dict]) -> tuple[str, list[str]]:
    """One line per given card for an overview answer, and the profile URLs it uses."""
    lines, urls = [], []
    for card in cards:
        counts = _counts(card)
        works = "; ".join(
            f'{w["label"]}' + (f': „{w["title"]}“' if w.get("title") else "") for w in card["works"]) or "práca neuvedená"
        parts = [f'**{card["name"]}** — {works}']
        if card["supervisors"]:
            parts.append("vedúci: " + ", ".join(card["supervisors"]))
        if card["tags"]:
            parts.append("tagy: " + ", ".join(card["tags"][:8]))
        parts.append(f'záznamy: výsledky {counts["result"]}, pokrok {counts["progress"]}, '
                     f'stretnutia {counts["meetings"]}'
                     + (f', posledné {counts["last_meeting"]}' if counts["last_meeting"] else ""))
        if card["status_notes"]:
            parts.append("poznámka: " + "; ".join(card["status_notes"]))
        lines.append("- " + " · ".join(parts) + f' ([profil]({card["profile_url"]}))')
        urls.append(card["profile_url"])
    return "\n".join(lines), urls
