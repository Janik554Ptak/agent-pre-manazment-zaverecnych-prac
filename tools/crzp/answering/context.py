"""Signed stateless conversation token for CRZP follow-ups, valid for 24 hours."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import time

from tools.crzp.answering.understand import ROLE_CUES, CrzpQuery, _intent
from tools.crzp.source.parse import fold

SCHEMA = "crzp-1"
LIFETIME = 24 * 60 * 60
MAX_TOKEN = 16000
MAX_SIDS = 30
CARRIED = {"intent", "people", "title", "topics", "surface", "phrases", "school_name", "works", "years", "work_types", "school", "unit",
           "alternatives", "target_role", "from_model", "sids", "published", "exclude_school"}

CONTINUES = re.compile(r"^(?:a|aj|a co|co tak|a ako|a kto|a kolko|a ktore|a v|a z|a pre|a len|iba|len|teraz)\b")
LIST_CUE = re.compile(r"\b(?:ktor\w*|vypis\w*|zoznam\w*|ukaz\w*|ake prace|ake su|aku pracu|nazvy|list|which)\b")
ORDINALS = [(re.compile(r"\b(?:prv\w*|first)\b"), 0), (re.compile(r"\b(?:druh\w*|second)\b"), 1),
            (re.compile(r"\b(?:tret\w*|third)\b"), 2), (re.compile(r"\b(?:stvrt\w*|fourth)\b"), 3),
            (re.compile(r"\b(?:piat\w*|fifth)\b"), 4), (re.compile(r"\b(?:posledn\w*|last)\b"), -1)]
# Follow-ups about the previous search itself, checked before a new subject.
EXAMPLES = re.compile(r"^\W*(?:a\s+)?(?:(?:ake|ktore|aky|ktory|aka|ktora)\s+(?:napr\w*|napriklad|to\s+(?:su|boli|je|bola|bol)|"
                      r"su\s+to|boli\s+to)|napr\w*|napriklad|(?:vypis|ukaz|daj|zobraz|vymenuj)\w*\s+(?:mi\s+)?"
                      r"(?:ich|tie|ty|vsetk\w*|tych|zoznam|ake|ktore))\b")
SPLIT = re.compile(r"\b(?:rozdel|rozdelit|rozpis|rozpisat|rozloz|rozclen)\w*|\bpo\s+(?:jednotlivych\s+)?rokoch\b|"
                   r"\bpodla\s+(?:rok|typ|druh)\w*|\bza\s+kazdy\s+rok\b")
SOURCES = re.compile(r"^\W*(?:a\s+)?(?:nejak\w*\s+|trochu\s+|dost\s+|prilis\s+)?(?:malo|viac|dalsie|dalsich|ukaz\w*|"
                     r"vypis\w*|ake|aky|kde\s+su|daj\s+mi)\s+(?:su\s+|mi\s+|tie\s+)?zdroj\w*(?:\s+(?:prosim|pls|daj))?\W*$"
                     r"|^\W*(?:a\s+)?zdroje?\W*$|^\W*(?:a\s+)?odkial\s+(?:to\s+)?(?:to|su|je|mas)\b")
NOISE = {"napr", "napriklad", "priklad", "zdroj", "zdroje", "zdrojov", "vsetky", "vsetko", "vsetkych", "zoznam", "rok", "roky",
         "rokoch", "typ", "typy", "typov", "ich", "tie", "ake", "ktore", "dalsie"}  # words a model may take for a topic
FOLLOW = re.compile("|".join(f"(?:{r.pattern})" for r in (EXAMPLES, SPLIT, SOURCES)))
SINGLE = re.compile(r"\b(?:ta|tu|tej|tou|tato|tuto|tejto) (?:praca|pracu|prace|praci|pracou|bakalark\w*|diplomov\w*)\b"
                    r"|\bo com (?:je|bola|bolo)\b|\bjej (?:abstrakt|klucov|oponent|skolitel|vedu)")


class ContextError(ValueError):
    """Invalid or expired context, both safe public reasons."""


def _key() -> bytes | None:
    secret = os.getenv("SEARCH_API_KEY", "")
    return hashlib.sha256(("zp-crzp-context-v1\0" + secret).encode()).digest() if secret else None


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode().rstrip("=")


def _unb64(value: str) -> bytes:
    return base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)


def issue(question: str, query: CrzpQuery, shown: list[dict], options: list[dict] | None = None,
          matched: int | None = None) -> dict | None:
    """The conversation context of the result, or None."""
    key = _key()
    if key is None or not (query.people or query.title or query.topics or query.school):
        return None
    rows = [r for r in shown if r.get("sid")][:MAX_SIDS]
    payload = {"schema": SCHEMA, "expires": int(time.time()) + LIFETIME, "question": question,
               "query": query.model_dump(mode="json", include=CARRIED - {"sids"}),
               "sids": [r["sid"] for r in rows], "options": (options or [])[:8], "matched": matched,
               "titles": [f"{r['title'][:120]} ({r.get('year') or '?'})" for r in rows]}
    body = _b64(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode())
    token = body + "." + _b64(hmac.digest(key, body.encode(), "sha256"))
    if len(token) > MAX_TOKEN:
        return None
    return {"token": token, "work_options": [{"id": r["sid"], "label": r["title"]} for r in rows[:10]],
            "meeting_options": []}


def reissue(question: str, query: CrzpQuery, previous: dict) -> dict | None:
    """A token for the pending question, so the reply continues over the same works."""
    key = _key()
    if key is None:
        return None
    payload = {"schema": SCHEMA, "expires": int(time.time()) + LIFETIME, "question": question,
               "query": query.model_dump(mode="json", include=CARRIED - {"sids"}),
               "sids": previous.get("sids") or [], "options": [], "titles": previous.get("titles") or [],
               "pending": True}
    body = _b64(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode())
    token = body + "." + _b64(hmac.digest(key, body.encode(), "sha256"))
    return {"token": token, "work_options": [], "meeting_options": []} if len(token) <= MAX_TOKEN else None


def _which(sids: list[str], titles: list[str]) -> str:
    if titles and len(titles) == len(sids):
        return ("Ktorú prácu myslíš?\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(titles, 1))
                + "\n\nOdpovedz číslom.")
    return "Predchádzajúca odpoveď mala viac prác; ktorú myslíš? Napíš napr. „tá druhá“ alebo názov práce."


def restore(token: str) -> dict:
    key = _key()
    try:
        if key is None or not isinstance(token, str) or not 1 <= len(token) <= MAX_TOKEN:
            raise ValueError
        body, signature = token.split(".")
        if not hmac.compare_digest(_unb64(signature), hmac.digest(key, body.encode(), "sha256")):
            raise ValueError
        value = json.loads(_unb64(body))
        if value.get("schema") != SCHEMA or not isinstance(value.get("query"), dict):
            raise ValueError
        if value["expires"] < time.time():
            raise ContextError("expired_context")
        value["query"] = CrzpQuery.model_validate(value["query"])
        return value
    except ContextError:
        raise
    except (ValueError, KeyError, TypeError, UnicodeError):
        raise ContextError("invalid_context") from None


def follow_up(question: str, new: CrzpQuery, previous: dict) -> tuple[CrzpQuery, str | None]:
    """The query to answer and an optional clarification."""
    low = fold(question)
    old: CrzpQuery = previous["query"]
    about_previous = _about_previous(low, question, new, old, previous.get("matched"))
    if about_previous is not None:
        return about_previous, None
    own_subject = bool(new.people or new.title or new.topics)
    if own_subject and not CONTINUES.search(low):
        return new, None  # "Koľko prác viedol Staš?" stands on its own even with a token
    pending = re.fullmatch(r"\s*(?:(?:tak|ta|tu|tú|cislo|prace?|pracu)\s+)*(\d{1,2})\s*[.)]?\s*", low)
    if previous.get("pending") and pending:  # the answer to "Ktorú prácu myslíš?": the pending question
        sids = previous.get("sids") or []
        index = int(pending.group(1)) - 1
        if 0 <= index < len(sids):
            merged = old.model_copy(deep=True)
            merged.sids, merged.searched, merged.relaxed_author, merged.unverified_only = [sids[index]], [], False, []
            return merged, None
    merged = old.model_copy(deep=True)
    if new.people:
        merged.people = new.people
        role_named = any(re.search(cue, question.lower()) for cue in ROLE_CUES.values())
        for person, before in zip(merged.people, old.people):
            if not role_named:
                person.role = before.role  # The follow-up keeps the asked role.
        merged.from_model = new.from_model
    if new.title:
        merged.title = new.title
    if new.topics:
        merged.topics, merged.surface, merged.alternatives = new.topics, new.surface, new.alternatives
        merged.phrases = new.phrases
    merged.years = new.years or old.years
    merged.work_types = new.work_types or old.work_types
    if new.school or new.unit:
        merged.school, merged.unit = new.school, new.unit
    explicit = _intent(question.lower())
    if explicit != "list" or LIST_CUE.search(low) or new.intent != "list" and not own_subject:
        merged.intent = new.intent if explicit == "list" else explicit
        merged.target_role = new.target_role
    if merged.people and merged.target_role == merged.people[0].role:
        merged.target_role = None
    if merged.intent == "relation" and merged.target_role is None:
        merged.intent = "list"
    merged.sids, merged.searched, merged.relaxed_author, merged.unverified_only = [], [], False, []
    sids = previous.get("sids") or []
    number = re.fullmatch(r"\s*(?:cislo\s+)?(\d)\s*[.)]?\s*", low)
    ordinal = int(number.group(1)) - 1 if number else next((index for cue, index in ORDINALS if cue.search(low)), None)
    options = previous.get("options") or []
    if options and merged.people and not new.people:  # the answer to "Ktorú osobu myslíš?"
        chosen = None
        if ordinal is not None and 0 <= ordinal < len(options):
            chosen = options[ordinal]
        elif new.school:
            from tools.crzp.answering.understand import SCHOOLS
            matching = [o for o in options if fold(SCHOOLS[new.school][0]) == fold(o["school"])]
            chosen = matching[0] if len(matching) == 1 else None
        if chosen:
            merged.people[0].name = merged.people[0].typed = chosen["name"]
            merged.school_name = chosen["school"]
            merged.works = list(chosen.get("works") or [])
            merged.from_model = True  # the exact CRZP name: no other name forms
        return merged, None
    # "vypíš prvých 8", "ukáž 10 najnovších": the previous search listed, not one work picked
    first = re.search(r"\b(?:prvych|najnovsich|poslednych|prvé|prve)\s+(\d{1,3})\b|\b(\d{1,3})\s+(?:prvych|najnovsich|prac)\b", low)
    if first and not own_subject:
        merged.intent, merged.show, merged.target_role = "list", int(first.group(1) or first.group(2)), None
        return merged, None
    if ordinal is not None and not own_subject:
        if not sids:
            return merged, "Predchádzajúca odpoveď nemala žiadnu prácu; uveď názov práce alebo osobu."
        if ordinal >= len(sids):
            return merged, _which(sids, previous.get("titles") or [])
        merged.sids = [sids[ordinal]]
    elif SINGLE.search(low) and not own_subject:
        if len(sids) != 1:
            return merged, _which(sids, previous.get("titles") or [])
        merged.sids = list(sids)
    return merged, None


def _about_previous(low: str, question: str, new: CrzpQuery, old: CrzpQuery, matched: int | None = None) -> CrzpQuery | None:
    """The previous search again, listed, split or with its works."""
    words = re.findall(r"[a-z0-9]+", low)
    # Words of the follow-up phrase itself are no topic.
    phrase = {w for match in FOLLOW.finditer(low) for w in re.findall(r"[a-z0-9]+", match.group(0))}
    same = lambda a, b: a.startswith(b[:4]) or b.startswith(a[:4])
    topic_words = [w for t in new.topics for w in re.findall(r"[a-z0-9]+", fold(t))]
    own = bool(new.people or new.title or any(w not in NOISE and not w.isdigit() and not any(same(w, p) for p in phrase)
                                              for w in topic_words))
    if len(words) > 9 or own and not CONTINUES.search(low):
        return None  # "Vypíš všetky práce o RAG" is a question of its own
    merged = old.model_copy(deep=True)
    merged.sids, merged.searched, merged.relaxed_author, merged.unverified_only = [], [], False, []
    merged.years = new.years or old.years
    merged.work_types = new.work_types or old.work_types
    if merged.years == old.years and merged.work_types == old.work_types:  # the same search: its count is compared
        merged.previous_count = matched
    if SOURCES.search(low):  # the works behind a ranking, or the works of a count
        merged.intent = "sources" if old.intent == "relation" else "list"
        merged.show = None if old.intent == "relation" else 8
        return merged
    if SPLIT.search(low):
        merged.intent = "count" if old.intent in ("count", "list", "about") else old.intent
        merged.split = "type" if re.search(r"\b(?:typ|druh|bakalar|diplom|dizert)\w*", low) and not new.years else "year"
        return merged
    if EXAMPLES.search(low):
        number = re.search(r"\b(\d{1,3})\b", low)
        if old.intent == "relation":
            merged.intent, merged.show = "sources", None
        else:
            merged.intent, merged.target_role = "list", None
            merged.show = min(int(number.group(1)), 100) if number else 8 if old.intent == "count" else None
        return merged
    return None
