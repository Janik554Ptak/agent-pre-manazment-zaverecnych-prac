"""Fixed graph summaries of the wiki that the host model chooses from a closed list."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from itertools import combinations

from tools.agent_tools.cards import SCOPE, WORK_TYPES, find_card, student_cards
from tools.answers.verification.context_policy import normalized

OPERATIONS = {
    "tag_counts": "počet študentov pri každom tagu (voliteľne len s prácou v roku year alebo typu work_type)",
    "work_type_counts": "počet prác a študentov podľa typu práce (voliteľne v roku year)",
    "works_by_year": "počet prác po rokoch a typoch a najčastejšie tagy študentov s prácou v danom roku",
    "tag_timeline": "pre každý tag prvý a posledný rok práce jeho študentov (nové a ustupujúce témy)",
    "supervisors": "vedúci a konzultanti: počet študentov, typy prác a najčastejšie tagy ich študentov",
    "shared_tag_pairs": "dvojice študentov s najviac spoločnými tagmi (vážené vzácnosťou tagu)",
    "similar_students": "študenti najpodobnejší danému študentovi podľa spoločných tagov (parameter student)",
    "isolated_students": "študenti, ktorých tagy zdieľa najmenej iných študentov (tematicky izolovaní)",
    "related_tags": "tagy, ktoré majú tí istí študenti ako daný tag (parameter tag)",
}
MAX_LIMIT = 50
# Tags present on most profiles say little about similarity, so weights use rarity.


def _filtered(year: int | None, work_type: str | None) -> list[dict]:
    cards = student_cards()
    if year is not None:
        cards = [c for c in cards if any(w.get("year") == year for w in c["works"])]
    if work_type is not None:
        cards = [c for c in cards if any(w.get("type") == work_type for w in c["works"])]
    return cards


def _weights(cards: list[dict]) -> dict[str, float]:
    df = Counter(t for c in cards for t in set(c["tags"]))
    n = max(len(cards), 1)
    return {t: round(math.log((n + 1) / (k + 0.5)), 3) for t, k in df.items()}


def _ref(card: dict) -> dict:
    return {"name": card["name"], "profile_url": card["profile_url"]}


def _result(operation: str, rows: list, urls: list[str], params: dict, basis: str, **extra) -> dict:
    return {"status": "ok" if rows else "no_answer", "operation": operation, "scope": SCOPE,
            "parameters": {k: v for k, v in params.items() if v is not None}, "basis": basis, "rows": rows,
            "source_urls": list(dict.fromkeys(u for u in urls if u))[:40], **extra}


def tag_counts(year=None, work_type=None, limit=30, **_):
    cards = _filtered(year, work_type)
    per_tag = defaultdict(list)
    for card in cards:
        for tag in card["tags"]:
            per_tag[tag].append(card)
    rows = [{"tag": t, "students": len(cs), "examples": [c["name"] for c in cs[:8]]}
            for t, cs in sorted(per_tag.items(), key=lambda x: (-len(x[1]), x[0]))][:limit]
    return _result("tag_counts", rows, [c["profile_url"] for c in cards], {"year": year, "work_type": work_type},
                   f"{len(cards)} profilov študentov; tag sa počíta raz na študenta.", students_total=len(cards))


def work_type_counts(year=None, **_):
    works, students = Counter(), defaultdict(set)
    cards = student_cards()
    for card in cards:
        for w in card["works"]:
            if year is None or w.get("year") == year:
                works[w["type"]] += 1
                students[w["type"]].add(card["name"])
    labels = {w["type"]: w.get("type_label") for c in cards for w in c["works"]}
    rows = [{"work_type": t, "label": labels.get(t), "works": n, "students": len(students[t])}
            for t, n in works.most_common()]
    return _result("work_type_counts", rows, [], {"year": year},
                   "Záverečné práce a projekty z profilov študentov (jeden riadok = jedna práca alebo projekt).",
                   works_total=sum(works.values()))


def works_by_year(work_type=None, **_):
    per_year = defaultdict(Counter)
    tags = defaultdict(Counter)
    people = defaultdict(set)
    for card in student_cards():
        for w in card["works"]:
            if w.get("year") is None or (work_type and w["type"] != work_type):
                continue
            per_year[w["year"]][w["type"]] += 1
            if card["name"] not in people[w["year"]]:
                people[w["year"]].add(card["name"])
                tags[w["year"]].update(card["tags"])
    rows = [{"year": y, "works": sum(per_year[y].values()), "by_type": dict(per_year[y].most_common()),
             "students": len(people[y]), "top_tags": [{"tag": t, "students": n} for t, n in tags[y].most_common(6)]}
            for y in sorted(per_year)]
    return _result("works_by_year", rows, [], {"work_type": work_type},
                   "Rok je rok práce podľa profilu; tagy sú tagy študentov s prácou v tom roku.")


def tag_timeline(limit=40, **_):
    first, last, people = {}, {}, defaultdict(set)
    for card in student_cards():
        years = [w["year"] for w in card["works"] if w.get("year")]
        if not years:
            continue
        for tag in card["tags"]:
            first[tag] = min(first.get(tag, 9999), min(years))
            last[tag] = max(last.get(tag, 0), max(years))
            people[tag].add(card["name"])
    rows = [{"tag": t, "first_year": first[t], "last_year": last[t], "students": len(people[t])}
            for t in sorted(first, key=lambda t: (-first[t], -len(people[t]), t))][:limit]
    return _result("tag_timeline", rows, [], {},
                   "Prvý a posledný rok práce študentov s daným tagom; zoradené od najnovšie objavených tagov.")


def supervisors(**_):
    led, consulted = defaultdict(list), defaultdict(list)
    for card in student_cards():
        for name in card["supervisors"]:
            led[name].append(card)
        for name in card["consultants"]:
            consulted[name].append(card)
    rows = []
    for name in sorted(set(led) | set(consulted), key=lambda n: (-len(led.get(n, [])), n)):
        cards = led.get(name, [])
        rows.append({"name": name, "students": len(cards), "consulted_students": len(consulted.get(name, [])),
                     "work_types": dict(Counter(w["type"] for c in cards for w in c["works"]).most_common()),
                     "top_tags": [{"tag": t, "students": n}
                                  for t, n in Counter(t for c in cards for t in c["tags"]).most_common(8)],
                     "examples": [c["name"] for c in cards[:8]]})
    return _result("supervisors", rows, [], {},
                   "Vedúci podľa riadku „Meno vedúceho“ v profile, inak autor profilovej stránky (konvencia KEMT); "
                   "konzultant podľa riadku „Konzultant“.")


def shared_tag_pairs(limit=15, year=None, **_):
    cards = _filtered(year, None)
    weight = _weights(student_cards())
    rows = []
    for a, b in combinations(cards, 2):
        shared = sorted(set(a["tags"]) & set(b["tags"]))
        if shared:
            rows.append({"students": [a["name"], b["name"]], "shared_tags": shared, "shared": len(shared),
                         "score": round(sum(weight.get(t, 0) for t in shared), 2),
                         "same_supervisor": bool(set(a["supervisors"]) & set(b["supervisors"])),
                         "profile_urls": [a["profile_url"], b["profile_url"]]})
    rows.sort(key=lambda r: (-r["score"], -r["shared"], r["students"]))
    rows = rows[:limit]
    return _result("shared_tag_pairs", rows, [u for r in rows for u in r["profile_urls"]], {"year": year},
                   "Skóre = súčet váh spoločných tagov; vzácny tag váži viac ako častý (napr. nlp).")


def similar_students(student=None, limit=10, **_):
    if not student:
        return {"status": "error", "reason": "missing_student", "message": "Zadaj parameter student (meno)."}
    found = find_card(student)
    if found["status"] != "ok":
        return {**found, "operation": "similar_students", "scope": SCOPE}
    me = found["card"]
    weight = _weights(student_cards())
    rows = []
    for other in student_cards():
        if other["profile_url"] == me["profile_url"]:
            continue
        shared = sorted(set(me["tags"]) & set(other["tags"]))
        if shared:
            rows.append({**_ref(other), "shared_tags": shared, "score": round(sum(weight.get(t, 0) for t in shared), 2),
                         "same_supervisor": bool(set(me["supervisors"]) & set(other["supervisors"])),
                         "works": [w.get("title") or w["label"] for w in other["works"]][:4]})
    rows.sort(key=lambda r: (-r["score"], r["name"]))
    rows = rows[:limit]
    return _result("similar_students", rows, [me["profile_url"], *(r["profile_url"] for r in rows)],
                   {"student": me["name"]}, "Podobnosť podľa spoločných tagov profilov, vážená vzácnosťou tagu.",
                   student={**_ref(me), "tags": me["tags"]})


def isolated_students(limit=15, **_):
    cards = student_cards()
    holders = defaultdict(set)
    for card in cards:
        for tag in card["tags"]:
            holders[tag].add(card["name"])
    rows = []
    for card in cards:
        neighbours = set().union(*(holders[t] for t in card["tags"])) - {card["name"]} if card["tags"] else set()
        rows.append({**_ref(card), "tags": card["tags"], "students_sharing_a_tag": len(neighbours),
                     "unique_tags": [t for t in card["tags"] if len(holders[t]) == 1]})
    rows.sort(key=lambda r: (r["students_sharing_a_tag"], -len(r["unique_tags"]), r["name"]))
    rows = rows[:limit]
    return _result("isolated_students", rows, [r["profile_url"] for r in rows], {},
                   "Koľko iných študentov má aspoň jeden spoločný tag; profil bez tagov má 0.")


def related_tags(tag=None, limit=20, **_):
    if not tag:
        return {"status": "error", "reason": "missing_tag", "message": "Zadaj parameter tag."}
    wanted = normalized(tag)
    cards = [c for c in student_cards() if wanted in {normalized(t) for t in c["tags"]}]
    together = Counter(t for c in cards for t in c["tags"] if normalized(t) != wanted)
    rows = [{"tag": t, "students": n} for t, n in together.most_common(limit)]
    return _result("related_tags", rows, [c["profile_url"] for c in cards], {"tag": tag},
                   f"Tagy študentov, ktorí majú tag „{tag}“ ({len(cards)} študentov).",
                   students=[c["name"] for c in cards])


HANDLERS = {"tag_counts": tag_counts, "work_type_counts": work_type_counts, "works_by_year": works_by_year,
            "tag_timeline": tag_timeline, "supervisors": supervisors, "shared_tag_pairs": shared_tag_pairs,
            "similar_students": similar_students, "isolated_students": isolated_students,
            "related_tags": related_tags}


def run(operation: str, *, tag: str | None = None, student: str | None = None, year: int | None = None,
        work_type: str | None = None, limit: int | None = None) -> dict:
    """One fixed operation, unknown operations and parameters are refused."""
    if operation not in HANDLERS:
        return {"status": "error", "reason": "invalid_operation",
                "message": "Neznáma operácia. Povolené: " + ", ".join(OPERATIONS) + ".", "operations": OPERATIONS}
    if work_type is not None and work_type not in WORK_TYPES:
        return {"status": "error", "reason": "invalid_work_type",
                "message": "Neznámy typ práce. Povolené: " + ", ".join(WORK_TYPES) + "."}
    if year is not None and not 1990 <= year <= 2100:
        return {"status": "error", "reason": "invalid_year", "message": "Rok musí byť štvorciferný."}
    limit = max(1, min(int(limit or 20), MAX_LIMIT))
    return HANDLERS[operation](tag=tag, student=student, year=year, work_type=work_type, limit=limit)
