"""Verified CRZP workplace codes, named only when the records support it."""
from __future__ import annotations

import re

from tools.crzp.answering import workplaces
from tools.crzp.source.parse import fold

VERIFIED = {
    "kemt": {"school": "tuke", "code": "104005", "label": "KEMT FEI",
             "text": "katedra elektroniky a multimedialnych telekomunikacii",
             "search": ["104005", "Katedra elektroniky a multimediálnych telekomunikácií"]},
    "fei": {"school": "tuke", "code": "1040", "label": "FEI", "text": "fakulta elektrotechniky a informatiky",
            "search": ["1040"]},  # old FEI records also start with 1040
}
CUES = {  # also inflected: "na Kemte", "z KEMTu", "s KEMTom", "na KEMT-e"
    "kemt": r"\bkemt(?:e|u|a|om|ke|ku|ka)?\b|katedr\w* elektroniky a multimedi",
    "fei": r"\bfei(?:ke|ka|ku|kou)?\b|fakult\w* elektrotechniky a informatiky",
}


def _learned_units() -> dict:
    """Departments named in workplaces.json, keyed by acronym."""
    units = {}
    for short, (code, entry) in workplaces.by_acronym(workplaces.TUKE).items():
        if short in VERIFIED or code in {u["code"] for u in VERIFIED.values()}:
            continue
        units[short] = {"school": "tuke", "code": code, "label": f"{entry['short']} FEI" if code.startswith("1040")
                        else entry["short"], "text": fold(entry["name"]), "search": [code, entry["name"]],
                        "learned": True}
        words = [w for w in fold(entry["name"]).split() if w not in workplaces.SMALL_WORDS]
        CUES[short] = r"\b" + re.escape(short) + r"\b|" + r"\w*\s+(?:\w+\s+)?".join(re.escape(w[:5]) for w in words)
    return units


UNITS = {**VERIFIED, **_learned_units()}
ORDER = ["kemt", *[k for k in UNITS if UNITS[k].get("learned")], "fei"]  # the most specific unit first


def unit_in_question(question: str) -> str | None:
    """The most specific known unit the question names."""
    low = fold(question)
    return next((key for key in ORDER if re.search(fold(CUES[key]) if key in ("kemt", "fei") else CUES[key], low)), None)


def _tuke(row: dict) -> bool:
    return fold(row.get("school") or "") == "technicka univerzita v kosiciach"


def in_unit(row: dict, key: str) -> bool:
    unit = row.get("school_unit") or ""
    if not _tuke(row):
        return False
    if key == "fei" and in_unit(row, "kemt"):
        return True
    return UNITS[key]["code"] in unit.split() or UNITS[key]["text"] in fold(unit)


def unit_label(row: dict) -> str:
    """Label of a workplace code, unverified codes stay numbers."""
    unit = row.get("school_unit") or ""
    if not unit or not _tuke(row):
        return unit
    names = []
    for part in re.findall(r"\d+|[^\d]+", unit):
        part = part.strip(" ,")
        if not part:
            continue
        known = next((u["label"].split()[0] for u in VERIFIED.values() if u["code"] == part), None)
        entry = workplaces.name_of(workplaces.TUKE, part) if part.isdigit() and not known else None
        # A learned code is shown by its name, a code without evidence stays a number.
        names.append(known or (entry["name"] if entry else f"pracovisko {part}" if part.isdigit() else part))
    return ", ".join(dict.fromkeys(names))
