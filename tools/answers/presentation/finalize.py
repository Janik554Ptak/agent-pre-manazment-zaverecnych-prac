"""Last presentation pass over every accepted answer that changes wording, never facts."""
from __future__ import annotations

import re

DROP = [
    r"Vedúci je určený podľa autora profilovej stránky[^\n]*",
    r"Profil obsahuje aj záznamy bez úplného dátumu[^\n]*",
    r"Rok nedopĺňam z roku práce\.?",
    r"Údaje sú z indexovan[^\n]*",
    r"Indexovan[éý][^\n]*",
    r"Zobrazený je obmedzený výber[^\n]*",
    r"Zobrazený je výber podkladov[^\n]*",
    r"Rozpoznané men[oá]:[^\n]*",
    r"Do hľadania boli zahrnuté pojmy[^\n]*",
    r"Súvislosť znamená spoločný výskyt[^\n]*",
    r"Ide o obsahovú podobnosť[^\n]*",
    r"Upozornenie: záverečná kontrola úplnosti sa pre časový limit nevykonala[^\n]*",
    r"Počet zobrazených osôb bol obmedzený[^\n]*",
    r"Zobrazené sú príklady z obmedzeného výberu[^\n]*",
    r"Upozornenie: niektorú časť otázky dostupné podklady nemusia pokrývať úplne[^\n]*",
]
PHASE_TAG = re.compile(r"\s+\((?:zaznamenaný výsledok|priebežný stav|plán|zadanie|podklad|navrhovaný cieľ|téma alebo názov|"
                       r"úloha označená ako splnená)\)(?=\s*$)", re.M)
# Students whose only match is an assignment or plan get one line at the end.
SIDE = {"téma je v zadaní, téme alebo pláne práce; zaznamenaný výsledok k nej sa nenašiel.":
        "Téma je len v zadaní alebo pláne, bez zaznamenaného výsledku",
        "záznamy dokladajú len štúdium alebo poznámky k téme, nie vlastnú realizáciu.":
        "Len štúdium alebo poznámky k téme"}


BULLET = re.compile(r"^- (?P<work>[^;\n:]+?); (?P<phase>[^;:\n]+?)(?:; záznam (?P<date>[^:\n]+?))?: (?P<text>.*)$", re.M)
LABEL_PREFIX = re.compile(r"^(?:-\s+|\[[ xX]\]\s+|\*(?:Názov|Meno)[^*]*\*:\s*|"
                          r"(?:Predbežný\s+)?(?:Názov|Téma)(?:\s+(?:bakalárskej|diplomovej|dizertačnej|záverečnej))?"
                          r"(?:\s+práce)?\s*:\s*)+", re.I)
# Only the supervisor's name, which is already the subject of the answer.
SUPERVISOR_ONLY = re.compile(r"(?:\*?(?:Meno\s+)?[Vv]edúc\w*:?\*?:?\s*)?(?:(?:Ing|Mgr|doc|prof|Bc|RNDr|PhD)\.?\s*)*"
                             r"[A-ZÁÄČĎÉÍĹĽŇÓÔŔŠŤÚÝŽ]\w+\s+[A-ZÁÄČĎÉÍĹĽŇÓÔŔŠŤÚÝŽ]\w+(?:,?\s*PhD\.?)?\.?")


def _bullet(match: re.Match) -> str:
    text = LABEL_PREFIX.sub("", match.group("text").strip()).strip()
    if not text or text.startswith("#"):
        return ""  # A bare heading says nothing.
    if SUPERVISOR_ONLY.fullmatch(text):
        return ""  # only the supervisor's name, already the subject of the answer
    date = (match.group("date") or "").replace("(rok neuvedený)", "").strip(" :()")
    return f"- {match.group('work').strip()}" + (f" ({date})" if date else "") + f": {text}"


def _collapse_side_people(blocks: list[str]) -> list[str]:
    groups, current = [], []
    for block in blocks:
        if re.fullmatch(r"\*\*[^*\n]+\*\*", block) and current:
            groups.append(current)
            current = []
        current.append(block)
    if current:
        groups.append(current)
    kept, side = [], {}
    for group in groups:
        head = re.fullmatch(r"\*\*([^*\n]+)\*\*", group[0])
        label = next((v for k, v in SIDE.items() for b in group if b.endswith(k)), None)
        if head and label:
            side.setdefault(label, []).append(head.group(1))
        else:
            kept += group
    return kept + [f"{label}: {', '.join(names)}." for label, names in side.items()]
def collapse_side_people(result: dict) -> dict:
    """The answer as the user will see it, checked by the final audit."""
    text = result.get("answer")
    if not isinstance(text, str) or not any(key in text for key in SIDE):
        return result
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    sources = [b for b in blocks if b.startswith(("Zdroje:", "Zdroj:"))]
    collapsed = _collapse_side_people([b for b in blocks if b not in sources])
    notes = [b for b in collapsed if any(b.startswith(label + ":") for label in SIDE.values())]
    return {**result, "answer": "\n\n".join([*collapsed, *sources]),
            "presentation_notes": list(dict.fromkeys([*(result.get("presentation_notes") or []), *notes]))}


MISSING = re.compile(r"(?:požadovaný údaj nie je v tomto zápise doložený|v podkladoch chýbajú doložené údaje|"
                     r"Požadované údaje k tomuto stretnutiu nie sú v dostupnom výbere doložené)", re.I)
RENAME = [
    (r"Názov / téma zo zdroja:\s*(?:\*Názov [^*]*\*:\s*)?", "Téma: "),
    (r"Vedúci práce \(autor profilu študenta\):", "Vedúci práce:"),
    (r"Konzultant práce \(zo zdroja\):", "Konzultant:"),
]
INLINE_CITE = re.compile(r"\s*(?:\[\d+\])+(?!\(|:)")
REFERENCE_LINE = re.compile(r"^\[\d+\]:\s*\S+\s*$", re.M)
SOURCES = re.compile(r"^Zdroj(?:e)?:\s*(.+)$", re.M)


def _links(line: str) -> list[str]:
    urls = re.findall(r"\]\((https?://[^)\s]+)\)", line) or re.findall(r"https?://[^\s,)\]]+", line)
    return list(dict.fromkeys(urls))


CATEGORY_LINE = re.compile(r"(?m)^(?P<name>[^:\n*]{3,80}): uvedená kategória je \*\*(?P<cat>[^*\n]+)\*\*\.\s*$")


def same_category(text: str) -> str:
    """"A: uvedená kategória je **dp2027**." for several people -> "Kategóriu **dp2027** majú: A, B, C."."""
    lines = list(CATEGORY_LINE.finditer(text))
    categories = {m.group("cat") for m in lines}
    if len(lines) < 2 or len(categories) != 1:
        return text
    names = ", ".join(m.group("name").strip() for m in lines)
    joined = f"Kategóriu **{categories.pop()}** majú: {names}."
    first = lines[0]
    rest = CATEGORY_LINE.sub("", text[first.end():])
    return re.sub(r"\n{3,}", "\n\n", text[:first.start()] + joined + rest).rstrip()


def finalize(text: str, source_urls: list[str] | None = None) -> str:
    if not isinstance(text, str) or not text.strip():
        return text
    out = REFERENCE_LINE.sub("", text)
    sources, label = [], None
    for match in SOURCES.finditer(out):
        sources += _links(match.group(1))
        label = label or match.group(0).split(":", 1)[0]
    out = SOURCES.sub("", out)
    out = INLINE_CITE.sub("", out)
    for pattern in DROP:
        out = re.sub(pattern, "", out)
    for pattern, replacement in RENAME:
        out = re.sub(pattern, replacement, out)
    out = PHASE_TAG.sub("", out)
    out = BULLET.sub(_bullet, out)
    out = re.sub(r"^- Téma alebo názov doložený pri tej istej práci:\s*(?:\*[^*]*\*:\s*)?", "- Téma: ", out, flags=re.M)
    out = re.sub(r"(?m)^(\s*- [^:\n]+:)\s+-\s+", r"\1 ", out)  # "Diplomový projekt: - Rozpoznávanie…'
    out = re.sub(r"(?m)^(\s*- [^:\n]{2,60}?:)\s+(.+)$",
                 lambda m: "" if (SUPERVISOR_ONLY.fullmatch(m.group(2).strip())  # a quoted role line of a work
                                  and re.search(r"(?i)prác|projekt|profil", m.group(1)))
                 else m.group(1) + " " + LABEL_PREFIX.sub("", m.group(2)),
                 out)
    out = re.sub(r"(?m)^(\s*-\s+)\[[ xX]\]\s+", r"\1", out)  # A checkbox of the source.
    out = same_category(out)
    blocks = _collapse_side_people([b.strip() for b in re.split(r"\n\s*\n", out) if b.strip()])
    substantive = [b for b in blocks if not MISSING.search(b) and not re.fullmatch(r"\*\*[^*]+\*\*", b)
                   and not re.fullmatch(r"(?:\*\*[^*]+\*\*\s*)?(?:Posledný záznam[^\n]*|Zadanie a ciele:)", b)]
    if substantive:
        blocks = [b for b in blocks if not MISSING.search(b)]
        blocks = [b for i, b in enumerate(blocks)  # a heading left without its content
                  if not (re.fullmatch(r"[A-ZÁÄČĎÉÍĹĽŇÓÔŔŠŤÚÝŽ][^\n]{0,40}:", b) and (i + 1 == len(blocks) or blocks[i + 1].startswith("**")))]
    else:
        heads = [b for b in blocks if re.fullmatch(r"\*\*[^*]+\*\*", b) or b.startswith("**")]
        blocks = heads[:1] + ["ZP Wiki k tomu nemá záznam."]
    sources = list(dict.fromkeys(sources))  # rewrite the answer's own source line, never add one
    if sources:
        blocks.append((label or "Zdroje") + ": " + ", ".join(sources))
    return "\n\n".join(blocks)
